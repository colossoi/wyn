//! GPUMem aliasing, consumption and last uses. Names are unique across the
//! program. Forward analysis records what is visible at each binding; the
//! backwards walk forks at branches and treats loop captures as live-ins.
use super::walk::{used_names, Names};
use crate::gpumem::{
    BasicOp, Body, Diet, Exp, GBody, GpuMem, GpuMemProgram, HostOp, Lambda, MemBound, MemInfo, MemOp,
    Param, SegOp, Statement, SubExp, Uniqueness, VName,
};
use std::collections::{HashMap, HashSet};

type Set = HashSet<VName>;
type Table = HashMap<VName, Set>;

#[derive(Default)]
pub(super) struct Analysis {
    aliases: Table,
    blocks: HashMap<VName, VName>,
    updates: HashMap<VName, VName>,
    consumed: Table,
    last: Table,
    empty: Set,
}

pub(super) fn consumed_in(stms: &[Statement<GpuMem>]) -> Set {
    Analysis::default().forward(stms)
}

fn var(value: SubExp) -> Option<VName> {
    match value {
        SubExp::Var(v) => Some(v),
        SubExp::Constant(_) => None,
    }
}

/// Exclude names bound in the node, including nested bodies and result patterns.
pub(super) fn free(node: &impl Names) -> Set {
    let mut uses = Set::new();
    let mut bound = Set::new();
    node.names(&mut |&name, binding| {
        if binding {
            bound.insert(name);
        } else {
            uses.insert(name);
        }
    });
    uses.retain(|name| !bound.contains(name));
    uses
}

impl crate::gpumem::Lmad {
    pub(in crate::gpumem) fn free_names(&self) -> HashSet<VName> {
        free(self)
    }
}

impl Statement<GpuMem> {
    /// All external operands, including captures, certificates, and layout expressions.
    pub fn free_names(&self) -> HashSet<VName> {
        free(self)
    }
}

pub(super) fn unique(dec: &MemBound<Uniqueness>) -> bool {
    matches!(
        dec,
        MemInfo::MemArray {
            uniqueness: Uniqueness::Unique,
            ..
        } | MemInfo::MemAcc {
            uniqueness: Uniqueness::Unique,
            ..
        }
    )
}

impl Analysis {
    pub(super) fn new(program: &GpuMemProgram) -> Self {
        let mut analysis = Self::default();
        analysis.forward(&program.constants);
        // Each invocation may see the constants again.
        let constants: Set =
            program.constants.iter().flat_map(|s| s.pattern.iter().map(|p| p.name)).collect();
        for fun in &program.functions {
            analysis.params(&fun.params);
            analysis.forward(&fun.body.stms);
            let mut live = constants.clone();
            for (ty, _) in &fun.return_types {
                live.extend(used_names(ty));
            }
            analysis.backward(&fun.body, live);
        }
        analysis.backward_stms(&program.constants, free(&program.functions));
        analysis
    }

    pub(super) fn aliases(&self, name: VName) -> &Set {
        self.aliases.get(&name).unwrap_or(&self.empty)
    }

    pub(super) fn consumed(&self, stmt: VName) -> &Set {
        self.consumed.get(&stmt).unwrap_or(&self.empty)
    }

    pub(super) fn last_use(&self, stmt: VName, name: VName) -> bool {
        self.last.get(&stmt).is_some_and(|last| last.contains(&name))
    }

    fn params<U>(&mut self, params: &[Param<MemBound<U>>]) {
        for p in params {
            self.bind(p.name, &p.dec, Set::new());
        }
    }

    fn bind<U>(&mut self, name: VName, ty: &MemBound<U>, mut aliases: Set) {
        match ty {
            MemInfo::MemArray { memory, .. } => {
                self.blocks.insert(name, memory.block);
            }
            MemInfo::MemMem(_) => {}
            MemInfo::MemAcc { .. } | MemInfo::MemPrim(_) => return,
        }
        aliases.insert(name);
        self.aliases.insert(name, aliases);
    }

    fn closure(&self, names: impl IntoIterator<Item = VName>) -> Set {
        let mut pending: Vec<_> = names.into_iter().collect();
        let mut seen = Set::new();
        while let Some(name) = pending.pop() {
            if seen.insert(name) {
                pending.extend(self.aliases(name));
            }
        }
        seen
    }

    fn forward(&mut self, stms: &[Statement<GpuMem>]) -> Set {
        let mut all = Set::new();
        for stmt in stms {
            let mut outputs = vec![Set::new(); stmt.pattern.len()];
            let mut consumed = Set::new();
            self.expression(stmt, &mut outputs, &mut consumed);
            let taken = self.closure(consumed);
            all.extend(&taken);
            if let Some(first) = stmt.pattern.first() {
                self.consumed.insert(first.name, taken);
            }
            for (p, aliases) in stmt.pattern.iter().zip(outputs) {
                self.bind(p.name, &p.dec, self.closure(aliases));
            }
        }
        for stm in stms {
            for p in &stm.pattern {
                all.remove(&p.name);
            }
        }
        all
    }

    fn lambda(&mut self, lambda: &Lambda<GpuMem>) -> Set {
        self.params(&lambda.params);
        let mut taken = self.forward(&lambda.body.stms);
        for p in &lambda.params {
            taken.remove(&p.name);
        }
        taken
    }

    fn body_outputs(&self, body: &Body<GpuMem>) -> Vec<Set> {
        body.results.iter().map(|res| self.closure(var(res.value))).collect()
    }

    // If two results name the same local array, their alias survives even
    // though the array's name goes out of scope at the end of the body.
    fn project(&self, stmt: &Statement<GpuMem>, outputs: &mut [Set], bound: &Set) {
        let locals: Vec<Set> = outputs.iter().map(|s| s.intersection(bound).copied().collect()).collect();
        for (i, out) in outputs.iter_mut().enumerate() {
            out.retain(|v| !bound.contains(v));
            for (j, local) in locals.iter().enumerate() {
                if i != j && !locals[i].is_disjoint(local) {
                    out.insert(stmt.pattern[j].name);
                }
            }
        }
    }

    fn expression(&mut self, stmt: &Statement<GpuMem>, outputs: &mut [Set], consumed: &mut Set) {
        match &stmt.exp {
            Exp::BasicOp(op) => {
                let source = match op {
                    BasicOp::SubExp(x) | BasicOp::Opaque(_, x) => var(*x),
                    BasicOp::Index(v, _)
                    | BasicOp::Rearrange(v, _)
                    | BasicOp::FlatIndex(v, _)
                    | BasicOp::Reshape(v, _) => Some(*v),
                    BasicOp::Update(_, v, ..) | BasicOp::FlatUpdate(v, ..) => {
                        // A functional update consumes the old value. Its last-use
                        // chain still needs to include the old physical storage.
                        consumed.insert(*v);
                        if let Some(out) = stmt.pattern.first() {
                            self.updates.insert(out.name, *v);
                        }
                        None
                    }
                    BasicOp::UpdateAcc(_, v, ..) => {
                        consumed.insert(*v);
                        None
                    }
                    _ => None,
                };
                if let Some(out) = outputs.first_mut() {
                    out.extend(source);
                }
            }
            Exp::Apply { args, returns, .. } => {
                for &(arg, diet) in args {
                    if diet == Diet::Consume {
                        consumed.extend(var(arg));
                    }
                }
                for (out, (_, aliases)) in outputs.iter_mut().zip(returns) {
                    for &i in &aliases.param_aliases {
                        if let Some(&(arg, Diet::Observe)) = args.get(i) {
                            out.extend(var(arg));
                        }
                    }
                    for &i in &aliases.other_aliases {
                        if let Some(p) = stmt.pattern.get(i) {
                            out.insert(p.name);
                        }
                    }
                }
            }
            Exp::Match { cases, default, .. } => {
                let mut bound = Set::new();
                for body in cases.iter().map(|c| &c.body).chain([default]) {
                    consumed.extend(self.forward(&body.stms));
                    bound.extend(body.stms.iter().flat_map(|s| s.pattern.iter().map(|p| p.name)));
                    for (out, names) in outputs.iter_mut().zip(self.body_outputs(body)) {
                        out.extend(names);
                    }
                }
                for out in outputs.iter_mut() {
                    out.retain(|v| !consumed.contains(v) && self.aliases(*v).is_disjoint(consumed));
                }
                self.project(stmt, outputs, &bound);
            }
            Exp::Loop { params, body, .. } => {
                let mut bound: Set =
                    body.stms.iter().flat_map(|s| s.pattern.iter().map(|p| p.name)).collect();
                for (param, init) in params {
                    self.bind(param.name, &param.dec, Set::new());
                    bound.insert(param.name);
                    if unique(&param.dec) {
                        consumed.extend(var(*init));
                    }
                }
                self.forward(&body.stms);
                let mut edges = HashMap::new();
                for ((p, init), mut back) in params.iter().zip(self.body_outputs(body)) {
                    back.extend(var(*init));
                    edges.insert(p.name, back);
                }
                for ((p, _), out) in params.iter().zip(outputs.iter_mut()) {
                    if unique(&p.dec) {
                        continue;
                    }
                    let mut pending = vec![p.name];
                    while let Some(name) = pending.pop() {
                        if out.insert(name) {
                            if let Some(edge) = edges.get(&name) {
                                pending.extend(edge);
                            }
                        }
                    }
                }
                self.project(stmt, outputs, &bound);
            }
            Exp::WithAcc(inputs, lambda) => {
                let mut count = 0;
                for input in inputs {
                    count += input.arrays.len();
                    consumed.extend(&input.arrays);
                    if let Some((combine, _)) = &input.combine {
                        self.lambda(combine);
                    }
                }
                consumed.extend(self.lambda(lambda));
                let returned = self.body_outputs(&lambda.body).into_iter().skip(inputs.len());
                for (out, names) in outputs.iter_mut().skip(count).zip(returned) {
                    out.extend(names);
                }
                let mut bound: Set = lambda.params.iter().map(|p| p.name).collect();
                bound.extend(lambda.body.stms.iter().flat_map(|s| s.pattern.iter().map(|p| p.name)));
                self.project(stmt, outputs, &bound);
            }
            Exp::Op(op) => match &**op {
                MemOp::Inner(HostOp::GpuBody(_, body)) => consumed.extend(self.forward(&body.stms)),
                MemOp::Inner(HostOp::SegOp(seg)) => {
                    let kernel = match seg {
                        SegOp::SegMap(_, _, _, k) => k,
                        SegOp::SegRed(_, _, _, k, ops) | SegOp::SegScan(_, _, _, k, ops) => {
                            for op in ops {
                                self.lambda(&op.lambda);
                            }
                            k
                        }
                        SegOp::SegHist(_, _, _, k, ops) => {
                            for op in ops {
                                self.lambda(&op.op);
                                consumed.extend(&op.destinations);
                            }
                            k
                        }
                    };
                    consumed.extend(self.forward(&kernel.stms));
                }
                MemOp::Inner(HostOp::OtherOp(x)) => match *x {},
                MemOp::Alloc { .. } | MemOp::Inner(HostOp::SizeOp(_)) => {}
            },
        }
    }

    // An update has no logical aliases with the consumed value but both
    // versions must participate in the same last-use calculation.
    fn live_aliases(&self, names: impl IntoIterator<Item = VName>) -> Set {
        let mut set = self.closure(names);
        if self.updates.is_empty() {
            return set;
        }
        let mut pending: Vec<_> = set.iter().copied().collect();
        while let Some(name) = pending.pop() {
            if let Some(&old) = self.updates.get(&name) {
                for alias in self.closure([old]) {
                    if set.insert(alias) {
                        pending.push(alias);
                    }
                }
            }
        }
        set
    }

    fn with_storage(&self, names: impl IntoIterator<Item = VName>) -> Set {
        let mut set = self.live_aliases(names);
        let blocks: Vec<_> = set.iter().filter_map(|name| self.blocks.get(name).copied()).collect();
        set.extend(self.closure(blocks));
        set
    }

    fn backward<R: Names>(&mut self, body: &GBody<GpuMem, R>, mut after: Set) {
        after.extend(self.with_storage(used_names(&body.results)));
        self.backward_stms(&body.stms, after);
    }

    fn backward_stms(&mut self, stms: &[Statement<GpuMem>], mut live: Set) {
        for stm in stms.iter().rev() {
            match &stm.exp {
                Exp::Match { cases, default, .. } => {
                    for body in cases.iter().map(|c| &c.body).chain([default]) {
                        self.backward(body, live.clone());
                    }
                }
                Exp::Loop { params, body, .. } => {
                    let mut repeated = self.with_storage(free(body));
                    repeated.extend(&live);
                    for (param, init) in params {
                        // The seed can die here while the block itself survives
                        // through a separate memory result of the loop.
                        let names = self.live_aliases(var(*init));
                        if names.is_disjoint(&repeated) {
                            let mut last = self.with_storage(names);
                            last.retain(|name| !repeated.contains(name));
                            self.last.insert(param.name, last);
                            repeated.remove(&param.name);
                        }
                    }
                    self.backward(body, repeated);
                }
                Exp::WithAcc(inputs, lambda) => {
                    for input in inputs {
                        if let Some((op, _)) = &input.combine {
                            self.backward(&op.body, live.clone());
                        }
                    }
                    self.backward(&lambda.body, live.clone());
                }
                Exp::Op(op) => match &**op {
                    MemOp::Inner(HostOp::GpuBody(_, body)) => self.backward(body, live.clone()),
                    MemOp::Inner(HostOp::SegOp(seg)) => {
                        let kernel = match seg {
                            SegOp::SegMap(_, _, _, k) => k,
                            SegOp::SegRed(_, _, _, k, ops) | SegOp::SegScan(_, _, _, k, ops) => {
                                for op in ops {
                                    self.backward(&op.lambda.body, live.clone());
                                }
                                k
                            }
                            SegOp::SegHist(_, _, _, k, ops) => {
                                for op in ops {
                                    self.backward(&op.op.body, live.clone());
                                }
                                k
                            }
                        };
                        self.backward(kernel, live.clone());
                    }
                    MemOp::Inner(HostOp::OtherOp(x)) => match *x {},
                    MemOp::Alloc { .. } | MemOp::Inner(HostOp::SizeOp(_)) => {}
                },
                Exp::BasicOp(_) | Exp::Apply { .. } => {}
            }
            let uses = free(stm);
            if let Some(first) = stm.pattern.first() {
                let mut last = Set::new();
                for &name in &uses {
                    let aliases = self.live_aliases([name]);
                    if aliases.is_disjoint(&live) {
                        last.extend(aliases);
                    }
                }
                let blocks = self.with_storage(last.iter().copied());
                last.extend(blocks.difference(&live));
                self.last.insert(first.name, last);
            }
            live.extend(self.with_storage(uses));
            for out in &stm.pattern {
                live.remove(&out.name);
            }
        }
    }
}

#[cfg(test)]
#[path = "analysis_tests.rs"]
mod analysis_tests;
