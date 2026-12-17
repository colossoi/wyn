//! Short-circuit producers into the layout required by the last use of their
//! array. Resolve proposals backwards, so a chain of copies is redirected
//! straight to the final destination. Each proposal includes all affected
//! aliases and control-flow paths. Install it only if every path is safe.
use super::analysis::Analysis;
use super::layout;
use super::walk::{children, Child};
use super::{rename, visit_bodies};
use crate::gpumem::{
    ArrayIn, BasicOp, Exp, GpuMem, GpuMemProgram, HostOp, Lmad, MemBound, MemInfo, MemOp, MemReturn,
    PrimExp, SegOp, Space, Statement, SubExp, Uniqueness, VName,
};
use crate::op::primitive::{PrimType, Safety};
use std::collections::{HashMap, HashSet};

#[path = "array_short_circuiting/access.rs"]
mod access;
#[path = "array_short_circuiting/control.rs"]
mod control;
#[path = "array_short_circuiting/overlap.rs"]
mod overlap;

use layout::{add, index, mul};

type Stm = Statement<GpuMem>;

pub(super) fn array_short_circuiting(program: &mut GpuMemProgram) {
    let analysis = Analysis::new(program);
    let mut regions = Vec::new();
    let constants = Region::new(&analysis, &Scope::default(), &program.constants);

    for fun in &program.functions {
        let mut scope = constants.scope.clone();
        for p in &fun.params {
            scope.bind(p.name, &p.dec);
            if let MemInfo::MemArray {
                uniqueness: Uniqueness::Unique,
                ..
            } = p.dec
            {
                scope.unique.insert(p.name);
            }
        }
        let mut region = Region::new(&analysis, &scope, &fun.body.stms);
        region.function_body = true;
        regions.push(region);
    }
    regions.push(constants);
    let mut plan = Plan::default();
    loop {
        for region in &regions {
            region.select(&mut plan);
        }
        // Independent proposals may refer to a block that a later selection
        // redirected. Recheck them in the final environment, suppressing the
        // proposal itself and all placements that depend on its success.
        if plan.decisions.len() < 2 {
            break;
        }
        plan.checking = true;
        for region in &regions {
            region.select(&mut plan);
        }
        if !plan.inhibit_failures() {
            break;
        }
        // Each retry inhibits at least one new (source,destination) pair.
        // Rebuilding from the original bindings removes dependent proposals.
        plan = Plan {
            inhibited: plan.inhibited,
            ..Plan::default()
        };
    }
    plan.apply(program);
}

#[derive(Clone)]
struct Array {
    element: PrimType,
    shape: Vec<SubExp>,
    memory: ArrayIn,
}

#[derive(Default, Clone)]
struct Scope {
    arrays: HashMap<VName, Array>,
    spaces: HashMap<VName, Space>,
    unique: HashSet<VName>,
    allocations: HashSet<VName>,
    bounds: access::Bounds,
}

impl Scope {
    fn bind<U>(&mut self, name: VName, dec: &MemBound<U>) {
        match dec {
            MemInfo::MemArray {
                element,
                shape,
                memory,
                ..
            } => {
                self.arrays.insert(
                    name,
                    Array {
                        element: *element,
                        shape: shape.clone(),
                        memory: memory.clone(),
                    },
                );
                self.bounds.nonnegative.extend(shape.iter().copied().filter_map(|d| {
                    if let SubExp::Var(v) = d {
                        Some(v)
                    } else {
                        None
                    }
                }));
            }
            MemInfo::MemMem(space) => {
                self.spaces.insert(name, space.clone());
            }
            _ => {}
        }
    }
}

#[derive(Clone)]
struct Placement {
    memory: ArrayIn,
    certs: Vec<VName>,
}

struct Decision {
    src: VName,
    out: VName,
    target: ArrayIn,
    bindings: Vec<VName>,
    valid: bool,
}

#[derive(Default)]
struct Plan {
    decisions: Vec<Decision>,
    inhibited: HashSet<(VName, VName)>,
    checking: bool,
    arrays: HashMap<VName, Placement>,
    // A unique argument can supply an output allocation when their layouts agree.
    parameters: HashMap<VName, VName>,
    // Explicit block results (e.g. an existential branch memory) must follow the array.
    returns: HashMap<(VName, VName), VName>,
}

impl Plan {
    // Close the failures over optimistic dependencies. When a consumer's
    // placement fails, none of the proposals that used it still has a
    // destination. They may retry against the consumer's original block.
    fn inhibit_failures(&mut self) -> bool {
        let mut failed = HashSet::new();
        let old_len = self.inhibited.len();
        loop {
            let previous = failed.len();
            for d in &self.decisions {
                if !d.valid || failed.contains(&d.out) {
                    failed.extend(d.bindings.iter().copied());
                    self.inhibited.insert((d.src, d.target.block));
                }
            }
            if failed.len() == previous {
                return self.inhibited.len() != old_len;
            }
        }
    }

    fn for_reads(&self) -> Self {
        Self {
            arrays: self.arrays.clone(),
            ..Self::default()
        }
    }
    fn apply(self, program: &mut GpuMemProgram) {
        if self.arrays.is_empty() {
            return;
        }
        for fun in &mut program.functions {
            for p in &mut fun.params {
                if let Some(&new) = self.parameters.get(&p.name) {
                    p.name = new;
                }
            }
            rename(fun, |v| self.parameters.get(&v).copied().unwrap_or(v));
        }
        let redundant: HashSet<_> = self.parameters.values().copied().collect();
        visit_bodies(program, |stms, _| {
            stms.retain(|s| !s.pattern.first().is_some_and(|p| redundant.contains(&p.name)));
            for s in stms {
                if let Some(key) = s.pattern.first().map(|p| p.name) {
                    children(&mut s.exp, |child| {
                        if let Child::Local(body) = child {
                            rename(&mut body.results, |v| {
                                self.returns.get(&(key, v)).copied().unwrap_or(v)
                            });
                        }
                    });
                }
                let names: Vec<_> = s.pattern.iter().map(|p| p.name).collect();
                for (i, p) in s.pattern.iter_mut().enumerate() {
                    let Some(placement) = self.arrays.get(&p.name) else {
                        continue;
                    };
                    let MemInfo::MemArray { memory, .. } = &mut p.dec else {
                        continue;
                    };
                    *memory = placement.memory.clone();
                    for &cert in &placement.certs {
                        if !s.aux.certs.contains(&cert) {
                            s.aux.certs.push(cert);
                        }
                    }
                    if let Exp::Match { dec, .. } = &mut s.exp {
                        if let Some(MemInfo::MemArray { memory: ret, .. }) = dec.returns.get_mut(i) {
                            *ret = MemReturn::ReturnsInBlock(memory.block, memory.lmad.existential(&names));
                        }
                    }
                }
                if let Exp::Loop { params, .. } = &mut s.exp {
                    for (p, _) in params {
                        if let (Some(placement), MemInfo::MemArray { memory, .. }) =
                            (self.arrays.get(&p.name), &mut p.dec)
                        {
                            *memory = placement.memory.clone();
                        }
                    }
                }
            }
        });
    }
}

struct Region<'a> {
    analysis: &'a Analysis,
    scope: Scope,
    stms: &'a [Stm],
    defs: HashMap<VName, usize>,
    function_body: bool,
}

impl<'a> Region<'a> {
    fn new(analysis: &'a Analysis, outer: &Scope, stms: &'a [Stm]) -> Self {
        let mut scope = outer.clone();
        let mut defs = HashMap::new();
        for (i, s) in stms.iter().enumerate() {
            for p in &s.pattern {
                defs.insert(p.name, i);
                scope.bind(p.name, &p.dec);
                if matches!(&s.exp,Exp::Op(op) if matches!(&**op,MemOp::Alloc{..})) {
                    scope.allocations.insert(p.name);
                }
            }
        }
        Self {
            analysis,
            scope,
            stms,
            defs,
            function_body: false,
        }
    }

    fn memory<'b>(&'b self, plan: &'b Plan, name: VName) -> Option<&'b ArrayIn> {
        plan.arrays
            .get(&name)
            .map(|p| &p.memory)
            .or_else(|| self.scope.arrays.get(&name).map(|a| &a.memory))
    }

    fn select(&self, plan: &mut Plan) {
        for (i, stm) in self.stms.iter().enumerate().rev() {
            if let [out] = &stm.pattern[..] {
                if let Some(dst) = self.memory(plan, out.name).cloned() {
                    let mut certs = stm.aux.certs.clone();
                    if let Some(proposal) = plan.arrays.get(&out.name) {
                        certs.extend(&proposal.certs);
                    }
                    for (src, lmad) in self.candidates(stm, &dst.lmad) {
                        let Some(source) = self.scope.arrays.get(&src) else {
                            continue;
                        };
                        let pointwise = matches!(stm.exp, Exp::Op(_));
                        if !self.analysis.last_use(out.name, src)
                            || !self.analysis.last_use(out.name, source.memory.block)
                            || !self.compatible(src, out.name)
                        {
                            continue;
                        }
                        let place = Placement {
                            memory: ArrayIn {
                                block: dst.block,
                                lmad,
                            },
                            certs: certs.clone(),
                        };
                        if self.propose(src, out.name, place, i, plan) && pointwise {
                            break;
                        }
                    }
                }
            }
            self.nested(stm, plan);
        }
    }

    fn propose(&self, src: VName, out: VName, place: Placement, end: usize, plan: &mut Plan) -> bool {
        let block = place.memory.block;
        if plan.inhibited.contains(&(src, block)) {
            return false;
        }
        let mut trial = Plan::default();
        if plan.checking {
            let Some(i) = plan
                .decisions
                .iter()
                .position(|d| d.out == out && d.src == src && d.target == place.memory)
            else {
                return false;
            };
            let mut hidden: HashSet<_> = plan.decisions[i].bindings.iter().copied().collect();
            for d in &plan.decisions[i + 1..] {
                if hidden.contains(&d.out) {
                    hidden.extend(&d.bindings);
                }
            }
            let saved: HashMap<_, _> = hidden.iter().filter_map(|v| plan.arrays.remove_entry(v)).collect();
            let parameter = plan
                .parameters
                .iter()
                .find_map(|(&v, &b)| (b == block).then_some(v))
                .and_then(|v| plan.parameters.remove_entry(&v));
            plan.decisions[i].valid = self.redirect(src, place, end, plan, &mut trial).is_some()
                && plan.decisions[i].bindings.iter().all(|v|matches!((saved.get(v),trial.arrays.get(v)),(Some(a),Some(b)) if a.memory==b.memory));
            plan.arrays.extend(saved);
            plan.parameters.extend(parameter);
            return true;
        }
        let target = place.memory.clone();
        if self.redirect(src, place, end, plan, &mut trial).is_none() || trial.arrays.is_empty() {
            return false;
        }
        if trial.arrays.keys().any(|name| plan.arrays.contains_key(name)) {
            return false;
        }
        plan.decisions.push(Decision {
            src,
            out,
            target,
            bindings: trial.arrays.keys().copied().collect(),
            valid: false,
        });
        plan.arrays.extend(trial.arrays);
        plan.parameters.extend(trial.parameters);
        plan.returns.extend(trial.returns);
        true
    }

    fn compatible(&self, a: VName, b: VName) -> bool {
        let (Some(x), Some(y)) = (self.scope.arrays.get(&a), self.scope.arrays.get(&b)) else {
            return false;
        };
        x.element.storage_bytes() == y.element.storage_bytes()
    }

    fn candidates(&self, stm: &Stm, dst: &Lmad) -> Vec<(VName, Lmad)> {
        match &stm.exp {
            Exp::BasicOp(BasicOp::Replicate(shape, SubExp::Var(x))) if shape.is_empty() => {
                vec![(*x, dst.clone())]
            }
            Exp::BasicOp(BasicOp::Update(safety, dest, slc, SubExp::Var(x)))
                if *safety == Safety::Unsafe
                    || self.in_bounds(
                        *dest,
                        slc,
                        self.root(*x).and_then(|v| self.defs.get(&v).copied()).unwrap_or(0),
                    ) =>
            {
                layout::slice(dst, slc).map(|l| (*x, l)).into_iter().collect()
            }
            Exp::BasicOp(BasicOp::FlatUpdate(_, slc, x)) => {
                layout::flat_slice(dst, slc).map(|l| (*x, l)).into_iter().collect()
            }
            Exp::BasicOp(BasicOp::Concat {
                axis, first, rest, ..
            }) => {
                let mut parts = Vec::new();
                let mut layout = dst.clone();
                for &x in std::iter::once(first).chain(rest) {
                    let Some(&extent) = self.scope.arrays.get(&x).and_then(|a| a.shape.get(*axis)) else {
                        break;
                    };
                    let Some(dim) = layout.dims.get_mut(*axis) else {
                        break;
                    };
                    dim.shape = index(extent);
                    let step = mul(&dim.stride, index(extent));
                    parts.push((x, layout.clone()));
                    layout.offset = add(layout.offset, step);
                }
                parts
            }
            Exp::Op(op) => match &**op {
                MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_, space, _, kernel))) => {
                    self.pointwise(space, kernel, dst)
                }
                _ => vec![],
            },
            _ => vec![],
        }
    }

    fn redirect(
        &self,
        src: VName,
        mut place: Placement,
        end: usize,
        plan: &Plan,
        trial: &mut Plan,
    ) -> Option<()> {
        if let Some(placed) = trial.arrays.get(&src).or_else(|| plan.arrays.get(&src)) {
            return (placed.memory == place.memory).then_some(());
        }
        let old = &self.scope.arrays.get(&src)?.memory;
        let block = place.memory.block;
        if block == old.block
            || self.scope.spaces.get(&block)? != self.scope.spaces.get(&old.block)?
            || place.memory.lmad.dims.len() != old.lmad.dims.len()
        {
            return None;
        }
        let Some(&at) = self.defs.get(&src) else {
            // A unique parameter cannot be relaid out by its caller. Rename the
            // result allocation to this argument, preserving its original LMAD.
            if !self.function_body
                || !self.scope.unique.contains(&src)
                || old.lmad != place.memory.lmad
                || !self.defs.contains_key(&block)
                || !self.scope.allocations.contains(&block)
                || !self.scope.arrays.values().any(|a| a.memory == place.memory)
                || self
                    .scope
                    .arrays
                    .values()
                    .any(|a| a.memory.block == block && a.memory.lmad != place.memory.lmad)
                || plan.parameters.values().any(|&b| b == block)
                || trial.parameters.values().any(|&b| b == block)
                || !self.clear(0, end, &place.memory, plan)
            {
                return None;
            }
            trial.parameters.insert(old.block, block);
            trial.arrays.insert(src, place);
            return Some(());
        };
        if at >= end
            || self.defs.get(&block).is_some_and(|&d| d >= at)
            || place.certs.iter().any(|v| self.defs.get(v).is_some_and(|&d| d >= at))
        {
            return None;
        }
        place.memory.lmad = layout::translate(&place.memory.lmad, |v, t| self.available(v, t, at))?;
        let stm = &self.stms[at];
        if let Exp::BasicOp(op) = &stm.exp {
            if let Some(base) = layout::alias(op) {
                let mut parent = place.clone();
                let array = self.scope.arrays.get(&base)?;
                parent.memory.lmad = layout::inverse(op, &place.memory.lmad, &array.shape)?;
                self.redirect(base, parent, end, plan, trial)?;
            } else if !matches!(
                op,
                BasicOp::ArrayLit(..)
                    | BasicOp::ArrayVal(..)
                    | BasicOp::Iota { .. }
                    | BasicOp::Manifest(..)
                    | BasicOp::Replicate(..)
                    | BasicOp::Concat { .. }
                    | BasicOp::Scratch(..)
            ) {
                return None;
            }
        } else {
            self.control(stm, at, src, &place, plan, trial)?;
        }
        if !self.clear(at, end, &place.memory, plan) {
            return None;
        }
        trial.arrays.insert(src, place);
        self.forward_aliases(at + 1, end, plan, trial)
    }

    fn forward_aliases(&self, start: usize, end: usize, plan: &Plan, trial: &mut Plan) -> Option<()> {
        for stm in &self.stms[start..end] {
            let Exp::BasicOp(op) = &stm.exp else {
                self.nested_aliases(stm, plan, trial)?;
                continue;
            };
            let Some(p) = stm.pattern.first().filter(|p| self.scope.arrays.contains_key(&p.name)) else {
                continue;
            };
            let Some(parent) = layout::alias(op).and_then(|v| trial.arrays.get(&v)) else {
                continue;
            };
            let mut placement = parent.clone();
            placement.memory.lmad = layout::forward(op, &placement.memory.lmad)?;
            if plan.arrays.get(&p.name).is_some_and(|prev| prev.memory != placement.memory) {
                return None;
            }
            trial.arrays.insert(p.name, placement);
        }
        Some(())
    }

    // Scalar expressions in an offset may have been bound between the producer
    // and consumer. Substitute them transitively, but never move assertions.
    fn available(&self, v: VName, t: PrimType, before: usize) -> Option<PrimExp<VName>> {
        let Some(&i) = self.defs.get(&v).filter(|&&d| d >= before) else {
            return Some(PrimExp::Leaf(v, t));
        };
        let s = &self.stms[i];
        if !s.aux.certs.is_empty() {
            return None;
        }
        let Exp::BasicOp(op) = &s.exp else { return None };
        let term = |x: SubExp| match x {
            SubExp::Var(v) => {
                let ty = self
                    .defs
                    .get(&v)
                    .and_then(|&j| self.stms[j].pattern.iter().find(|p| p.name == v))
                    .and_then(|p| if let MemInfo::MemPrim(ty) = p.dec { Some(ty) } else { None })
                    .unwrap_or(t);
                self.available(v, ty, before)
            }
            SubExp::Constant(n) => Some(PrimExp::Value(n)),
        };
        let arg = |x| term(x).map(Box::new);
        Some(match *op {
            BasicOp::SubExp(x) => return term(x),
            BasicOp::BinOp(op, x, y) => PrimExp::BinOp(op, arg(x)?, arg(y)?),
            BasicOp::UnOp(op, x) => PrimExp::UnOp(op, arg(x)?),
            BasicOp::ConvOp(op, x) => PrimExp::ConvOp(op, arg(x)?),
            BasicOp::CmpOp(op, x, y) => PrimExp::CmpOp(op, arg(x)?, arg(y)?),
            _ => return None,
        })
    }
}

#[cfg(test)]
#[path = "array_short_circuiting_tests.rs"]
mod array_short_circuiting_tests;
