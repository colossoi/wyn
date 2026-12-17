//! GPUMem simplification. Propagate values through both computations and
//! memory annotations, then use the remaining dependencies to trim results.
//! New bindings are simplified on the next iteration.
#[path = "simplify/basic.rs"]
mod basic;
#[path = "simplify/concat.rs"]
mod concat;
#[path = "simplify/control.rs"]
mod control;
#[path = "simplify/eval.rs"]
pub(super) mod eval;
#[path = "simplify/hoist.rs"]
mod hoist;
#[path = "simplify/index.rs"]
mod index;
#[path = "simplify/prune.rs"]
mod prune;
#[path = "simplify/reshape.rs"]
mod reshape;
#[path = "simplify/substitute.rs"]
mod substitute;

use super::analysis::Analysis;
use super::walk::{children, Child, NamesMut};
use super::{rename, used_names, visit_bodies, Fresh};
use crate::gpumem::{
    ArrayIn, BasicOp, Certs, Exp, GpuMem, GpuMemProgram, HostOp, LetDecMem, LoopForm, MemBound, MemInfo,
    MemOp, NoUniqueness, OpaqueOp, PatElem, SegOp, Statement, StmAux, Stms, SubExp, VName,
};
use crate::op::primitive::{PrimType, PrimValue};
use std::collections::{HashMap, HashSet};

type Stm = Statement<GpuMem>;
type Binding = PatElem<LetDecMem>;

pub(super) fn run_pass(program: &mut GpuMemProgram, fresh: &mut Fresh) {
    run(program, &[], fresh, Mode::Simplify);
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Simplify,
    Propagate,
}

/// ExpandAllocations uses Futhark's rule-free, non-hoisting variant on
/// function bodies. Global constants must remain available to all callers.
pub(super) fn copy_propagate(program: &mut GpuMemProgram, fresh: &mut Fresh) {
    let mut functions = GpuMemProgram {
        constants: vec![],
        opaque_types: vec![],
        functions: std::mem::take(&mut program.functions),
    };
    run(&mut functions, &[], fresh, Mode::Propagate);
    program.functions = functions.functions;
}

/// Simplify a fragment without changing the names required by its caller.
pub(super) fn simplify_stms(stms: &mut Stms<GpuMem>, live_out: &[VName], fresh: &mut Fresh) {
    let mut program = GpuMemProgram {
        constants: std::mem::take(stms),
        functions: vec![],
        opaque_types: vec![],
    };
    run(&mut program, live_out, fresh, Mode::Simplify);
    *stms = program.constants;
}

fn run(program: &mut GpuMemProgram, live_out: &[VName], fresh: &mut Fresh, mode: Mode) {
    loop {
        let mut engine = Engine {
            fresh,
            mode,
            analysis: Analysis::new(program),
            consumed: HashSet::new(),
            fixed: live_out.iter().copied().collect(),
            views: HashMap::new(),
            rebound: HashMap::new(),
            depth: HashMap::new(),
            loop_depth: 0,
            in_kernel: false,
            allocation_sizes: HashSet::new(),
            defs: HashMap::new(),
            maps: HashMap::new(),
            types: HashMap::new(),
            values: HashMap::new(),
            bounds: HashMap::new(),
            loop_values: HashMap::new(),
            neutral: HashMap::new(),
            sizes: HashSet::new(),
            alternatives: HashMap::new(),
            functions: program.functions.iter().map(|f| f.name.clone()).collect(),
            unavailable: HashSet::new(),
            changed: false,
        };
        if mode == Mode::Simplify {
            visit_bodies(program, |stms, results| engine.collect_usage(stms, results));
        }
        engine.stms(&mut program.constants);
        for fun in &mut program.functions {
            for p in &mut fun.params {
                engine.bound(&mut p.dec);
                engine.types.insert(p.name, without_uniqueness(&p.dec));
            }
            engine.body(&mut fun.body);
            for (t, _) in &mut fun.return_types {
                engine.return_type(t);
            }
            engine.aliases(fun);
            engine.unavailable.clear();
        }
        visit_bodies(program, |stms, results| {
            let mut live: HashSet<_> = results.iter().chain(live_out).copied().collect();
            let mut kept = Vec::with_capacity(stms.len());
            while let Some(mut stm) = stms.pop() {
                if !stm.pattern.iter().any(|p| live.contains(&p.name)) && !effectful(&mut stm.exp) {
                    engine.changed = true;
                    continue;
                }
                if mode == Mode::Simplify {
                    engine.prune(&mut stm, &live);
                }
                live.extend(used_names(&stm));
                kept.push(stm);
            }
            kept.reverse();
            *stms = kept;
        });
        if !engine.changed {
            break;
        }
    }
}

// Names are globally unique. Only availability changes across sibling scopes.
struct Engine<'a> {
    fresh: &'a mut Fresh,
    mode: Mode,
    analysis: Analysis,
    consumed: HashSet<VName>,
    fixed: HashSet<VName>,
    views: HashMap<VName, Vec<(VName, BasicOp)>>,
    rebound: HashMap<VName, ArrayIn>,
    depth: HashMap<VName, usize>,
    loop_depth: usize,
    in_kernel: bool,
    allocation_sizes: HashSet<VName>,
    defs: HashMap<VName, (BasicOp, Certs)>,
    maps: HashMap<VName, index::MapResult>,
    types: HashMap<VName, LetDecMem>,
    values: HashMap<VName, SubExp>,
    bounds: HashMap<VName, SubExp>,
    loop_values: HashMap<VName, (SubExp, SubExp)>,
    neutral: HashMap<VName, Vec<SubExp>>,
    sizes: HashSet<VName>,
    alternatives: HashMap<VName, (SubExp, SubExp, SubExp)>,
    functions: HashSet<String>,
    unavailable: HashSet<VName>,
    changed: bool,
}

fn without_uniqueness<U>(ty: &MemBound<U>) -> LetDecMem {
    match ty {
        MemInfo::MemPrim(t) => MemInfo::MemPrim(*t),
        MemInfo::MemMem(space) => MemInfo::MemMem(space.clone()),
        MemInfo::MemArray {
            element,
            shape,
            memory,
            ..
        } => MemInfo::MemArray {
            element: *element,
            shape: shape.clone(),
            memory: memory.clone(),
            uniqueness: NoUniqueness,
        },
        MemInfo::MemAcc {
            token,
            index_space,
            elements,
            ..
        } => MemInfo::MemAcc {
            token: *token,
            index_space: index_space.clone(),
            elements: elements.clone(),
            uniqueness: NoUniqueness,
        },
    }
}

fn effectful(exp: &mut Exp<GpuMem>) -> bool {
    contains(exp, &|e| {
        matches!(
            e,
            Exp::Apply { .. } | Exp::BasicOp(BasicOp::Assert(..) | BasicOp::Opaque(OpaqueOp::Trace(_), _))
        )
    })
}

fn contains(exp: &mut Exp<GpuMem>, check: &impl Fn(&Exp<GpuMem>) -> bool) -> bool {
    if check(exp) {
        return true;
    }
    let mut found = false;
    children(exp, |c| {
        let stms = match c {
            Child::Local(b) | Child::GpuBody(b) => &mut b.stms,
            Child::Kernel(b) => &mut b.stms,
            Child::Lambda(l) | Child::Combiner(l) => &mut l.body.stms,
        };
        found = found || stms.iter_mut().any(|s| contains(&mut s.exp, check));
    });
    found
}

fn binding(p: Binding, aux: &StmAux<()>, op: BasicOp) -> Stm {
    Stm {
        pattern: vec![p],
        aux: aux.clone(),
        exp: Exp::BasicOp(op),
    }
}

fn certify(target: &mut Certs, certs: &[VName]) {
    for c in certs {
        if !target.contains(c) {
            target.push(*c);
        }
    }
}

fn constant(x: SubExp) -> Option<PrimValue> {
    match x {
        SubExp::Constant(v) => Some(v),
        SubExp::Var(_) => None,
    }
}

impl Engine<'_> {
    /// A read-only slice can be retargeted only if no successor relies on
    /// its block. Function and region signatures describe such dependencies.
    fn collect_usage(&mut self, stms: &[Stm], results: &[VName]) {
        self.fixed.extend(results);
        for s in stms.iter().rev() {
            if let Some(first) = s.pattern.first() {
                self.consumed.extend(self.analysis.consumed(first.name));
            }
            if matches!(&s.exp,Exp::Op(op) if matches!(&**op,MemOp::Alloc{..}))
                || s.pattern.iter().any(|p| self.allocation_sizes.contains(&p.name))
            {
                self.allocation_sizes.extend(used_names(s));
            }
            match &s.exp {
                Exp::Apply { .. } => self.fixed.extend(used_names(&s.exp)),
                Exp::Loop { params, .. } => {
                    for (_, x) in params {
                        if let SubExp::Var(v) = x {
                            self.fixed.insert(*v);
                        }
                    }
                }
                Exp::BasicOp(op) => {
                    if let ([p], Some(src)) = (&s.pattern[..], super::layout::alias(op)) {
                        if matches!(p.dec, MemInfo::MemArray { .. }) {
                            self.views.entry(src).or_default().push((p.name, op.clone()));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn def(&self, v: VName) -> Option<&(BasicOp, Certs)> {
        let d = self.defs.get(&v)?;
        if !self.unavailable.is_empty() && !self.unavailable.is_disjoint(&used_names(&d.0)) {
            return None;
        }
        Some(d)
    }

    fn emit(&mut self, out: &mut Stms<GpuMem>, aux: &StmAux<()>, dec: LetDecMem, op: BasicOp) -> VName {
        let name = self.fresh.name();
        out.push(binding(PatElem { name, dec }, aux, op));
        name
    }

    fn scalar(&mut self, out: &mut Stms<GpuMem>, aux: &StmAux<()>, ty: PrimType, op: BasicOp) -> SubExp {
        SubExp::Var(self.emit(out, aux, MemInfo::MemPrim(ty), op))
    }

    fn aliases(&mut self, node: &mut impl NamesMut) {
        if self.values.is_empty() {
            return;
        }
        rename(node, |v| match self.values.get(&v) {
            Some(&SubExp::Var(x)) if v != x => {
                self.changed = true;
                x
            }
            _ => v,
        });
    }

    fn stms(&mut self, stms: &mut Stms<GpuMem>) {
        for mut stm in std::mem::take(stms) {
            self.aliases(&mut stm);
            self.certs(&mut stm.aux.certs);
            for p in &mut stm.pattern {
                if let (MemInfo::MemArray { memory, .. }, Some(new)) =
                    (&mut p.dec, self.rebound.remove(&p.name))
                {
                    *memory = new;
                }
                self.bound(&mut p.dec);
            }
            if self.mode == Mode::Simplify && self.blank_result(&stm, stms) {
                self.changed = true;
                continue;
            }
            self.expression(&mut stm.exp);
            if self.mode == Mode::Simplify {
                self.hoist(&mut stm, stms);
                if self.control(&mut stm, stms) {
                    self.changed = true;
                    continue;
                }
            }
            if let [p] = &mut stm.pattern[..] {
                if let Exp::BasicOp(op) = &mut stm.exp {
                    if self.mode == Mode::Simplify {
                        self.basic(p, &mut stm.aux, op, stms);
                    }
                    if stm.aux.attrs.is_empty() {
                        self.defs.insert(p.name, (op.clone(), stm.aux.certs.clone()));
                        if let BasicOp::SubExp(value) = *op {
                            if stm.aux.certs.is_empty() {
                                self.values.insert(p.name, value);
                            }
                        }
                    }
                }
            }
            if let Exp::Match {
                scrutinees,
                cases,
                default,
                ..
            } = &stm.exp
            {
                if let ([cond], [case]) = (&scrutinees[..], &cases[..]) {
                    if case.pattern == [Some(PrimValue::Bool(true))]
                        && default.stms.is_empty()
                        && case.body.stms.is_empty()
                    {
                        for ((p, t), f) in stm.pattern.iter().zip(&case.body.results).zip(&default.results)
                        {
                            if t.certs.is_empty() && f.certs.is_empty() && stm.aux.certs.is_empty() {
                                self.alternatives.insert(p.name, (*cond, t.value, f.value));
                            }
                        }
                    }
                }
            }
            for p in &stm.pattern {
                self.types.insert(p.name, p.dec.clone());
                self.depth.insert(p.name, self.loop_depth);
            }
            self.record_map(&stm);
            if let Some(first) = stm.pattern.first() {
                for &v in self.analysis.consumed(first.name) {
                    self.unavailable.insert(v);
                    self.unavailable.extend(self.analysis.aliases(v));
                }
            }
            stms.push(stm);
        }
    }

    fn blank_result(&self, stm: &Stm, out: &mut Stms<GpuMem>) -> bool {
        if matches!(
            stm.exp,
            Exp::BasicOp(BasicOp::Scratch(..) | BasicOp::SubExp(SubExp::Constant(_)))
        ) {
            return false;
        }
        let empty = matches!(&stm.pattern[..],[PatElem{dec:MemInfo::MemArray{shape,..},..}] if shape.contains(&eval::i64_lit(0)));
        let doomed = stm.aux.certs.iter().any(|c| {
            matches!(
                self.def(*c),
                Some((BasicOp::Assert(SubExp::Constant(PrimValue::Bool(false)), _), _))
            )
        });
        if !empty && !doomed
            || stm.pattern.iter().any(|p| {
                matches!(
                    p.dec,
                    MemInfo::MemAcc { .. } | MemInfo::MemMem(_) | MemInfo::MemPrim(PrimType::Packed { .. })
                )
            })
        {
            return false;
        }
        for p in &stm.pattern {
            let op = match &p.dec {
                MemInfo::MemArray { element, shape, .. } => BasicOp::Scratch(*element, shape.clone()),
                MemInfo::MemPrim(t) => {
                    let Some(v) = eval::blank(*t) else {
                        return false;
                    };
                    BasicOp::SubExp(SubExp::Constant(v))
                }
                _ => return false,
            };
            out.push(binding(p.clone(), &stm.aux, op));
        }
        true
    }

    // Loop initialisers and accumulator inputs transfer ownership on entry,
    // before any simplification of the body can expose their old values.
    fn consume_input(&mut self, v: VName) {
        self.unavailable.insert(v);
        self.unavailable.extend(self.analysis.aliases(v));
    }

    fn bind_indices(&mut self, exp: &Exp<GpuMem>) {
        match exp {
            Exp::Loop { params, form, body } => {
                for (p, _) in params {
                    self.types.insert(p.name, without_uniqueness(&p.dec));
                    self.depth.insert(p.name, self.loop_depth + 1);
                }
                for ((p, init), r) in params.iter().zip(&body.results) {
                    if let SubExp::Var(v) = init {
                        if super::analysis::unique(&p.dec) {
                            self.consume_input(*v);
                        }
                    }
                    self.loop_values.insert(p.name, (*init, r.value));
                }
                if let LoopForm::For { index, bound, .. } = form {
                    self.bounds.insert(*index, *bound);
                    self.depth.insert(*index, self.loop_depth + 1);
                }
            }
            Exp::WithAcc(inputs, l) => {
                for (i, p) in inputs.iter().zip(&l.params) {
                    for &v in &i.arrays {
                        self.consume_input(v);
                    }
                    if let Some((_, neutral)) = &i.combine {
                        self.neutral.insert(p.name, neutral.clone());
                    }
                }
            }
            Exp::Op(op) => {
                if let MemOp::Inner(HostOp::SegOp(seg)) = &**op {
                    let space = match seg {
                        SegOp::SegMap(_, s, ..)
                        | SegOp::SegRed(_, s, ..)
                        | SegOp::SegScan(_, s, ..)
                        | SegOp::SegHist(_, s, ..) => s,
                    };
                    self.bounds.extend(space.dimensions.iter().copied());
                    self.depth.insert(space.flat, self.loop_depth + 1);
                    for (v, _) in &space.dimensions {
                        self.depth.insert(*v, self.loop_depth + 1);
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
#[path = "simplify_tests.rs"]
mod simplify_tests;
