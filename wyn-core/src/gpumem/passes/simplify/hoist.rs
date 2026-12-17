//! Move invariant statements with their certificates. An unsafe primitive
//! can leave its region only after protection by that region's predicate.
use super::super::analysis::{free, unique};
use super::super::walk::Names;
use super::{children, eval, used_names, Child, Engine, Stm};
use crate::gpumem::{
    BasicOp, Body, Case, DimIndex, Exp, GpuMem, HostOp, LoopForm, MatchDec, MatchSort, MemInfo, MemOp,
    OpaqueOp, SegOp, StmAux, Stms, SubExp, SubExpRes, TypeBase, VName,
};
use crate::op::primitive::{BinOp, CmpOp, PrimType, PrimValue, Safety, UnOp};
use std::collections::HashSet;

fn division(bin: &mut BinOp) -> Option<&mut Safety> {
    match bin {
        BinOp::UDiv(_, s)
        | BinOp::UDivUp(_, s)
        | BinOp::UMod(_, s)
        | BinOp::SDiv(_, s)
        | BinOp::SDivUp(_, s)
        | BinOp::SQuot(_, s)
        | BinOp::SMod(_, s)
        | BinOp::SRem(_, s) => Some(s),
        _ => None,
    }
}

fn cheap(stm: &Stm) -> bool {
    match &stm.exp {
        Exp::BasicOp(BasicOp::Replicate(..) | BasicOp::Concat { .. } | BasicOp::Manifest(..))
        | Exp::Loop { .. } => false,
        Exp::Match { cases, default, .. } => {
            cases.iter().map(|c| &c.body).chain([default]).all(|b| b.stms.iter().all(cheap))
        }
        Exp::Op(op) => match &**op {
            MemOp::Inner(HostOp::SegOp(_)) => false,
            MemOp::Inner(HostOp::GpuBody(ts, b)) => {
                b.stms.is_empty() && ts.iter().all(|t| matches!(t, TypeBase::Prim(_)))
            }
            _ => true,
        },
        _ => true,
    }
}

enum Region {
    Serial {
        taken: SubExp,
        outputs: HashSet<VName>,
    },
    Branch {
        taken: SubExp,
        sort: MatchSort,
        invariant: bool,
    },
    Parallel(Option<SubExp>),
    Thread,
}

impl Region {
    fn predicate(&self) -> Option<SubExp> {
        match self {
            Self::Serial { taken, .. } | Self::Branch { taken, .. } => Some(*taken),
            Self::Parallel(taken) => *taken,
            Self::Thread => Some(SubExp::Constant(PrimValue::Bool(true))),
        }
    }
}

fn allocation(stm: &Stm) -> bool {
    matches!(&stm.exp,Exp::Op(op) if matches!(&**op,MemOp::Alloc{..}))
}

fn primitive(stm: &Stm) -> bool {
    stm.pattern.iter().all(|p| matches!(p.dec, MemInfo::MemPrim(t) if eval::blank(t).is_some()))
}

fn result(value: SubExp) -> SubExpRes {
    SubExpRes { certs: vec![], value }
}

impl Engine<'_> {
    pub(super) fn safe(&self, stm: &Stm) -> bool {
        let body_safe = |b: &Body<GpuMem>| b.stms.iter().all(|s| self.safe(s));
        match &stm.exp {
            Exp::BasicOp(BasicOp::BinOp(BinOp::Pow(_), _, y)) => eval::integer(*y).is_some_and(|n| n >= 0),
            Exp::BasicOp(BasicOp::BinOp(op, _, y)) => division(&mut { *op })
                .is_none_or(|s| *s == Safety::Safe || eval::integer(*y).is_some_and(|n| n != 0)),
            Exp::BasicOp(op) => !matches!(
                op,
                BasicOp::Assert(..)
                    | BasicOp::Index(..)
                    | BasicOp::FlatIndex(..)
                    | BasicOp::Update(..)
                    | BasicOp::FlatUpdate(..)
                    | BasicOp::UpdateAcc(..)
                    | BasicOp::Opaque(..)
            ),
            Exp::Op(op) => match &**op {
                MemOp::Alloc { bytes, .. } => eval::integer(*bytes).is_some_and(|n| n >= 0),
                MemOp::Inner(HostOp::GpuBody(_, b)) => body_safe(b),
                MemOp::Inner(HostOp::OtherOp(x)) => match *x {},
                MemOp::Inner(HostOp::SizeOp(_) | HostOp::SegOp(_)) => true,
            },
            Exp::Match { cases, default, .. } => {
                cases.iter().map(|c| &c.body).chain([default]).all(body_safe)
            }
            Exp::Loop { body, form, .. } => !matches!(form, LoopForm::While(_)) && body_safe(body),
            Exp::Apply { function, .. } => !self.functions.contains(function) && eval::builtin(function),
            Exp::WithAcc(..) => true,
        }
    }

    fn invariant(&self, v: VName) -> bool {
        self.depth.get(&v).copied().unwrap_or(0) < self.loop_depth
    }

    fn nonempty(&mut self, out: &mut Stms<GpuMem>, aux: &StmAux<()>, op: &SegOp<GpuMem>) -> SubExp {
        let space = match op {
            SegOp::SegMap(_, s, ..)
            | SegOp::SegRed(_, s, ..)
            | SegOp::SegScan(_, s, ..)
            | SegOp::SegHist(_, s, ..) => s,
        };
        let mut taken = SubExp::Constant(PrimValue::Bool(true));
        for (_, n) in &space.dimensions {
            let cmp = self.scalar(
                out,
                aux,
                PrimType::Bool,
                BasicOp::CmpOp(
                    CmpOp::Slt(crate::op::primitive::IntType::I64),
                    eval::i64_lit(0),
                    *n,
                ),
            );
            taken = self.scalar(
                out,
                aux,
                PrimType::Bool,
                BasicOp::BinOp(BinOp::LogAnd, taken, cmp),
            );
        }
        taken
    }

    pub(super) fn hoist(&mut self, stm: &mut Stm, out: &mut Stms<GpuMem>) {
        if matches!(stm.exp, Exp::BasicOp(_) | Exp::Apply { .. }) {
            return;
        }
        let mut binders = HashSet::new();
        stm.exp.names(&mut |&v, bound| {
            if bound {
                binders.insert(v);
            }
        });
        let bound_count = binders.len();
        let start = out.len();
        match &mut stm.exp {
            Exp::Loop { params, form, body } => {
                let taken = match form {
                    LoopForm::For { ty, bound, .. } => {
                        if body.stms.is_empty() {
                            return;
                        }
                        self.scalar(
                            out,
                            &stm.aux,
                            PrimType::Bool,
                            BasicOp::CmpOp(CmpOp::Slt(*ty), SubExp::Constant(eval::int(*ty, 0)), *bound),
                        )
                    }
                    LoopForm::While(c) => {
                        params.iter().find(|(p, _)| p.name == *c).map_or(SubExp::Var(*c), |(_, x)| *x)
                    }
                };
                self.move_out(
                    out,
                    &mut body.stms,
                    &mut binders,
                    Region::Serial {
                        taken,
                        outputs: used_names(&body.results),
                    },
                    params
                        .iter()
                        .zip(&body.results)
                        .filter(|((p, _), _)| unique(&p.dec))
                        .map(|(_, r)| r.value),
                );
            }
            Exp::Match {
                scrutinees,
                cases,
                default,
                dec,
            } => {
                if cases.iter().all(|c| c.body.stms.is_empty()) && default.stms.is_empty() {
                    return;
                }
                let mut rest = SubExp::Constant(PrimValue::Bool(true));
                let invariant =
                    self.loop_depth > 0 && used_names(scrutinees).into_iter().all(|v| self.invariant(v));
                let mut regions = vec![];
                for c in cases.iter() {
                    let mut taken = rest;
                    for (s, v) in scrutinees.iter().zip(&c.pattern) {
                        if let Some(v) = v {
                            let eq = self.scalar(
                                out,
                                &stm.aux,
                                PrimType::Bool,
                                BasicOp::CmpOp(CmpOp::Eq(v.ty()), *s, SubExp::Constant(*v)),
                            );
                            taken = self.scalar(
                                out,
                                &stm.aux,
                                PrimType::Bool,
                                BasicOp::BinOp(BinOp::LogAnd, taken, eq),
                            );
                        }
                    }
                    regions.push(taken);
                    let inv = self.scalar(
                        out,
                        &stm.aux,
                        PrimType::Bool,
                        BasicOp::UnOp(UnOp::Neg(PrimType::Bool), taken),
                    );
                    rest = self.scalar(
                        out,
                        &stm.aux,
                        PrimType::Bool,
                        BasicOp::BinOp(BinOp::LogAnd, rest, inv),
                    );
                }
                for (b, taken) in cases
                    .iter_mut()
                    .map(|c| &mut c.body)
                    .chain(std::iter::once(default))
                    .zip(regions.into_iter().chain([rest]))
                {
                    self.move_out(
                        out,
                        &mut b.stms,
                        &mut binders,
                        Region::Branch {
                            taken,
                            sort: dec.sort,
                            invariant,
                        },
                        std::iter::empty(),
                    );
                }
            }
            exp => {
                let nonempty = match &*exp {
                    Exp::Op(op) => {
                        if let MemOp::Inner(HostOp::SegOp(seg)) = &**op {
                            Some(self.nonempty(out, &stm.aux, seg))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                children(exp, |child| {
                    let (stms, region) = match child {
                        Child::Local(_) => return,
                        Child::Kernel(k) => (&mut k.stms, Region::Parallel(nonempty)),
                        Child::GpuBody(b) => (&mut b.stms, Region::Thread),
                        Child::Lambda(l) | Child::Combiner(l) => (&mut l.body.stms, Region::Parallel(None)),
                    };
                    self.move_out(out, stms, &mut binders, region, std::iter::empty());
                })
            }
        }
        // Discard temporary predicates if no statement used them.
        if binders.len() == bound_count {
            out.truncate(start);
        } else {
            self.changed = true;
        }
    }

    /// Analyse uses backwards, then check scope in statement order. A
    /// dependent binding can move only when every local name it references
    /// moved with it. Declarations inside the candidate are local to the
    /// candidate, including its own memory and shape results.
    fn move_out(
        &mut self,
        out: &mut Stms<GpuMem>,
        stms: &mut Stms<GpuMem>,
        bound: &mut HashSet<VName>,
        region: Region,
        unique_outputs: impl Iterator<Item = SubExp>,
    ) {
        let mut consumed = HashSet::new();
        for v in unique_outputs {
            if let SubExp::Var(v) = v {
                consumed.insert(v);
                consumed.extend(self.analysis.aliases(v));
            }
        }
        let mut movable = Vec::with_capacity(stms.len());
        for s in stms.iter().rev() {
            let taken = s.pattern.iter().any(|p| consumed.contains(&p.name));
            let consumption = s.pattern.first().map(|p| self.analysis.consumed(p.name));
            let consuming = consumption.is_some_and(|cs| !cs.is_empty());
            movable.push(!taken && !consuming && !s.pattern.is_empty());
            if let Some(names) = consumption {
                consumed.extend(names);
            }
        }

        let mut lifted = vec![];
        for (mut s, available) in std::mem::take(stms).into_iter().zip(movable.into_iter().rev()) {
            let dependencies = free(&s);
            if available && dependencies.is_disjoint(bound) && self.can_move(&mut s, &region, &dependencies)
            {
                for p in &s.pattern {
                    bound.remove(&p.name);
                }
                lifted.push(s);
            } else {
                stms.push(s);
            }
        }
        let protect = lifted.iter().any(|s| !self.safe(s));
        for s in lifted {
            if protect && (!self.safe(&s) || matches!(region, Region::Branch { .. }) && !cheap(&s)) {
                if let Some(taken) = region.predicate() {
                    self.protect(s, taken, out);
                    continue;
                }
            }
            out.push(s);
        }
    }

    fn can_move(&self, s: &mut Stm, region: &Region, free: &HashSet<VName>) -> bool {
        // Traces observe the number of iterations. Kernel operations must
        // stay at their execution level, even when nested inside a loop.
        if super::contains(&mut s.exp, &|e| {
            matches!(e, Exp::BasicOp(BasicOp::Opaque(OpaqueOp::Trace(_), _)))
                || matches!(region, Region::Parallel(_)) && matches!(e, Exp::Op(_))
        }) || matches!(
            s.exp,
            Exp::BasicOp(BasicOp::Update(..) | BasicOp::UpdateAcc(..) | BasicOp::FlatUpdate(..))
        ) {
            return false;
        }
        // The general fallback can name primitive values. Returning an
        // unsafe array or memory needs its original allocation contract.
        if !self.safe(s) && !allocation(s) && (!primitive(s) || region.predicate().is_none()) {
            return false;
        }
        match region {
            Region::Serial { outputs, .. } => {
                !(allocation(s) && s.pattern.iter().any(|p| outputs.contains(&p.name)))
            }
            Region::Branch { sort, invariant, .. } => {
                if allocation(s) {
                    return self.in_kernel;
                }
                if !primitive(s) {
                    return false;
                }
                let needed = s.pattern.iter().any(|p| self.allocation_sizes.contains(&p.name));
                let desirable = *sort != MatchSort::Fallback
                    && (needed || *invariant && free.iter().all(|v| self.invariant(*v)));
                let trivial = matches!(s.exp, Exp::BasicOp(BasicOp::SubExp(_) | BasicOp::ArrayLit(..)));
                desirable || self.safe(s) && cheap(s) && (trivial || *sort == MatchSort::Equiv)
            }
            Region::Parallel(_) => {
                // Keep device-migrated scalar reads in the kernel.
                !matches!(&s.exp,Exp::BasicOp(BasicOp::Index(src,ds)) if
                    matches!(ds.as_slice(),[DimIndex::Fix(i)] if *i==eval::i64_lit(0))
                    && self.shape_of(*src)==Some(&[eval::i64_lit(1)]))
            }
            Region::Thread => !matches!(
                s.exp,
                Exp::Loop { .. }
                    | Exp::BasicOp(BasicOp::Index(..) | BasicOp::ArrayLit(_, TypeBase::Prim(_)))
            ),
        }
    }

    fn protect(&mut self, mut s: Stm, taken: SubExp, out: &mut Stms<GpuMem>) {
        if taken == SubExp::Constant(PrimValue::Bool(true)) {
            out.push(s);
            return;
        }
        match &mut s.exp {
            Exp::BasicOp(BasicOp::BinOp(bin, ..)) if !matches!(bin, BinOp::Pow(_)) => {
                if let Some(sf) = division(bin) {
                    *sf = Safety::Safe;
                }
            }
            Exp::BasicOp(BasicOp::Assert(cond, _)) => {
                *cond = self.protect_assert(out, &s.aux, taken, *cond)
            }
            Exp::Match {
                scrutinees,
                cases,
                dec,
                default,
            } if dec.sort == MatchSort::Fallback
                && scrutinees.len() == 1
                && cases.len() == 1
                && cases[0].pattern == [Some(PrimValue::Bool(true))]
                && default.stms.iter().all(|stmt| self.safe(stmt)) =>
            {
                scrutinees[0] = self.scalar(
                    out,
                    &s.aux,
                    PrimType::Bool,
                    BasicOp::BinOp(BinOp::LogAnd, taken, scrutinees[0]),
                );
            }
            Exp::Op(op) if matches!(&**op, MemOp::Alloc { .. }) => {
                if let MemOp::Alloc { bytes, .. } = &mut **op {
                    let t = PrimType::Int(crate::op::primitive::IntType::I64);
                    let n = self.fresh.name();
                    let b = super::binding(
                        crate::gpumem::PatElem {
                            name: n,
                            dec: MemInfo::MemPrim(t),
                        },
                        &s.aux,
                        BasicOp::SubExp(*bytes),
                    );
                    out.push(self.guard(b, taken, MatchSort::Normal));
                    *bytes = SubExp::Var(n);
                }
            }
            _ => s = self.guard(s, taken, MatchSort::Fallback),
        }
        out.push(s);
    }

    /// The original binding pattern stays outside the match. The taken
    /// arm names every result of the operation exactly once. None of the
    /// operation's local declarations escapes into the untaken arm.
    fn guard(&mut self, mut s: Stm, cond: SubExp, sort: MatchSort) -> Stm {
        let pattern = s.pattern.clone();
        let mut returns = Vec::with_capacity(pattern.len());
        let mut yes = Vec::with_capacity(pattern.len());
        let mut no = Vec::with_capacity(pattern.len());
        for p in &mut s.pattern {
            let MemInfo::MemPrim(t) = p.dec else {
                unreachable!("checked in can_move")
            };
            p.name = self.fresh.like(p.name);
            returns.push(MemInfo::MemPrim(t));
            yes.push(result(SubExp::Var(p.name)));
            let Some(value) = eval::blank(t) else {
                unreachable!("checked in can_move")
            };
            no.push(result(SubExp::Constant(value)));
        }
        Stm {
            pattern,
            aux: s.aux.clone(),
            exp: Exp::Match {
                scrutinees: vec![cond],
                cases: vec![Case {
                    pattern: vec![Some(PrimValue::Bool(true))],
                    body: Body::<GpuMem> {
                        dec: (),
                        stms: vec![s],
                        results: yes,
                    },
                }],
                default: Body::<GpuMem> {
                    dec: (),
                    stms: vec![],
                    results: no,
                },
                dec: MatchDec { returns, sort },
            },
        }
    }

    fn protect_assert(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &StmAux<()>,
        taken: SubExp,
        cond: SubExp,
    ) -> SubExp {
        let inv = self.scalar(
            out,
            aux,
            PrimType::Bool,
            BasicOp::UnOp(UnOp::Neg(PrimType::Bool), taken),
        );
        self.scalar(out, aux, PrimType::Bool, BasicOp::BinOp(BinOp::LogOr, inv, cond))
    }
}
