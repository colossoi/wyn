//! Structural simplifications preserve the order of result positions.
use super::super::walk::{Names, NamesMut};
use super::{binding, certify, constant, eval, used_names, without_uniqueness, Binding, Engine, Stm};
use crate::gpumem::{
    Attr, BasicOp, Body, BranchTypeMem, Case, Exp, FParam, GpuMem, Lambda, LoopForm, MatchDec, MatchSort,
    MemInfo, MemOp, PatElem, StmAux, Stms, SubExp, SubExpRes, VName, WithAccInput,
};
use crate::op::primitive::{BinOp, CmpOp, ConvOp, IntType, PrimType, PrimValue, UnOp};
use std::collections::{HashMap, HashSet};

fn result(value: SubExp) -> SubExpRes {
    SubExpRes { value, certs: vec![] }
}

fn emit_results(out: &mut Stms<GpuMem>, ps: &[Binding], aux: &StmAux<()>, rs: &[SubExpRes]) {
    for (p, r) in ps.iter().zip(rs) {
        let mut b = binding(p.clone(), aux, BasicOp::SubExp(r.value));
        certify(&mut b.aux.certs, &r.certs);
        out.push(b);
    }
}

fn inline(out: &mut Stms<GpuMem>, ps: &[Binding], aux: &StmAux<()>, b: &mut Body<GpuMem>) {
    for s in &mut b.stms {
        certify(&mut s.aux.certs, &aux.certs);
    }
    out.append(&mut b.stms);
    emit_results(out, ps, aux, &b.results);
}

impl Engine<'_> {
    pub(super) fn control(&mut self, stm: &mut Stm, out: &mut Stms<GpuMem>) -> bool {
        let Stm { exp, pattern, aux } = stm;
        match exp {
            Exp::Loop { params, form, body } => {
                if let LoopForm::For { index, ty, bound } = *form {
                    if let Some(n) = eval::integer(bound) {
                        let unroll = aux.attrs.remove(&Attr::Name("unroll".into()));
                        if n <= 1 || unroll {
                            let mut state: Vec<_> = params.iter().map(|(_, x)| result(*x)).collect();
                            for i in 0..n {
                                state = self.iteration(out, aux, params, state, (index, ty, i), body);
                            }
                            emit_results(out, pattern, aux, &state);
                            return true;
                        }
                    }
                    if let ([(p, init)], [dst]) = (&params[..], &pattern[..]) {
                        if let Some(op) =
                            self.closed_form(out, aux, p.name, *init, (index, ty, bound), body)
                        {
                            out.push(binding(dst.clone(), aux, op));
                            return true;
                        }
                    }
                } else if let LoopForm::While(c) = form {
                    if params
                        .iter()
                        .any(|(p, x)| p.name == *c && constant(*x) == Some(PrimValue::Bool(false)))
                    {
                        let rs: Vec<_> = params.iter().map(|(_, x)| result(*x)).collect();
                        emit_results(out, pattern, aux, &rs);
                        return true;
                    }
                }
                self.extract_invariants(out, pattern, aux, params, form, body);
            }
            Exp::Match {
                scrutinees,
                cases,
                default,
                dec,
            } => {
                let before = cases.len();
                cases.retain(|case| {
                    !scrutinees
                        .iter()
                        .zip(&case.pattern)
                        .any(|(x, p)| constant(*x).zip(*p).is_some_and(|(a, b)| a != b))
                });
                if let Some(i) = cases.iter().position(|case| {
                    scrutinees.iter().zip(&case.pattern).all(|(x, p)| p.is_none() || constant(*x) == *p)
                }) {
                    *default = cases.remove(i).body;
                    cases.truncate(i);
                }
                self.changed |= before != cases.len();
                if cases.is_empty() {
                    inline(out, pattern, aux, default);
                    return true;
                }
                if let [case] = &mut cases[..] {
                    if dec.sort == MatchSort::Fallback && case.body.stms.iter().all(|s| self.safe(s)) {
                        inline(out, pattern, aux, &mut case.body);
                        return true;
                    }
                    if let ([p], [cond], [Some(PrimValue::Bool(test))]) =
                        (&pattern[..], &scrutinees[..], &case.pattern[..])
                    {
                        let (t, f) = if *test { (&case.body, &*default) } else { (&*default, &case.body) };
                        if let Some(op) = self.conditional(out, aux, p, *cond, t, f) {
                            certify(&mut aux.certs, &t.results[0].certs);
                            certify(&mut aux.certs, &f.results[0].certs);
                            out.push(binding(p.clone(), aux, op));
                            return true;
                        }
                    }
                }
                self.branch_results(out, pattern, aux, scrutinees, cases, default, dec);
            }
            Exp::WithAcc(inputs, l) => {
                self.extract_acc(out, pattern, aux, inputs, l);
                if inputs.is_empty() {
                    inline(out, pattern, aux, &mut l.body);
                    return true;
                }
            }
            Exp::Op(op) => {
                if let MemOp::Alloc { bytes, .. } = &**op {
                    if !aux.certs.is_empty() && eval::integer(*bytes).is_some_and(|n| n >= 0) {
                        aux.certs.clear();
                        self.changed = true;
                    }
                }
            }
            _ => {}
        }
        false
    }

    /// Each unrolled iteration binds the whole previous state simultaneously.
    fn iteration(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &StmAux<()>,
        params: &[(FParam<GpuMem>, SubExp)],
        state: Vec<SubExpRes>,
        (index, ty, i): (VName, IntType, i128),
        body: &Body<GpuMem>,
    ) -> Vec<SubExpRes> {
        let mut copied = body.clone();
        let mut names = HashMap::new();
        names.insert(index, self.fresh.name());
        for (p, _) in params {
            names.insert(p.name, self.fresh.like(p.name));
        }
        copied.names(&mut |&v, binder| {
            if binder {
                names.insert(v, self.fresh.like(v));
            }
        });
        let mut rename = |v: &mut VName, _| {
            if let Some(&new) = names.get(v) {
                *v = new;
            }
        };
        copied.names_mut(&mut rename);
        out.push(binding(
            PatElem {
                name: names[&index],
                dec: MemInfo::MemPrim(PrimType::Int(ty)),
            },
            aux,
            BasicOp::SubExp(SubExp::Constant(eval::int(ty, i))),
        ));
        let mut ps: Vec<_> = params
            .iter()
            .map(|(p, _)| PatElem {
                name: p.name,
                dec: without_uniqueness(&p.dec),
            })
            .collect();
        ps.names_mut(&mut rename);
        emit_results(out, &ps, aux, &state);
        out.extend(copied.stms);
        copied.results
    }

    fn closed_form(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &StmAux<()>,
        param: VName,
        init: SubExp,
        (index, ty, bound): (VName, IntType, SubExp),
        body: &Body<GpuMem>,
    ) -> Option<BasicOp> {
        let ([s], [r]) = (&body.stms[..], &body.results[..]) else {
            return None;
        };
        let Exp::BasicOp(BasicOp::BinOp(op, x, y)) = s.exp else {
            return None;
        };
        if s.pattern.first().map(|p| SubExp::Var(p.name)) != Some(r.value)
            || !r.certs.is_empty()
            || !s.aux.certs.is_empty()
        {
            return None;
        }
        let step = if x == SubExp::Var(param) {
            y
        } else if y == SubExp::Var(param) {
            x
        } else {
            return None;
        };
        if step == SubExp::Var(param) || step == SubExp::Var(index) {
            return None;
        }
        let zero = SubExp::Constant(eval::int(ty, 0));
        match op {
            BinOp::Add(t, overflow) => {
                let mut n = self.scalar(
                    out,
                    aux,
                    PrimType::Int(ty),
                    BasicOp::BinOp(BinOp::SMax(ty), zero, bound),
                );
                if ty != t {
                    n = self.scalar(
                        out,
                        aux,
                        PrimType::Int(t),
                        BasicOp::ConvOp(ConvOp::SExt(ty, t), n),
                    );
                }
                let delta = self.scalar(
                    out,
                    aux,
                    PrimType::Int(t),
                    BasicOp::BinOp(BinOp::Mul(t, overflow), n, step),
                );
                Some(BasicOp::BinOp(op, init, delta))
            }
            BinOp::LogAnd | BinOp::LogOr => {
                let cmp = if op == BinOp::LogAnd { CmpOp::Sle(ty) } else { CmpOp::Slt(ty) };
                let (x, y) = if op == BinOp::LogAnd { (bound, zero) } else { (zero, bound) };
                let taken = self.scalar(out, aux, PrimType::Bool, BasicOp::CmpOp(cmp, x, y));
                let opposite = if op == BinOp::LogAnd { BinOp::LogOr } else { BinOp::LogAnd };
                let val = self.scalar(out, aux, PrimType::Bool, BasicOp::BinOp(opposite, taken, step));
                Some(BasicOp::BinOp(op, init, val))
            }
            _ => None,
        }
    }

    fn extract_invariants(
        &mut self,
        out: &mut Stms<GpuMem>,
        ps: &mut Vec<Binding>,
        aux: &StmAux<()>,
        params: &mut Vec<(FParam<GpuMem>, SubExp)>,
        form: &LoopForm,
        body: &mut Body<GpuMem>,
    ) {
        let mut remaining: HashSet<_> = params.iter().map(|(p, _)| p.name).collect();
        loop {
            let n = remaining.len();
            for (((p, x), dst), r) in params.iter().zip(ps.iter()).zip(&body.results) {
                if matches!(form,LoopForm::While(c) if *c==p.name) {
                    continue;
                }
                if !used_names(&p.dec).is_disjoint(&remaining) {
                    continue;
                }
                let nested = matches!(x,SubExp::Var(v) if self.loop_values.get(v)==Some(&(r.value,SubExp::Var(dst.name))));
                let empty =
                    matches!(&p.dec,MemInfo::MemArray{shape,..} if shape.contains(&eval::i64_lit(0)));
                if r.value == SubExp::Var(p.name) || *x == r.value || nested || empty {
                    remaining.remove(&p.name);
                }
            }
            if n == remaining.len() {
                break;
            }
        }
        for i in (0..params.len()).rev() {
            if !remaining.contains(&params[i].0.name) {
                let (p, x) = params.remove(i);
                let param = PatElem {
                    name: p.name,
                    dec: without_uniqueness(&p.dec),
                };
                out.push(binding(param, aux, BasicOp::SubExp(x)));
                out.push(binding(ps.remove(i), aux, BasicOp::SubExp(x)));
                body.results.remove(i);
                self.changed = true;
            }
        }
    }

    fn conditional(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &StmAux<()>,
        p: &Binding,
        c: SubExp,
        t: &Body<GpuMem>,
        f: &Body<GpuMem>,
    ) -> Option<BasicOp> {
        if !t.stms.is_empty() || !f.stms.is_empty() {
            return None;
        }
        let ([x], [y]) = (&t.results[..], &f.results[..]) else {
            return None;
        };
        let (x, y) = (x.value, y.value);
        if x == y {
            return Some(BasicOp::SubExp(x));
        }
        let invariant =
            |a, b| matches!(a,SubExp::Var(v) if self.loop_values.get(&v)==Some(&(b,SubExp::Var(p.name))));
        if invariant(x, y) {
            return Some(BasicOp::SubExp(x));
        }
        if invariant(y, x) {
            return Some(BasicOp::SubExp(y));
        }
        let neg = UnOp::Neg(PrimType::Bool);
        match p.dec {
            MemInfo::MemPrim(PrimType::Bool) => {
                if constant(y) == Some(PrimValue::Bool(false)) {
                    return Some(BasicOp::BinOp(BinOp::LogAnd, c, x));
                }
                if constant(x) == Some(PrimValue::Bool(true)) {
                    return Some(BasicOp::BinOp(BinOp::LogOr, c, y));
                }
                let inv = self.scalar(out, aux, PrimType::Bool, BasicOp::UnOp(neg, c));
                let yes = self.scalar(out, aux, PrimType::Bool, BasicOp::BinOp(BinOp::LogAnd, c, x));
                let no = self.scalar(out, aux, PrimType::Bool, BasicOp::BinOp(BinOp::LogAnd, inv, y));
                Some(BasicOp::BinOp(BinOp::LogOr, yes, no))
            }
            MemInfo::MemPrim(PrimType::Int(ty)) => match (eval::integer(x), eval::integer(y)) {
                (Some(1), Some(0)) => Some(BasicOp::ConvOp(ConvOp::BToI(ty), c)),
                (Some(0), Some(1)) => {
                    let inv = self.scalar(out, aux, PrimType::Bool, BasicOp::UnOp(neg, c));
                    Some(BasicOp::ConvOp(ConvOp::BToI(ty), inv))
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn branch_results(
        &mut self,
        out: &mut Stms<GpuMem>,
        ps: &mut Vec<Binding>,
        aux: &StmAux<()>,
        scrutinees: &[SubExp],
        cases: &mut [Case<Body<GpuMem>>],
        default: &mut Body<GpuMem>,
        dec: &mut MatchDec<BranchTypeMem>,
    ) {
        let mut locals = HashSet::new();
        for b in cases.iter().map(|c| &c.body).chain(std::iter::once(&*default)) {
            b.stms.names(&mut |&v, binder| {
                if binder {
                    locals.insert(v);
                }
            });
        }
        let mut removed = vec![false; ps.len()];
        for i in 0..ps.len() {
            let free = |r: &SubExpRes| used_names(r).is_disjoint(&locals);
            let d = &default.results[i];
            if !free(d) || cases.iter().any(|c| !free(&c.body.results[i])) {
                continue;
            }
            if cases.iter().all(|c| c.body.results[i].value == d.value) {
                let mut b = binding(ps[i].clone(), aux, BasicOp::SubExp(d.value));
                certify(&mut b.aux.certs, &d.certs);
                for c in cases.iter() {
                    certify(&mut b.aux.certs, &c.body.results[i].certs);
                }
                out.push(b);
                removed[i] = true;
            } else if ps.len() > 1 && matches!(ps[i].dec, MemInfo::MemPrim(_)) {
                let body = |r: &SubExpRes| Body::<GpuMem> {
                    dec: (),
                    stms: vec![],
                    results: vec![r.clone()],
                };
                out.push(Stm {
                    pattern: vec![ps[i].clone()],
                    aux: aux.clone(),
                    exp: Exp::Match {
                        scrutinees: scrutinees.to_vec(),
                        cases: cases
                            .iter()
                            .map(|c| Case {
                                pattern: c.pattern.clone(),
                                body: body(&c.body.results[i]),
                            })
                            .collect(),
                        default: body(d),
                        dec: MatchDec {
                            sort: dec.sort,
                            returns: vec![dec.returns[i].clone()],
                        },
                    },
                });
                removed[i] = true;
            }
        }
        if removed.contains(&true) {
            self.changed = true;
            super::prune::branch(ps, cases, default, &mut dec.returns, &removed);
        }
    }

    fn extract_acc(
        &mut self,
        out: &mut Stms<GpuMem>,
        ps: &mut Vec<Binding>,
        aux: &StmAux<()>,
        inputs: &mut Vec<WithAccInput<GpuMem>>,
        l: &mut Lambda<GpuMem>,
    ) {
        let mut locals = HashSet::new();
        l.params.names(&mut |&v, binder| {
            if binder {
                locals.insert(v);
            }
        });
        l.body.stms.names(&mut |&v, binder| {
            if binder {
                locals.insert(v);
            }
        });
        let mut offset = inputs.iter().map(|i| i.arrays.len()).sum::<usize>();
        for i in (inputs.len()..l.body.results.len()).rev() {
            if used_names(&l.body.results[i]).is_disjoint(&locals) {
                let p = ps.remove(offset + i - inputs.len());
                let r = l.body.results.remove(i);
                emit_results(out, &[p], aux, &[r]);
                l.return_types.remove(i);
                self.changed = true;
            }
        }
        let used = used_names(&l.body.stms);
        for i in (0..inputs.len()).rev() {
            let n = inputs.len();
            offset -= inputs[i].arrays.len();
            let a = l.params[n + i].name;
            if l.body.results[i].value == SubExp::Var(a)
                && !used.contains(&a)
                && !used.contains(&l.params[i].name)
            {
                let input = inputs.remove(i);
                for v in input.arrays {
                    out.push(binding(ps.remove(offset), aux, BasicOp::SubExp(SubExp::Var(v))));
                }
                l.params.remove(n + i);
                l.params.remove(i);
                l.return_types.remove(i);
                l.body.results.remove(i);
                self.changed = true;
            }
        }
    }
}
