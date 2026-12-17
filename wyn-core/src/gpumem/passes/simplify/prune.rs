//! Trim unused control-flow results while retaining every shape, block
//! and offset required by surviving results.
use super::{children, effectful, used_names, Binding, Child, Engine, Stm};
use crate::gpumem::{
    BasicOp, Body, BranchTypeMem, Case, Exp, Ext, GpuMem, LoopForm, MemInfo, MemReturn, PrimExp, Stms,
    SubExp, VName,
};
use std::collections::HashSet;

fn retain<T>(xs: &mut Vec<T>, removed: &[bool]) {
    let mut i = 0;
    xs.retain(|_| {
        i += 1;
        !removed[i - 1]
    });
}

fn indices(expr: &mut PrimExp<Ext<VName>>, f: &mut impl FnMut(&mut Ext<VName>)) {
    match expr {
        PrimExp::Leaf(v, _) => f(v),
        PrimExp::Value(_) => {}
        PrimExp::BinOp(_, a, b) | PrimExp::CmpOp(_, a, b) => {
            indices(a, f);
            indices(b, f);
        }
        PrimExp::ConvOp(_, a) | PrimExp::UnOp(_, a) => indices(a, f),
        PrimExp::Fun(_, args, _) => {
            for a in args {
                indices(a, f);
            }
        }
    }
}

fn remap(t: &mut BranchTypeMem, mut f: impl FnMut(usize) -> Ext<VName>) {
    let MemInfo::MemArray { shape, memory, .. } = t else {
        return;
    };
    for d in shape {
        if let Ext::Ext(i) = d {
            *d = match f(*i) {
                Ext::Ext(j) => Ext::Ext(j),
                Ext::Free(v) => Ext::Free(SubExp::Var(v)),
            };
        }
    }
    if let MemReturn::ReturnsNewBlock(_, idx, lmad) = memory {
        match f(*idx) {
            Ext::Ext(j) => *idx = j,
            Ext::Free(v) => *memory = MemReturn::ReturnsInBlock(v, lmad.clone()),
        }
    }
    let (MemReturn::ReturnsNewBlock(_, _, lm) | MemReturn::ReturnsInBlock(_, lm)) = memory;
    let mut change = |x: &mut Ext<VName>| {
        if let Ext::Ext(i) = x {
            *x = f(*i);
        }
    };
    indices(&mut lm.offset.0, &mut change);
    for dim in &mut lm.dims {
        indices(&mut dim.stride.0, &mut change);
        indices(&mut dim.shape.0, &mut change);
    }
}

pub(super) fn branch(
    ps: &mut Vec<Binding>,
    cases: &mut [Case<Body<GpuMem>>],
    default: &mut Body<GpuMem>,
    returns: &mut Vec<BranchTypeMem>,
    removed: &[bool],
) {
    let mut n = 0;
    let mapping: Vec<_> = ps
        .iter()
        .zip(removed)
        .map(|(p, &r)| {
            if r {
                Ext::Free(p.name)
            } else {
                n += 1;
                Ext::Ext(n - 1)
            }
        })
        .collect();
    retain(returns, removed);
    for t in returns {
        remap(t, |i| mapping[i]);
    }
    retain(ps, removed);
    for c in cases {
        retain(&mut c.body.results, removed);
    }
    retain(&mut default.results, removed);
}

fn erase_updates(stms: &mut Stms<GpuMem>, tokens: &HashSet<VName>) -> bool {
    let mut changed = false;
    for s in stms {
        if let ([p], Exp::BasicOp(BasicOp::UpdateAcc(_, acc, ..))) = (&s.pattern[..], &s.exp) {
            if matches!(&p.dec,MemInfo::MemAcc{token,..} if tokens.contains(token)) {
                s.exp = Exp::BasicOp(BasicOp::SubExp(SubExp::Var(*acc)));
                changed = true;
            }
        }
        children(&mut s.exp, |c| {
            changed |= erase_updates(
                match c {
                    Child::Local(b) | Child::GpuBody(b) => &mut b.stms,
                    Child::Lambda(l) | Child::Combiner(l) => &mut l.body.stms,
                    Child::Kernel(k) => &mut k.stms,
                },
                tokens,
            )
        });
    }
    changed
}

impl Engine<'_> {
    pub(super) fn prune(&mut self, stm: &mut Stm, after: &HashSet<VName>) {
        let ps = &mut stm.pattern;
        if ps.iter().all(|p| after.contains(&p.name)) {
            return;
        }
        let mut live = after.clone();
        match &mut stm.exp {
            Exp::Loop { params, form, body } => {
                if let LoopForm::While(c) = form {
                    live.insert(*c);
                }
                // Each live merge value pulls in its backedge. Take the
                // transitive closure through the body and parameter types.
                loop {
                    let old = live.len();
                    for ((p, (a, _)), r) in ps.iter().zip(params.iter()).zip(&body.results) {
                        if live.contains(&p.name) || live.contains(&a.name) {
                            live.insert(a.name);
                            live.extend(used_names(&p.dec));
                            live.extend(used_names(&a.dec));
                            live.extend(used_names(r));
                        }
                    }
                    for s in body.stms.iter_mut().rev() {
                        if s.pattern.iter().any(|p| live.contains(&p.name)) || effectful(&mut s.exp) {
                            live.extend(used_names(s));
                        }
                    }
                    if live.len() == old {
                        break;
                    }
                }
                let removed: Vec<_> = params.iter().map(|(a, _)| !live.contains(&a.name)).collect();
                if removed.contains(&true) {
                    retain(params, &removed);
                    retain(ps, &removed);
                    retain(&mut body.results, &removed);
                    body.stms.retain_mut(|s| {
                        s.pattern.iter().any(|p| live.contains(&p.name)) || effectful(&mut s.exp)
                    });
                    self.changed = true;
                }
            }
            Exp::Match {
                cases, default, dec, ..
            } => {
                loop {
                    let old = live.len();
                    for (p, t) in ps.iter().zip(&mut dec.returns) {
                        if live.contains(&p.name) {
                            live.extend(used_names(&p.dec));
                            remap(t, |i| {
                                live.insert(ps[i].name);
                                Ext::Ext(i)
                            });
                        }
                    }
                    if old == live.len() {
                        break;
                    }
                }
                let removed: Vec<_> = ps.iter().map(|p| !live.contains(&p.name)).collect();
                if removed.contains(&true) {
                    branch(ps, cases, default, &mut dec.returns, &removed);
                    self.changed = true;
                }
            }
            Exp::WithAcc(inputs, l) => {
                live.extend(used_names(ps));
                let mut offset = 0;
                let mut tokens = HashSet::new();
                for (i, input) in inputs.iter().enumerate() {
                    let end = offset + input.arrays.len();
                    if !ps[offset..end].iter().any(|p| live.contains(&p.name)) {
                        tokens.insert(l.params[i].name);
                    }
                    offset = end;
                }
                if !tokens.is_empty() {
                    self.changed |= erase_updates(&mut l.body.stms, &tokens);
                }
                for i in (offset..ps.len()).rev() {
                    if !live.contains(&ps[i].name) {
                        ps.remove(i);
                        l.body.results.remove(inputs.len() + i - offset);
                        l.return_types.remove(inputs.len() + i - offset);
                        self.changed = true;
                    }
                }
            }
            _ => {}
        }
    }
}
