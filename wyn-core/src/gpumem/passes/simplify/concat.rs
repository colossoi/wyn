//! Merge neighbouring literal or repeated runs, leaving arbitrary intervening
//! arguments untouched. Each new run has its own explicit memory binding.
use super::{certify, eval, Binding, Engine, Stm};
use crate::gpumem::passes::{layout, walk::emit_prim};
use crate::gpumem::{
    ArrayIn, BasicOp, Certs, Exp, GpuMem, Lmad, MemInfo, MemOp, PatElem, Space, StmAux, Stms, SubExp, Type,
    TypeBase, VName,
};
use crate::op::primitive::{BinOp, IntType, Overflow};

enum Run {
    Literal(Vec<SubExp>),
    Repeat(Vec<SubExp>, SubExp),
    Other,
}

struct Argument {
    source: VName,
    run: Run,
    certs: Certs,
}

impl Argument {
    fn join(&mut self, next: &Self) -> bool {
        match (&mut self.run, &next.run) {
            (Run::Literal(a), Run::Literal(b)) => a.extend(b),
            (Run::Repeat(a, x), Run::Repeat(b, y)) if x == y => a.extend(b),
            _ => return false,
        }
        certify(&mut self.certs, &next.certs);
        true
    }
}

impl Engine<'_> {
    fn run(&self, v: VName) -> Argument {
        let (run, certs) = match self.def(v) {
            Some((BasicOp::ArrayLit(xs, _), cs)) => (Run::Literal(xs.clone()), cs.clone()),
            Some((BasicOp::Replicate(shape, x), cs)) if shape.len() == 1 => {
                let r = if shape[0] == eval::i64_lit(1) {
                    Run::Literal(vec![*x])
                } else {
                    Run::Repeat(shape.clone(), *x)
                };
                (r, cs.clone())
            }
            _ => (Run::Other, vec![]),
        };
        Argument {
            source: v,
            run,
            certs,
        }
    }

    fn materialize_run(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &StmAux<()>,
        arg: Argument,
        row: &Type,
    ) -> Option<VName> {
        let mut dec = self.types.get(&arg.source)?.clone();
        let MemInfo::MemArray {
            element,
            shape,
            memory,
            ..
        } = &mut dec
        else {
            return None;
        };
        let mut aux = aux.clone();
        certify(&mut aux.certs, &arg.certs);
        let op = match arg.run {
            Run::Literal(xs) => {
                let n = eval::i64_lit(xs.len() as i64);
                if shape[0] == n {
                    return Some(arg.source);
                }
                shape[0] = n;
                BasicOp::ArrayLit(xs, row.clone())
            }
            Run::Repeat(ws, x) if ws.len() > 1 => {
                let n = ws[1..].iter().fold(ws[0], |total, &w| {
                    self.scalar(
                        out,
                        &aux,
                        layout::I64,
                        BasicOp::BinOp(BinOp::Add(IntType::I64, Overflow::Wrap), total, w),
                    )
                });
                shape[0] = n;
                BasicOp::Replicate(vec![n], x)
            }
            _ => return Some(arg.source),
        };
        let space = match self.types.get(&memory.block)? {
            MemInfo::MemMem(Space::Scalar(..)) => Space::Scalar(shape.clone(), *element),
            MemInfo::MemMem(space) => space.clone(),
            _ => return None,
        };
        let size = shape.iter().fold(layout::lit(element.storage_bytes()), |n, &d| {
            layout::mul(&n, layout::index(d))
        });
        let bytes = emit_prim(&size.0, out, self.fresh, &aux).0;
        let block = self.fresh.name();
        out.push(Stm {
            pattern: vec![PatElem {
                name: block,
                dec: MemInfo::MemMem(space.clone()),
            }],
            aux: aux.clone(),
            exp: Exp::Op(Box::new(MemOp::Alloc { bytes, space })),
        });
        *memory = ArrayIn {
            block,
            lmad: Lmad {
                offset: layout::lit(0),
                dims: layout::dense(shape, layout::lit(1)),
            },
        };
        Some(self.emit(out, &aux, dec, op))
    }

    pub(super) fn concat(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &mut StmAux<()>,
        p: &Binding,
        axis: usize,
        first: VName,
        rest: &[VName],
        length: SubExp,
    ) -> Option<BasicOp> {
        let mut args = vec![];
        let mut changed = false;
        for v in std::iter::once(&first).chain(rest) {
            if self.shape_of(*v).is_some_and(|s| s.contains(&eval::i64_lit(0))) {
                changed = true;
                continue;
            }
            if let Some((
                BasicOp::Concat {
                    axis: d, first, rest, ..
                },
                certs,
            )) = self.def(*v)
            {
                if *d == axis {
                    args.push(*first);
                    args.extend(rest);
                    certify(&mut aux.certs, certs);
                    changed = true;
                    continue;
                }
            }
            args.push(*v);
        }
        let (&v, tail) = args.split_first()?;
        if tail.is_empty() {
            return Some(BasicOp::Replicate(vec![], SubExp::Var(v)));
        }
        if let Some((BasicOp::Rearrange(_, perm), _)) = self.def(v) {
            let transposed = args
                .iter()
                .map(|v| match self.def(*v) {
                    Some((BasicOp::Rearrange(x, order), cs)) if order == perm => Some((*x, cs)),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>();
            if let Some(inputs) = transposed {
                let dec = self.undo_permutation(p, perm)?;
                for (_, cs) in &inputs {
                    certify(&mut aux.certs, cs);
                }
                let op = BasicOp::Concat {
                    axis: perm[axis],
                    first: inputs[0].0,
                    rest: inputs[1..].iter().map(|(x, _)| *x).collect(),
                    length,
                };
                let perm = perm.clone();
                let name = self.emit(out, aux, dec, op);
                return Some(BasicOp::Rearrange(name, perm));
            }
        }
        if axis == 0 {
            let mut runs: Vec<Argument> = vec![];
            for &v in &args {
                let next = self.run(v);
                if !runs.last_mut().is_some_and(|r| r.join(&next)) {
                    runs.push(next);
                }
            }
            if runs.len() < args.len() {
                let MemInfo::MemArray {
                    element,
                    shape,
                    uniqueness,
                    ..
                } = &p.dec
                else {
                    return None;
                };
                let row = if shape.len() == 1 {
                    TypeBase::Prim(*element)
                } else {
                    TypeBase::Array(*element, shape[1..].to_vec(), *uniqueness)
                };
                if runs.len() == 1 {
                    let arg = runs.pop()?;
                    certify(&mut aux.certs, &arg.certs);
                    return match arg.run {
                        Run::Literal(xs) => Some(BasicOp::ArrayLit(xs, row)),
                        Run::Repeat(_, x) => Some(BasicOp::Replicate(vec![length], x)),
                        Run::Other => None,
                    };
                }
                let mut fresh = vec![];
                args = runs
                    .into_iter()
                    .map(|a| self.materialize_run(&mut fresh, aux, a, &row))
                    .collect::<Option<_>>()?;
                out.extend(fresh);
                changed = true;
            }
        }
        changed.then(|| BasicOp::Concat {
            axis,
            first: args[0],
            rest: args[1..].to_vec(),
            length,
        })
    }
}
