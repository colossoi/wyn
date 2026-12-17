//! Index producer views directly. Generate index arithmetic as ordinary
//! primitive statements so substitution and folding also apply to them.
#[path = "symbolic.rs"]
mod symbolic;
use super::{certify, eval, Binding, Engine};
use crate::gpumem::passes::layout;
use crate::gpumem::{
    ArrayIn, BasicOp, Body, Case, DimIndex, Exp, GpuMem, MatchDec, MatchSort, MemInfo, PatElem, Statement,
    StmAux, Stms, SubExp, SubExpRes, VName,
};
use crate::op::primitive::{BinOp, CmpOp, ConvOp, IntType, Overflow, PrimType, PrimValue, Safety};
pub(super) use symbolic::MapResult;
use DimIndex::{Fix, Slice};
use IntType::I64;
use SubExp::{Constant, Var};

fn fixed(ds: &[DimIndex<SubExp>]) -> Option<Vec<SubExp>> {
    ds.iter().map(|d| if let Fix(x) = d { Some(*x) } else { None }).collect()
}

impl Engine<'_> {
    /// Eliminating the copy changes the physical owner. Only a read-only
    /// consumer can use that owner. A slice of a same-depth copy may feed
    /// an in-place update of its source, even if it looks independent here.
    fn read_only_slice(
        &mut self,
        p: &mut Binding,
        source: VName,
        ds: &[DimIndex<SubExp>],
        copy: bool,
        order: &[usize],
    ) -> Option<BasicOp> {
        let depth = self.depth.get(&source).copied().unwrap_or(0);
        if self.fixed.contains(&p.name)
            || self.consumed.contains(&p.name)
            || self.consumed.contains(&source)
            || !self.analysis.aliases(source).is_disjoint(&self.consumed)
            || (copy && depth == self.loop_depth)
        {
            return None;
        }
        let MemInfo::MemArray { memory: src, .. } = self.types.get(&source)? else {
            return None;
        };
        let MemInfo::MemArray { memory, .. } = &mut p.dec else {
            return None;
        };
        let mut lmad = layout::slice(&src.lmad, ds)?;
        if !order.is_empty() {
            lmad = layout::forward(&BasicOp::Rearrange(source, order.to_vec()), &lmad)?;
        }
        // Commit the new owner only if every dependent view can follow it.
        // Escaping arrays have a fixed result contract.
        let mut pending = vec![(p.name, lmad.clone())];
        let mut updates = vec![];
        while let Some((name, layout)) = pending.pop() {
            if let Some(users) = self.views.get(&name) {
                for (v, op) in users {
                    if self.fixed.contains(v) || self.consumed.contains(v) {
                        return None;
                    }
                    let view = layout::forward(op, &layout)?;
                    pending.push((*v, view.clone()));
                    updates.push((
                        *v,
                        ArrayIn {
                            block: src.block,
                            lmad: view,
                        },
                    ));
                }
            }
        }
        self.rebound.extend(updates);
        memory.block = src.block;
        memory.lmad = lmad;
        Some(
            if ds.is_empty() || self.full(source, ds) && ds.iter().all(|d| matches!(d, Slice { .. })) {
                BasicOp::SubExp(Var(source))
            } else {
                BasicOp::Index(source, ds.to_vec())
            },
        )
    }

    pub(super) fn full(&self, v: VName, slice: &[DimIndex<SubExp>]) -> bool {
        let Some(shape) = self.shape_of(v) else {
            return false;
        };
        shape.len() == slice.len()
            && shape.iter().zip(slice).all(|(n, d)| match d {
                Fix(i) => *i == eval::i64_lit(0) && *n == eval::i64_lit(1),
                Slice {
                    start,
                    length,
                    stride,
                } => *start == eval::i64_lit(0) && *length == *n && *stride == eval::i64_lit(1),
            })
    }

    pub(super) fn compose_slice(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &StmAux<()>,
        first: &[DimIndex<SubExp>],
        second: &[DimIndex<SubExp>],
    ) -> Option<Vec<DimIndex<SubExp>>> {
        if first.iter().filter(|x| matches!(x, Slice { .. })).count() != second.len() {
            return None;
        }
        let mut next = second.iter();
        let mut combined = Vec::with_capacity(first.len());
        let mut emit = |op, x, y| self.scalar(out, aux, PrimType::Int(I64), BasicOp::BinOp(op, x, y));
        let mul = BinOp::Mul(I64, Overflow::Wrap);
        for dim in first {
            let Slice { start, stride, .. } = *dim else {
                combined.push(dim.clone());
                continue;
            };
            let d = next.next()?;
            let i = match d {
                Fix(i) | Slice { start: i, .. } => *i,
            };
            let offset = emit(mul, i, stride);
            let idx = emit(BinOp::Add(I64, Overflow::Wrap), start, offset);
            combined.push(match *d {
                Fix(_) => Fix(idx),
                Slice {
                    length, stride: s, ..
                } => Slice {
                    start: idx,
                    length,
                    stride: emit(mul, s, stride),
                },
            });
        }
        Some(combined)
    }

    fn reshape_index(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &StmAux<()>,
        source: VName,
        ds: &[DimIndex<SubExp>],
        shape: &[SubExp],
    ) -> Option<BasicOp> {
        let coords = fixed(ds)?;
        let old = self.shape_of(source)?.to_vec();
        if coords.len() != shape.len() {
            return None;
        }
        let mut emit = |op, x, y| self.scalar(out, aux, PrimType::Int(I64), BasicOp::BinOp(op, x, y));
        let mut flat = eval::i64_lit(0);
        for (&n, i) in shape.iter().zip(coords) {
            let base = emit(BinOp::Mul(I64, Overflow::Wrap), flat, n);
            flat = emit(BinOp::Add(I64, Overflow::Wrap), base, i);
        }
        let mut indices = vec![];
        for (i, &n) in old.iter().enumerate().rev() {
            if i == 0 {
                indices.push(Fix(flat));
            } else {
                indices.push(Fix(emit(BinOp::SMod(I64, Safety::Safe), flat, n)));
                flat = emit(BinOp::SDiv(I64, Safety::Safe), flat, n);
            }
        }
        indices.reverse();
        Some(BasicOp::Index(source, indices))
    }

    fn iota_index(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &StmAux<()>,
        dim: &DimIndex<SubExp>,
        start: SubExp,
        stride: SubExp,
        t: IntType,
    ) -> BasicOp {
        let ty = PrimType::Int(t);
        let mut convert = |i| {
            if t == I64 {
                i
            } else {
                self.scalar(out, aux, ty, BasicOp::ConvOp(ConvOp::SExt(I64, t), i))
            }
        };
        let idx = convert(match *dim {
            Fix(i) | Slice { start: i, .. } => i,
        });
        let slice =
            if let Slice { length, stride, .. } = *dim { Some((length, convert(stride))) } else { None };
        let mul = BinOp::Mul(t, Overflow::Wrap);
        let offset = self.scalar(out, aux, ty, BasicOp::BinOp(mul, idx, stride));
        let add = BasicOp::BinOp(BinOp::Add(t, Overflow::Wrap), start, offset);
        if let Some((length, s)) = slice {
            let first = self.scalar(out, aux, ty, add);
            let step = self.scalar(out, aux, ty, BasicOp::BinOp(mul, s, stride));
            BasicOp::Iota {
                length,
                start: first,
                stride: step,
                element: t,
            }
        } else {
            add
        }
    }

    pub(super) fn index(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &mut StmAux<()>,
        p: &mut Binding,
        v: VName,
        ds: &[DimIndex<SubExp>],
    ) -> Option<BasicOp> {
        if self.full(v, ds) && ds.iter().all(|d| matches!(d, Slice { .. })) {
            return Some(BasicOp::SubExp(Var(v)));
        }
        if let Some(Fix(i)) = ds.first() {
            if *i != eval::i64_lit(0) && self.shape_of(v)?.first() == Some(&eval::i64_lit(1)) {
                let mut slice = ds.to_vec();
                slice[0] = Fix(eval::i64_lit(0));
                return Some(BasicOp::Index(v, slice));
            }
        }
        // Preserve partially indexed transposes for register tiling unless
        // all the permuted dimensions are fixed by the leading indices.
        if let Some((BasicOp::Rearrange(src, perm), cs)) = self.def(v) {
            let leading = ds.iter().take_while(|d| matches!(d, Fix(_))).count();
            if perm.len() != ds.len() {
                return None;
            }
            if perm.iter().enumerate().skip(leading).all(|(i, &j)| i == j) {
                let mut original = ds.to_vec();
                for (&i, d) in perm.iter().zip(ds) {
                    *original.get_mut(i)? = d.clone();
                }
                certify(&mut aux.certs, cs);
                return Some(BasicOp::Index(*src, original));
            }
            if ds.iter().any(|d| matches!(d, Fix(_))) {
                return None;
            }
        }
        if let Some(op) = self.symbolic_index(out, aux, p, v, ds) {
            return Some(op);
        }
        let (src, cs) = self.def(v)?.clone();
        let scalar = matches!(p.dec, MemInfo::MemPrim(_));
        let mut a = aux.clone();
        certify(&mut a.certs, &cs);
        let new = match src {
            BasicOp::Index(x, first) => BasicOp::Index(x, self.compose_slice(out, &a, &first, ds)?),
            BasicOp::Iota {
                start,
                stride,
                element,
                ..
            } if ds.len() == 1 => self.iota_index(out, &a, &ds[0], start, stride, element),
            BasicOp::Reshape(x, s)
                if self.shape_of(x)?.len() == ds.len() && (s.is_coercion() || ds.len() == 1) =>
            {
                BasicOp::Index(x, ds.to_vec())
            }
            BasicOp::Reshape(x, s) => self.reshape_index(out, &a, x, ds, &s.shape)?,
            BasicOp::Replicate(shape, x) if scalar && shape.len() <= ds.len() => {
                let rest = &ds[shape.len()..];
                if rest.is_empty() {
                    BasicOp::SubExp(x)
                } else if let Var(v) = x {
                    BasicOp::Index(v, rest.to_vec())
                } else {
                    return None;
                }
            }
            BasicOp::Replicate(shape, Var(src))
                if shape.len() <= ds.len() && fixed(&ds[..shape.len()]).is_some() =>
            {
                self.read_only_slice(p, src, &ds[shape.len()..], shape.is_empty(), &[])?
            }
            BasicOp::Replicate(shape, x) if !shape.is_empty() && !scalar => {
                let (outer, inner) = ds.split_at_checked(shape.len())?;
                let dims = outer
                    .iter()
                    .filter_map(|d| if let Slice { length, .. } = d { Some(*length) } else { None })
                    .collect::<Vec<_>>();
                if dims.is_empty() {
                    return None;
                }
                // All replicated rows agree. Apply the inner slice once,
                // then repeat it only as many times as this slice needs.
                let row = if inner.is_empty() {
                    x
                } else if let Var(src) = x {
                    if self.full(src, inner) && inner.iter().all(|d| matches!(d, Slice { .. })) {
                        x
                    } else {
                        let mut dec = self.types.get(&src)?.clone();
                        let MemInfo::MemArray {
                            shape,
                            memory,
                            element,
                            ..
                        } = &mut dec
                        else {
                            return None;
                        };
                        memory.lmad = layout::slice(&memory.lmad, inner)?;
                        *shape = inner
                            .iter()
                            .filter_map(|d| if let Slice { length, .. } = d { Some(*length) } else { None })
                            .collect();
                        if shape.is_empty() {
                            dec = MemInfo::MemPrim(*element);
                        }
                        Var(self.emit(out, &a, dec, BasicOp::Index(src, inner.to_vec())))
                    }
                } else {
                    return None;
                };
                BasicOp::Replicate(dims, row)
            }
            BasicOp::Replicate(_, x @ Constant(_)) if !scalar => {
                let MemInfo::MemArray { shape, .. } = &p.dec else {
                    return None;
                };
                BasicOp::Replicate(shape.clone(), x)
            }
            BasicOp::Scratch(t, _) if scalar => BasicOp::SubExp(Constant(eval::blank(t)?)),
            BasicOp::Scratch(t, _) => BasicOp::Scratch(
                t,
                ds.iter()
                    .filter_map(|d| if let Slice { length, .. } = d { Some(*length) } else { None })
                    .collect(),
            ),
            BasicOp::ArrayLit(xs, _) if !ds.is_empty() => {
                let Fix(i) = ds[0] else {
                    return None;
                };
                let x = *xs.get(usize::try_from(eval::integer(i)?).ok()?)?;
                if ds.len() == 1 && scalar {
                    BasicOp::SubExp(x)
                } else if let Var(x) = x {
                    if scalar {
                        BasicOp::Index(x, ds[1..].to_vec())
                    } else {
                        self.read_only_slice(p, x, &ds[1..], false, &[])?
                    }
                } else {
                    return None;
                }
            }
            BasicOp::ArrayVal(xs, _) if ds.len() == 1 => {
                let Fix(i) = ds[0] else {
                    return None;
                };
                BasicOp::SubExp(Constant(*xs.get(usize::try_from(eval::integer(i)?).ok()?)?))
            }
            BasicOp::Update(Safety::Unsafe, _, idx, x) if idx == ds && scalar => BasicOp::SubExp(x),
            BasicOp::Concat {
                axis, first, rest, ..
            } if scalar => {
                let mut idx = fixed(ds)?;
                let MemInfo::MemPrim(ty) = p.dec else { return None };
                let args: Vec<_> = std::iter::once(first).chain(rest).collect();
                let lengths: Vec<_> =
                    args.iter().map(|&x| self.shape_of(x)?.get(axis).copied()).collect::<Option<_>>()?;
                if eval::integer(*idx.get(axis)?).is_none()
                    || lengths.iter().any(|n| eval::integer(*n).is_none())
                {
                    let value = self.concat_element(out, &a, ty, axis, ds, &args, &lengths);
                    *aux = a;
                    return Some(BasicOp::SubExp(value));
                }
                let mut i = eval::integer(idx[axis])?;
                let mut selected = None;
                for arg in args {
                    let n = eval::integer(*self.shape_of(arg)?.get(axis)?)?;
                    if i < n {
                        selected = Some(arg);
                        break;
                    }
                    i -= n;
                }
                idx[axis] = eval::i64_lit(i.try_into().ok()?);
                BasicOp::Index(selected?, idx.into_iter().map(Fix).collect())
            }
            _ => return None,
        };
        *aux = a;
        Some(new)
    }

    /// Only index the selected operand. Reading both would cross the end
    /// of at least one of the source arrays.
    fn concat_element(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &StmAux<()>,
        ty: PrimType,
        axis: usize,
        ds: &[DimIndex<SubExp>],
        args: &[VName],
        lengths: &[SubExp],
    ) -> SubExp {
        let Fix(i) = ds[axis] else { unreachable!() };
        let body = |stms, value| Body::<GpuMem> {
            stms,
            dec: (),
            results: vec![SubExpRes { certs: vec![], value }],
        };
        let mut stms = vec![];
        let mut value = self.scalar(&mut stms, aux, ty, BasicOp::Index(args[0], ds.to_vec()));
        let mut start = lengths[0];
        for (j, &arg) in args.iter().enumerate().skip(1) {
            let cmp = self.scalar(
                out,
                aux,
                PrimType::Bool,
                BasicOp::CmpOp(CmpOp::Sle(I64), start, i),
            );
            let mut yes = vec![];
            let mut slice = ds.to_vec();
            slice[axis] = Fix(self.scalar(
                &mut yes,
                aux,
                PrimType::Int(I64),
                BasicOp::BinOp(BinOp::Sub(I64, Overflow::Wrap), i, start),
            ));
            let x = self.scalar(&mut yes, aux, ty, BasicOp::Index(arg, slice));
            let name = self.fresh.name();
            let op = Exp::Match {
                scrutinees: vec![cmp],
                cases: vec![Case {
                    pattern: vec![Some(PrimValue::Bool(true))],
                    body: body(yes, x),
                }],
                default: body(stms, value),
                dec: MatchDec {
                    returns: vec![MemInfo::MemPrim(ty)],
                    sort: MatchSort::Normal,
                },
            };
            stms = vec![Statement {
                pattern: vec![PatElem {
                    name,
                    dec: MemInfo::MemPrim(ty),
                }],
                aux: aux.clone(),
                exp: op,
            }];
            value = Var(name);
            if j + 1 < args.len() {
                start = self.scalar(
                    out,
                    aux,
                    PrimType::Int(I64),
                    BasicOp::BinOp(BinOp::Add(I64, Overflow::Wrap), start, lengths[j]),
                );
            }
        }
        out.extend(stms);
        value
    }
}

#[cfg(test)]
#[path = "index_tests.rs"]
mod index_tests;
