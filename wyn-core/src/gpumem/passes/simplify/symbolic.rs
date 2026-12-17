//! Delay indexing until we can prove every surviving slice axis is still
//! present exactly once, and no synthetic coordinate occurs in arithmetic.
use super::super::{certify, Binding, Engine, Mode, Stm};
use crate::gpumem::passes::{
    layout::{self, Size},
    used_names,
    walk::emit_prim,
};
use crate::gpumem::{
    BasicOp, Certs, DimIndex, Exp, GpuMem, HostOp, IndexExp, KernelResult, MemInfo, MemOp, PrimExp,
    ResultManifest, SegOp, StmAux, Stms, SubExp, VName,
};
use crate::op::primitive::{BinOp, IntType, Safety};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use DimIndex::{Fix, Slice};
use SubExp::{Constant, Var};

type Expr = PrimExp<VName>;

struct Scope {
    axes: Vec<VName>,
    locals: HashSet<VName>,
}

pub(in crate::gpumem::passes::simplify) struct MapResult {
    scope: Rc<Scope>,
    value: SubExp,
    certs: Certs,
}

enum Indexed {
    Scalar(Expr),
    Array(VName, Vec<Size>),
}

fn small(expr: &Expr) -> bool {
    fn cost(x: &Expr) -> usize {
        match x {
            Expr::Leaf(..) | Expr::Value(_) => 1,
            Expr::Fun(..) | Expr::BinOp(BinOp::Pow(_) | BinOp::FPow(_), ..) => 20,
            Expr::BinOp(_, x, y) | Expr::CmpOp(_, x, y) => 1 + cost(x) + cost(y),
            Expr::UnOp(_, x) | Expr::ConvOp(_, x) => 1 + cost(x),
        }
    }
    cost(expr) < 20
}

fn fix_slice(
    ds: &[DimIndex<SubExp>],
    indices: &[Size],
    mut resolve: impl FnMut(SubExp) -> Option<Size>,
) -> Option<Vec<Size>> {
    let mut next = indices.iter();
    let mut result = Vec::with_capacity(ds.len());
    for d in ds {
        result.push(match *d {
            Fix(x) => resolve(x)?,
            Slice { start, stride, .. } => {
                layout::add(resolve(start)?, layout::mul(next.next()?, resolve(stride)?))
            }
        });
    }
    next.next().is_none().then_some(result)
}

// Only expand scalar definitions in this particular map. In particular the
// physical thread ID and any nested kernel bindings must not escape.
struct Substitution<'a, 'b> {
    engine: &'a Engine<'b>,
    scope: &'a Scope,
    args: &'a [Size],
    certs: &'a mut Certs,
    budget: usize,
}

impl Substitution<'_, '_> {
    fn expr(&mut self, x: SubExp) -> Option<Expr> {
        self.budget = self.budget.checked_sub(1)?;
        let v = match x {
            Constant(c) => return Some(Expr::Value(c)),
            Var(v) => v,
        };
        if let Some(i) = self.scope.axes.iter().position(|&a| a == v) {
            return Some(self.args.get(i)?.0.clone());
        }
        if !self.scope.locals.contains(&v) {
            let MemInfo::MemPrim(t) = self.engine.types.get(&v)? else {
                return None;
            };
            return Some(Expr::Leaf(v, *t));
        }
        let (op, cs) = self.engine.def(v)?;
        certify(self.certs, cs);
        let mut arg = |x| self.expr(x).map(Box::new);
        Some(match *op {
            BasicOp::SubExp(x) => self.expr(x)?,
            BasicOp::BinOp(op, x, y) => Expr::BinOp(op, arg(x)?, arg(y)?),
            BasicOp::CmpOp(op, x, y) => Expr::CmpOp(op, arg(x)?, arg(y)?),
            BasicOp::ConvOp(op, x) => Expr::ConvOp(op, arg(x)?),
            BasicOp::UnOp(op, x) => Expr::UnOp(op, arg(x)?),
            _ => return None,
        })
    }
}

impl Engine<'_> {
    pub(in crate::gpumem::passes::simplify) fn record_map(&mut self, stm: &Stm) {
        if self.mode != Mode::Simplify || !stm.aux.attrs.is_empty() {
            return;
        }
        let Exp::Op(op) = &stm.exp else { return };
        let MemOp::Inner(HostOp::SegOp(SegOp::SegMap(_, space, _, body))) = &**op else {
            return;
        };
        let scope = Rc::new(Scope {
            axes: space.dimensions.iter().map(|&(v, _)| v).collect(),
            locals: body
                .stms
                .iter()
                .flat_map(|s| s.pattern.iter().map(|p| p.name))
                .chain([space.flat])
                .collect(),
        });
        for (p, r) in stm.pattern.iter().zip(&body.results) {
            if let KernelResult::Returns(ResultManifest::MaySimplify, cs, value) = r {
                let mut certs = stm.aux.certs.clone();
                certify(&mut certs, cs);
                self.maps.insert(
                    p.name,
                    MapResult {
                        scope: Rc::clone(&scope),
                        value: *value,
                        certs,
                    },
                );
            }
        }
    }

    fn map_index(&self, map: &MapResult, args: &[Size], cs: &mut Certs) -> Option<Indexed> {
        let scope = &map.scope;
        let excess = args.get(scope.axes.len()..)?;
        certify(cs, &map.certs);
        let mut subst = Substitution {
            engine: self,
            scope,
            args,
            certs: cs,
            budget: 19,
        };
        let producer = match map.value {
            Var(v) if scope.locals.contains(&v) => self.def(v),
            _ => None,
        };
        let indexed = if let Some((BasicOp::Index(src, ds), certs)) = producer {
            if scope.locals.contains(src) || self.unavailable.contains(src) {
                return None;
            }
            certify(subst.certs, certs);
            let indices = fix_slice(ds, excess, |x| {
                subst.budget = 19;
                subst.expr(x).map(IndexExp)
            })?;
            Indexed::Array(*src, indices)
        } else {
            if !excess.is_empty() {
                return None;
            }
            Indexed::Scalar(subst.expr(map.value)?)
        };
        if cs.iter().any(|c| scope.locals.contains(c) || scope.axes.contains(c)) {
            return None;
        }
        Some(indexed)
    }

    fn pull_index(
        &self,
        mut v: VName,
        mut args: Vec<Size>,
        cs: &mut Certs,
        scalar: bool,
    ) -> Option<Indexed> {
        loop {
            if self.unavailable.contains(&v) || !args.iter().all(|i| small(&i.0)) {
                return None;
            }
            if let Some(map) = self.maps.get(&v) {
                let before = cs.len();
                let Some(indexed) = self.map_index(map, &args, cs) else {
                    cs.truncate(before);
                    break;
                };
                match indexed {
                    Indexed::Scalar(e) => return Some(Indexed::Scalar(e)),
                    Indexed::Array(src, indices) => {
                        v = src;
                        args = indices;
                        continue;
                    }
                }
            }
            let Some((op, certs)) = self.def(v) else { break };
            v = match op {
                BasicOp::Index(src, ds) => {
                    args = fix_slice(ds, &args, |x| Some(layout::index(x)))?;
                    *src
                }
                BasicOp::Rearrange(src, perm) if args.len() == perm.len() => {
                    let mut original = args.clone();
                    for (&i, x) in perm.iter().zip(args) {
                        *original.get_mut(i)? = x;
                    }
                    args = original;
                    *src
                }
                BasicOp::Reshape(src, s) if args.len() == s.shape.len() => {
                    let old = self.shape_of(*src)?;
                    if !s.is_coercion() && old != s.shape {
                        let mut flat = layout::lit(0);
                        for (&n, x) in s.shape.iter().zip(args.drain(..)) {
                            flat = layout::add(layout::mul(&flat, layout::index(n)), x);
                            if !small(&flat.0) {
                                return None;
                            }
                        }
                        for (i, &n) in old.iter().enumerate().rev() {
                            if i == 0 {
                                args.push(flat);
                                break;
                            }
                            let bin = |op| {
                                IndexExp(Expr::BinOp(
                                    op,
                                    Box::new(flat.0.clone()),
                                    Box::new(layout::index(n).0),
                                ))
                            };
                            args.push(bin(BinOp::SMod(IntType::I64, Safety::Safe)));
                            flat = bin(BinOp::SDiv(IntType::I64, Safety::Safe));
                            if !small(&flat.0) {
                                return None;
                            }
                        }
                        args.reverse();
                    }
                    *src
                }
                BasicOp::Replicate(shape, Var(src)) if scalar && shape.len() < args.len() => {
                    args.drain(..shape.len());
                    *src
                }
                BasicOp::SubExp(Var(src)) => *src,
                _ => break,
            };
            certify(cs, certs);
        }
        Some(Indexed::Array(v, args))
    }

    pub(super) fn symbolic_index(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &mut StmAux<()>,
        p: &mut Binding,
        v: VName,
        ds: &[DimIndex<SubExp>],
    ) -> Option<BasicOp> {
        let mut axes = HashMap::new();
        let mut args = vec![];
        for d in ds {
            match *d {
                Fix(x) => args.push(layout::index(x)),
                Slice { .. } => {
                    let id = self.fresh.name();
                    axes.insert(id, (axes.len(), d));
                    args.push(layout::index(Var(id)));
                }
            }
        }
        let mut a = aux.clone();
        let result = self.pull_index(v, args, &mut a.certs, axes.is_empty())?;
        let mut stms = vec![];
        let mut emit = |e: &Expr| emit_prim(e, &mut stms, self.fresh, &a).0;
        let new = match result {
            Indexed::Scalar(e) if axes.is_empty() && small(&e) => BasicOp::SubExp(emit(&e)),
            Indexed::Scalar(_) => return None,
            Indexed::Array(src, indices) => {
                if src == v || (!axes.is_empty() && indices.len() != ds.len()) {
                    return None;
                }
                let mut slice = vec![];
                let mut order = vec![None; axes.len()];
                let mut pos = 0;
                for IndexExp(e) in indices {
                    if let Expr::Leaf(id, _) = e {
                        if let Some(&(j, d)) = axes.get(&id) {
                            order[j] = Some(pos);
                            pos += 1;
                            slice.push(d.clone());
                            continue;
                        }
                    }
                    if !axes.is_empty() && used_names(&e).iter().any(|id| axes.contains_key(id)) {
                        return None;
                    }
                    slice.push(Fix(emit(&e)));
                }
                if pos != axes.len() {
                    return None;
                }
                let order = order.into_iter().collect::<Option<Vec<_>>>()?;
                if order.is_empty() {
                    match self.def(src) {
                        Some((
                            BasicOp::Iota {
                                start,
                                stride,
                                element,
                                ..
                            },
                            cs,
                        )) if slice.len() == 1 => {
                            certify(&mut a.certs, cs);
                            self.iota_index(&mut stms, &a, &slice[0], *start, *stride, *element)
                        }
                        Some((BasicOp::Replicate(shape, x), cs)) if shape.len() == slice.len() => {
                            certify(&mut a.certs, cs);
                            BasicOp::SubExp(*x)
                        }
                        _ => BasicOp::Index(src, slice),
                    }
                } else {
                    let op = self.read_only_slice(p, src, &slice, false, &order)?;
                    if order.iter().copied().eq(0..order.len()) {
                        op
                    } else {
                        let dec = self.undo_permutation(p, &order)?;
                        let inner = self.emit(&mut stms, &a, dec, op);
                        BasicOp::Rearrange(inner, order)
                    }
                }
            }
        };
        out.extend(stms);
        *aux = a;
        Some(new)
    }
}
