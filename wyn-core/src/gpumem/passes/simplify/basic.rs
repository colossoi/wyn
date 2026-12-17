use super::{certify, constant, eval, reshape, Binding, Engine};
use crate::gpumem::{BasicOp, DimIndex, GpuMem, MemInfo, StmAux, Stms, SubExp, TypeBase, VName};
use crate::op::primitive::{BinOp, CmpOp, ConvOp, PrimType, PrimValue, Safety, UnOp};
use SubExp::{Constant, Var};

fn ordered(a: SubExp, b: SubExp) -> bool {
    match (a, b) {
        (Constant(_), Var(_)) => false,
        (Var(x), Var(y)) => x.0 <= y.0,
        _ => true,
    }
}

fn boolean(v: bool) -> BasicOp {
    BasicOp::SubExp(Constant(PrimValue::Bool(v)))
}

fn plain(op: &BasicOp) -> Option<BasicOp> {
    let val = match *op {
        BasicOp::Assert(Constant(PrimValue::Bool(true)), _) => PrimValue::Unit,
        BasicOp::BinOp(bin, Constant(x), Constant(y)) => eval::binary(bin, x, y)?,
        BasicOp::CmpOp(cmp, Constant(x), Constant(y)) => eval::compare(cmp, x, y)?,
        BasicOp::UnOp(un, Constant(x)) => eval::unary(un, x)?,
        BasicOp::ConvOp(conv, Constant(x)) => eval::convert(conv, x)?,
        BasicOp::BinOp(bin, x, y) => {
            if let Some(v) = eval::identity(bin, &x, &y, |z| constant(*z)) {
                return Some(BasicOp::SubExp(v));
            }
            if eval::commutative(bin) && !ordered(x, y) {
                return Some(BasicOp::BinOp(bin, y, x));
            }
            match bin {
                BinOp::Sub(t, _) | BinOp::Xor(t) | BinOp::SMod(t, _) | BinOp::SRem(t, _) if x == y => {
                    eval::int(t, 0)
                }
                BinOp::Pow(t) if eval::integer(x) == Some(2) => {
                    return Some(BasicOp::BinOp(BinOp::Shl(t), Constant(eval::int(t, 1)), y))
                }
                BinOp::SMod(t, _) | BinOp::UMod(t, _) | BinOp::SRem(t, _)
                    if eval::integer(y) == Some(1) =>
                {
                    eval::int(t, 0)
                }
                BinOp::Pow(t) if eval::integer(y) == Some(0) || eval::integer(x) == Some(1) => {
                    eval::int(t, 1)
                }
                _ => return None,
            }
        }
        BasicOp::CmpOp(CmpOp::Eq(PrimType::Bool), x, Constant(PrimValue::Bool(b))) => {
            return Some(if b { BasicOp::SubExp(x) } else { BasicOp::UnOp(UnOp::Neg(PrimType::Bool), x) })
        }
        BasicOp::CmpOp(c, x, y) if x == y => match c {
            CmpOp::Eq(PrimType::Float(_)) | CmpOp::FLt(_) | CmpOp::FLe(_) => return None,
            _ => return Some(boolean(!matches!(c, CmpOp::Slt(_) | CmpOp::Ult(_) | CmpOp::LLt))),
        },
        BasicOp::CmpOp(c @ CmpOp::Eq(_), x, y) if !ordered(x, y) => return Some(BasicOp::CmpOp(c, y, x)),
        BasicOp::ConvOp(ConvOp::SExt(a, b) | ConvOp::ZExt(a, b), x) if a == b => {
            return Some(BasicOp::SubExp(x))
        }
        BasicOp::ConvOp(ConvOp::FPConv(a, b), x) if a == b => return Some(BasicOp::SubExp(x)),
        _ => return None,
    };
    Some(BasicOp::SubExp(Constant(val)))
}

fn compose(first: &BasicOp, second: &BasicOp) -> Option<BasicOp> {
    use BasicOp::{BinOp as Bin, ConvOp as Conv, UnOp as Un};
    let se = match (first, second) {
        (Un(a, x), Un(b, _)) if a == b && matches!(a, UnOp::Neg(_) | UnOp::Complement(_)) => *x,
        (Un(a, _), Un(b, _))
            if a == b
                && matches!(
                    a,
                    UnOp::Abs(_) | UnOp::FAbs(_) | UnOp::SSignum(_) | UnOp::USignum(_)
                ) =>
        {
            return Some(first.clone())
        }
        (Bin(a, x, Constant(c)), Bin(b, _, Constant(d))) if a == b && eval::associative(*a) => {
            return Some(Bin(*a, *x, Constant(eval::binary(*a, *c, *d)?)))
        }
        (Bin(BinOp::Add(..), x, y), Bin(BinOp::Sub(..), _, z)) if y == z => *x,
        (Bin(BinOp::Add(..), x, y), Bin(BinOp::Sub(..), _, z)) if x == z => *y,
        (Bin(BinOp::Sub(..), x, y), Bin(BinOp::Add(..), _, z)) if y == z => *x,
        (Bin(BinOp::Mul(..), x, k), Bin(BinOp::Add(t, o), _, z)) if eval::integer(*k) == Some(-1) => {
            return Some(Bin(BinOp::Sub(*t, *o), *z, *x))
        }
        (Bin(BinOp::SMod(..), _, x), Bin(BinOp::SMod(..), y, z)) if x == z => *y,
        (Bin(a, x, y), Bin(b, w, z))
            if a == b
                && matches!(
                    a,
                    BinOp::SMax(_) | BinOp::SMin(_) | BinOp::UMax(_) | BinOp::UMin(_)
                )
                && (x == z || y == z) =>
        {
            *w
        }
        (Un(UnOp::Neg(PrimType::Bool), x), Bin(b, _, z))
            if x == z && matches!(b, BinOp::LogOr | BinOp::LogAnd) =>
        {
            return Some(boolean(*b == BinOp::LogOr))
        }
        (Conv(ConvOp::SExt(a, b), x), Conv(ConvOp::SIToFP(_, t), _))
            if eval::bits(*a) <= eval::bits(*b) =>
        {
            return Some(Conv(ConvOp::SIToFP(*a, *t), *x))
        }
        (Conv(ConvOp::ZExt(a, b), x), Conv(ConvOp::UIToFP(_, t), _))
            if eval::bits(*a) <= eval::bits(*b) =>
        {
            return Some(Conv(ConvOp::UIToFP(*a, *t), *x))
        }
        (Conv(ConvOp::FPConv(a, b), x), Conv(ConvOp::FPConv(_, t), _))
            if PrimType::Float(*a).byte_width() <= PrimType::Float(*b).byte_width() =>
        {
            return Some(Conv(ConvOp::FPConv(*a, *t), *x))
        }
        (Conv(ConvOp::SExt(a, b), x), Conv(ConvOp::SExt(_, c), _))
            if eval::bits(*a) <= eval::bits(*b) || eval::bits(*c) <= eval::bits(*b) =>
        {
            return Some(Conv(ConvOp::SExt(*a, *c), *x))
        }
        (Conv(ConvOp::ZExt(a, b), x), Conv(ConvOp::ZExt(_, c), _))
            if eval::bits(*a) <= eval::bits(*b) || eval::bits(*c) <= eval::bits(*b) =>
        {
            return Some(Conv(ConvOp::ZExt(*a, *c), *x))
        }
        (Conv(ConvOp::BToI(_), x), Conv(ConvOp::IToB(_), _)) => *x,
        (Conv(ConvOp::FPToBits(_), x), Conv(ConvOp::BitsToFP(_), _)) => *x,
        (Conv(ConvOp::BitsToFP(_), x), Conv(ConvOp::FPToBits(_), _)) => *x,
        _ => return None,
    };
    Some(BasicOp::SubExp(se))
}

impl Engine<'_> {
    pub(super) fn shape_of(&self, v: VName) -> Option<&[SubExp]> {
        match self.types.get(&v)? {
            MemInfo::MemArray { shape, .. } => Some(shape),
            _ => None,
        }
    }
    pub(super) fn basic(
        &mut self,
        p: &mut Binding,
        aux: &mut StmAux<()>,
        op: &mut BasicOp,
        out: &mut Stms<GpuMem>,
    ) {
        if let BasicOp::SubExp(Var(v)) = *op {
            if let Some((_, cs)) = self.def(v) {
                let before = aux.certs.len();
                aux.certs.retain(|c| !cs.contains(c));
                self.changed |= before != aux.certs.len();
            }
            return;
        }
        let result = plain(op).or_else(|| self.rewrite(p, aux, op, out));
        if let Some(new) = result {
            if new != *op {
                *op = new;
                self.changed = true;
            }
        }
    }

    fn rewrite(
        &mut self,
        p: &mut Binding,
        aux: &mut StmAux<()>,
        op: &BasicOp,
        out: &mut Stms<GpuMem>,
    ) -> Option<BasicOp> {
        let se = BasicOp::SubExp;
        if let BasicOp::BinOp(bin, x, Var(v)) = *op {
            if let Some((prev, cs)) = self.def(v) {
                if eval::commutative(bin) {
                    if let Some(new) = compose(prev, &BasicOp::BinOp(bin, Var(v), x)) {
                        certify(&mut aux.certs, cs);
                        return Some(new);
                    }
                }
                if let (BinOp::Sub(t, _), BasicOp::BinOp(BinOp::Add(..), a, b)) = (bin, prev) {
                    if x == *a || x == *b {
                        certify(&mut aux.certs, cs);
                        return Some(BasicOp::BinOp(
                            bin,
                            Constant(eval::int(t, 0)),
                            if x == *a { *b } else { *a },
                        ));
                    }
                }
            }
        }
        match op {
            BasicOp::UnOp(_, Var(v)) | BasicOp::ConvOp(_, Var(v)) | BasicOp::BinOp(_, Var(v), _) => {
                let (prev, cs) = self.def(*v)?;
                let new = compose(prev, op)?;
                certify(&mut aux.certs, cs);
                Some(new)
            }
            BasicOp::CmpOp(CmpOp::Slt(_), Var(v), y) if self.bounds.get(v) == Some(y) => {
                Some(boolean(true))
            }
            BasicOp::CmpOp(CmpOp::Slt(_), Var(v), y)
                if eval::integer(*y) == Some(0)
                    && (self.sizes.contains(v) || self.bounds.contains_key(v)) =>
            {
                Some(boolean(false))
            }
            BasicOp::CmpOp(CmpOp::Sle(_), x, Var(v))
                if eval::integer(*x) == Some(0)
                    && (self.sizes.contains(v) || self.bounds.contains_key(v)) =>
            {
                Some(boolean(true))
            }
            BasicOp::CmpOp(c @ CmpOp::Eq(_), x, y) => {
                for (left, right) in [(*x, *y), (*y, *x)] {
                    let Var(v) = left else {
                        continue;
                    };
                    if let Some((BasicOp::ConvOp(ConvOp::BToI(_), b), cs)) = self.def(v) {
                        if let Some(k) = eval::integer(right) {
                            certify(&mut aux.certs, cs);
                            return Some(match k {
                                0 => BasicOp::UnOp(UnOp::Neg(PrimType::Bool), *b),
                                1 => se(*b),
                                _ => boolean(false),
                            });
                        }
                    }
                    let Some(&(cond, t, f)) = self.alternatives.get(&v) else {
                        continue;
                    };
                    let mut emit = |op| self.scalar(out, aux, PrimType::Bool, op);
                    let te = emit(BasicOp::CmpOp(*c, right, t));
                    let fe = emit(BasicOp::CmpOp(*c, right, f));
                    let inv = emit(BasicOp::UnOp(UnOp::Neg(PrimType::Bool), cond));
                    let a = emit(BasicOp::BinOp(BinOp::LogAnd, cond, te));
                    let b = emit(BasicOp::BinOp(BinOp::LogAnd, inv, fe));
                    return Some(BasicOp::BinOp(BinOp::LogOr, a, b));
                }
                None
            }
            BasicOp::ArrayLit(xs, _) if !xs.is_empty() && xs.iter().all(|x| *x == xs[0]) => {
                Some(BasicOp::Replicate(vec![eval::i64_lit(xs.len() as i64)], xs[0]))
            }
            BasicOp::Replicate(shape, x)
                if matches!(p.dec, MemInfo::MemAcc { .. })
                    || shape.is_empty() && matches!(p.dec, MemInfo::MemPrim(_)) =>
            {
                Some(se(*x))
            }
            BasicOp::Replicate(shape, Var(v)) => {
                let (src, cs) = self.def(*v)?;
                let new = match src {
                    BasicOp::Scratch(t, ds) => BasicOp::Scratch(*t, [shape.as_slice(), ds].concat()),
                    BasicOp::Replicate(inner, x) => {
                        BasicOp::Replicate([shape.as_slice(), inner].concat(), *x)
                    }
                    BasicOp::Iota { .. } if shape.is_empty() => src.clone(),
                    BasicOp::Reshape(a, s) if shape.is_empty() => {
                        let (manifest, mcs) = self.def(*a)?;
                        if !matches!(manifest, BasicOp::Manifest(..)) {
                            return None;
                        }
                        let MemInfo::MemArray { memory: target, .. } = &p.dec else {
                            return None;
                        };
                        let mut dec = self.types.get(a)?.clone();
                        let MemInfo::MemArray { memory, .. } = &mut dec else {
                            return None;
                        };
                        memory.block = target.block;
                        let mut a = aux.clone();
                        a.certs = mcs.clone();
                        certify(&mut a.certs, cs);
                        let shape = s.clone();
                        let moved = self.emit(out, &a, dec, manifest.clone());
                        return Some(BasicOp::Reshape(moved, shape));
                    }
                    _ => return None,
                };
                certify(&mut aux.certs, cs);
                Some(new)
            }
            BasicOp::Manifest(v, perm) => {
                let (prev, cs) = self.def(*v)?;
                let src = match prev {
                    BasicOp::Manifest(a, _) => *a,
                    BasicOp::Replicate(d, Var(a)) if d.is_empty() => *a,
                    _ => return None,
                };
                certify(&mut aux.certs, cs);
                Some(BasicOp::Manifest(src, perm.clone()))
            }
            BasicOp::Rearrange(v, perm) => {
                if perm.iter().copied().eq(0..perm.len()) {
                    return Some(se(Var(*v)));
                }
                let (prev, cs) = self.def(*v)?;
                let new = match prev {
                    BasicOp::Rearrange(a, other) => {
                        BasicOp::Rearrange(*a, perm.iter().map(|&i| other[i]).collect())
                    }
                    BasicOp::Replicate(ds, x) if perm.iter().all(|&i| i < ds.len()) => {
                        BasicOp::Replicate(perm.iter().map(|&i| ds[i]).collect(), *x)
                    }
                    BasicOp::Replicate(ds, Var(a))
                        if perm.iter().take(ds.len()).copied().eq(0..ds.len()) =>
                    {
                        let sub: Vec<_> = perm[ds.len()..].iter().map(|i| i - ds.len()).collect();
                        let dec = self.permuted(*a, &sub)?;
                        let op = BasicOp::Rearrange(*a, sub);
                        let shape = ds.clone();
                        certify(&mut aux.certs, cs);
                        let v = self.emit(out, aux, dec, op);
                        return Some(BasicOp::Replicate(shape, Var(v)));
                    }
                    _ => return None,
                };
                certify(&mut aux.certs, cs);
                Some(new)
            }
            BasicOp::Reshape(v, s) => {
                if self.shape_of(*v)? == s.shape {
                    return Some(se(Var(*v)));
                }
                let (prev, cs) = self.def(*v)?;
                let new = match prev {
                    BasicOp::Reshape(a, _) => {
                        BasicOp::Reshape(*a, reshape::all(self.shape_of(*a)?.len(), &s.shape))
                    }
                    BasicOp::Rearrange(..) => return self.interchange(out, aux, p, *v, s),
                    BasicOp::Replicate(d, Var(a)) if d.is_empty() => {
                        let dec = self.reshaped(*a, &s.shape)?;
                        certify(&mut aux.certs, cs);
                        let name = self.emit(out, aux, dec, BasicOp::Reshape(*a, s.clone()));
                        return Some(BasicOp::Replicate(vec![], Var(name)));
                    }
                    BasicOp::Scratch(t, _) => BasicOp::Scratch(*t, s.shape.clone()),
                    BasicOp::Replicate(_, x) => {
                        let dims = match x {
                            Var(a) => self.shape_of(*a).unwrap_or_default(),
                            Constant(_) => &[],
                        };
                        if !s.shape.ends_with(dims) {
                            return None;
                        }
                        BasicOp::Replicate(s.shape[..s.shape.len() - dims.len()].to_vec(), *x)
                    }
                    BasicOp::Iota {
                        start,
                        stride,
                        element,
                        ..
                    } if s.shape.len() == 1 => BasicOp::Iota {
                        length: s.shape[0],
                        start: *start,
                        stride: *stride,
                        element: *element,
                    },
                    BasicOp::Index(a, ds) if s.is_coercion() => {
                        let mut shape = s.shape.iter();
                        let mut slice = ds.clone();
                        for d in &mut slice {
                            if let DimIndex::Slice { length, .. } = d {
                                *length = *shape.next()?;
                            }
                        }
                        BasicOp::Index(*a, slice)
                    }
                    BasicOp::Concat {
                        axis, first, rest, ..
                    } if s.is_coercion() => {
                        let before = self.shape_of(*first)?;
                        if before.len() != s.shape.len()
                            || before
                                .iter()
                                .zip(&s.shape)
                                .enumerate()
                                .any(|(i, (a, b))| i != *axis && a != b)
                        {
                            return None;
                        }
                        BasicOp::Concat {
                            axis: *axis,
                            first: *first,
                            rest: rest.clone(),
                            length: s.shape[*axis],
                        }
                    }
                    _ => return None,
                };
                certify(&mut aux.certs, cs);
                Some(new)
            }
            BasicOp::Update(safety, dest, slice, x) => self.update(out, aux, *safety, *dest, slice, *x),
            BasicOp::UpdateAcc(_, a, _, xs) => {
                let MemInfo::MemAcc { token, .. } = &p.dec else {
                    return None;
                };
                if self.neutral.get(token) == Some(xs) {
                    Some(se(Var(*a)))
                } else {
                    None
                }
            }
            BasicOp::Index(a, slice) => self.index(out, aux, p, *a, slice),
            BasicOp::Concat {
                axis,
                first,
                rest,
                length,
            } => self.concat(out, aux, p, *axis, *first, rest, *length),
            _ => None,
        }
    }

    fn update(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &mut StmAux<()>,
        safety: Safety,
        dest: VName,
        slice: &[DimIndex<SubExp>],
        x: SubExp,
    ) -> Option<BasicOp> {
        let original = BasicOp::SubExp(Var(dest));
        if let Var(v) = x {
            let mut src = v;
            while let Some((prev, cs)) = self.def(src) {
                match prev {
                    BasicOp::Scratch(..) => return Some(original),
                    BasicOp::Replicate(ds, Var(a)) if ds.is_empty() => {
                        src = *a;
                        continue;
                    }
                    BasicOp::Index(a, ds) if *a == dest && ds == slice => return Some(original),
                    BasicOp::Reshape(a, s) if s.is_coercion() => {
                        let mut shape = self.shape_of(*a)?.iter();
                        let mut ds = slice.to_vec();
                        for d in &mut ds {
                            if let DimIndex::Slice { length, .. } = d {
                                *length = *shape.next()?;
                            }
                        }
                        certify(&mut aux.certs, cs);
                        return Some(BasicOp::Update(safety, dest, ds, Var(*a)));
                    }
                    BasicOp::Replicate(ds, x) if matches!(self.def(dest),Some((BasicOp::Replicate(other,y),_)) if other.ends_with(ds)&&x==y) => {
                        return Some(original)
                    }
                    BasicOp::Update(inner, b, is, y) => {
                        let (BasicOp::Replicate(ds, Var(c)), cs1) = self.def(*b)? else {
                            return None;
                        };
                        let (BasicOp::Index(a, js), cs2) = self.def(*c)? else {
                            return None;
                        };
                        if ds.is_empty() && *a == dest && js == slice {
                            for certs in [cs, cs1, cs2] {
                                certify(&mut aux.certs, certs);
                            }
                            let sf = if *inner == Safety::Safe { *inner } else { safety };
                            let y = *y;
                            let ds = self.compose_slice(out, aux, slice, &is.clone())?;
                            return Some(BasicOp::Update(sf, dest, ds, y));
                        }
                    }
                    _ => {}
                }
                break;
            }
        }
        if safety == Safety::Unsafe && self.full(dest, slice) {
            return match x {
                Var(a) if self.shape_of(a).is_some() => Some(BasicOp::Replicate(vec![], x)),
                _ => {
                    if let MemInfo::MemArray { element, .. } = self.types.get(&dest)? {
                        Some(BasicOp::ArrayLit(vec![x], TypeBase::Prim(*element)))
                    } else {
                        None
                    }
                }
            };
        }
        None
    }
}
