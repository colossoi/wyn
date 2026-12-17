//! Compose array layouts with aliasing operations. Keep scalar
//! layout expressions in the scope of the statement that will bind the array.
use crate::gpumem::{
    BasicOp, DimIndex, Ext, ExtLmad, FlatSlice, IndexExp, Lmad, LmadDim, PrimExp, SubExp, VName,
};
use crate::op::primitive::{BinOp, IntType, IntValue, Overflow, PrimType, PrimValue};

pub(in crate::gpumem) type Size = IndexExp<VName>;
pub(super) const I64: PrimType = PrimType::Int(IntType::I64);

pub(in crate::gpumem) fn index(x: SubExp) -> Size {
    IndexExp(match x {
        SubExp::Var(v) => PrimExp::Leaf(v, I64),
        SubExp::Constant(n) => PrimExp::Value(n),
    })
}

pub(super) fn lit(n: i64) -> Size {
    index(SubExp::Constant(PrimValue::Int(IntValue::I64(n))))
}

pub(super) fn constant(x: &Size) -> Option<i64> {
    if let PrimExp::Value(PrimValue::Int(IntValue::I64(n))) = x.0 {
        Some(n)
    } else {
        None
    }
}

pub(in crate::gpumem) fn add(x: Size, y: Size) -> Size {
    match (constant(&x), constant(&y)) {
        (Some(0), _) => y,
        (_, Some(0)) => x,
        (Some(a), Some(b)) => lit(a.wrapping_add(b)),
        _ => IndexExp(PrimExp::BinOp(
            BinOp::Add(IntType::I64, Overflow::Wrap),
            Box::new(x.0),
            Box::new(y.0),
        )),
    }
}

pub(in crate::gpumem) fn mul(x: &Size, y: Size) -> Size {
    match (constant(x), constant(&y)) {
        (Some(1), _) => y,
        (_, Some(1)) => x.clone(),
        (Some(0), _) | (_, Some(0)) => lit(0),
        (Some(a), Some(b)) => lit(a.wrapping_mul(b)),
        _ => IndexExp(PrimExp::BinOp(
            BinOp::Mul(IntType::I64, Overflow::Wrap),
            Box::new(x.0.clone()),
            Box::new(y.0),
        )),
    }
}

pub(super) fn slice(dst: &Lmad, indices: &[DimIndex<SubExp>]) -> Option<Lmad> {
    let tail = dst.dims.get(indices.len()..)?;
    let mut offset = dst.offset.clone();
    let mut dims = Vec::new();
    for (dim, i) in dst.dims.iter().zip(indices) {
        let start = match i {
            DimIndex::Fix(i) => i,
            DimIndex::Slice {
                start,
                length,
                stride,
            } => {
                dims.push(LmadDim {
                    stride: mul(&dim.stride, index(*stride)),
                    shape: index(*length),
                });
                start
            }
        };
        offset = add(offset, mul(&dim.stride, index(*start)));
    }
    dims.extend_from_slice(tail);
    Some(Lmad { offset, dims })
}

pub(super) fn flat_slice(dst: &Lmad, indices: &FlatSlice<SubExp>) -> Option<Lmad> {
    let (d, tail) = dst.dims.split_first()?;
    let offset = add(dst.offset.clone(), mul(&d.stride, index(indices.offset)));
    let mut dims: Vec<_> = indices
        .dims
        .iter()
        .map(|i| LmadDim {
            stride: mul(&d.stride, index(i.stride)),
            shape: index(i.length),
        })
        .collect();
    dims.extend_from_slice(tail);
    Some(Lmad { offset, dims })
}

fn permute(lmad: &Lmad, order: &[usize]) -> Option<Lmad> {
    if order.len() != lmad.dims.len() {
        return None;
    }
    let dims = order.iter().map(|&i| lmad.dims.get(i).cloned()).collect::<Option<_>>()?;
    Some(Lmad {
        offset: lmad.offset.clone(),
        dims,
    })
}

/// Expansion can associate (workers * stride) * n as workers * (stride * n).
/// Compare products with multiplicity and reject zero strides.
fn same_stride(a: &Size, b: &Size) -> bool {
    fn factors<'a>(x: &'a PrimExp<VName>, vars: &mut Vec<&'a PrimExp<VName>>) -> i64 {
        match x {
            PrimExp::BinOp(BinOp::Mul(IntType::I64, _), a, b) => {
                factors(a, vars).wrapping_mul(factors(b, vars))
            }
            PrimExp::Value(PrimValue::Int(IntValue::I64(n))) => *n,
            _ => {
                vars.push(x);
                1
            }
        }
    }
    let (mut xs, mut ys) = (vec![], vec![]);
    let k = factors(&a.0, &mut xs);
    if k == 0 || k != factors(&b.0, &mut ys) || xs.len() != ys.len() {
        return false;
    }
    for x in xs {
        let Some(i) = ys.iter().position(|&y| x == y) else {
            return false;
        };
        ys.swap_remove(i);
    }
    true
}

pub(super) fn dense(shape: &[SubExp], mut stride: Size) -> Vec<LmadDim<Size>> {
    let mut dims = Vec::with_capacity(shape.len());
    for &n in shape.iter().rev() {
        let shape = index(n);
        let next = mul(&stride, shape.clone());
        dims.push(LmadDim { shape, stride });
        stride = next;
    }
    dims.reverse();
    dims
}

fn coerce(lmad: &Lmad, shape: &[SubExp]) -> Option<Lmad> {
    if shape.len() != lmad.dims.len() {
        return None;
    }
    let mut layout = lmad.clone();
    for (d, &s) in layout.dims.iter_mut().zip(shape) {
        d.shape = index(s);
    }
    Some(layout)
}

pub(super) fn reshape(lmad: &Lmad, shape: &[SubExp]) -> Option<Lmad> {
    // A change to singleton axes never changes the addressed elements.
    let mut old = lmad.dims.iter().filter(|d| constant(&d.shape) != Some(1));
    let mut dims = Vec::new();
    for &extent in shape {
        let size = index(extent);
        if constant(&size) == Some(1) {
            dims.push(LmadDim {
                stride: lit(0),
                shape: size,
            });
        } else if let Some(d) = old.next().filter(|d| d.shape == size) {
            dims.push(d.clone());
        } else {
            break;
        }
    }
    if dims.len() == shape.len() && old.next().is_none() {
        return Some(Lmad {
            offset: lmad.offset.clone(),
            dims,
        });
    }
    // A general reshape needs a contiguous sequence with one base stride.
    let base = lmad.dims.last()?.stride.clone();
    let mut stride = base.clone();
    for d in lmad.dims.iter().rev() {
        if !same_stride(&d.stride, &stride) {
            return None;
        }
        stride = mul(&stride, d.shape.clone());
    }
    Some(Lmad {
        offset: lmad.offset.clone(),
        dims: dense(shape, base),
    })
}

pub(crate) fn alias(op: &BasicOp) -> Option<VName> {
    match op {
        BasicOp::SubExp(SubExp::Var(x))
        | BasicOp::Opaque(_, SubExp::Var(x))
        | BasicOp::Update(_, x, ..)
        | BasicOp::FlatUpdate(x, ..)
        | BasicOp::Index(x, _)
        | BasicOp::FlatIndex(x, _)
        | BasicOp::Reshape(x, _)
        | BasicOp::Rearrange(x, _) => Some(*x),
        _ => None,
    }
}

pub(super) fn forward(op: &BasicOp, src: &Lmad) -> Option<Lmad> {
    match op {
        BasicOp::Index(_, dims) => slice(src, dims),
        BasicOp::FlatIndex(_, dims) => flat_slice(src, dims),
        BasicOp::Rearrange(_, order) => permute(src, order),
        BasicOp::Reshape(_, shape) if shape.is_coercion() => coerce(src, &shape.shape),
        BasicOp::Reshape(_, shape) => reshape(src, &shape.shape),
        _ => alias(op).map(|_| src.clone()),
    }
}

pub(super) fn inverse(op: &BasicOp, dst: &Lmad, original: &[SubExp]) -> Option<Lmad> {
    match op {
        BasicOp::Rearrange(_, order) => {
            let mut inverse = vec![0; order.len()];
            for (i, &j) in order.iter().enumerate() {
                *inverse.get_mut(j)? = i;
            }
            permute(dst, &inverse)
        }
        BasicOp::Reshape(_, shape) if shape.is_coercion() => coerce(dst, original),
        BasicOp::Reshape(_, _) => reshape(dst, original),
        BasicOp::Index(_, _) | BasicOp::FlatIndex(_, _) => None,
        _ => alias(op).map(|_| dst.clone()),
    }
}

fn map_exp<S: Copy, T, E>(
    exp: &PrimExp<S>,
    f: &impl Fn(S, PrimType) -> Result<PrimExp<T>, E>,
) -> Result<PrimExp<T>, E> {
    let child = |e| map_exp(e, f).map(Box::new);
    Ok(match exp {
        PrimExp::Leaf(v, t) => return f(*v, *t),
        PrimExp::Value(x) => PrimExp::Value(*x),
        PrimExp::UnOp(op, x) => PrimExp::UnOp(*op, child(x)?),
        PrimExp::ConvOp(op, x) => PrimExp::ConvOp(*op, child(x)?),
        PrimExp::CmpOp(op, x, y) => PrimExp::CmpOp(*op, child(x)?, child(y)?),
        PrimExp::BinOp(op, x, y) => PrimExp::BinOp(*op, child(x)?, child(y)?),
        PrimExp::Fun(name, args, t) => PrimExp::Fun(
            name.clone(),
            args.iter().map(|x| map_exp(x, f)).collect::<Result<_, E>>()?,
            *t,
        ),
    })
}

pub(super) fn try_translate<S: Copy, T, E>(
    lmad: &Lmad<IndexExp<S>>,
    f: impl Fn(S, PrimType) -> Result<PrimExp<T>, E>,
) -> Result<Lmad<IndexExp<T>>, E> {
    let term = |x: &IndexExp<S>| map_exp(&x.0, &f).map(IndexExp);
    Ok(Lmad {
        offset: term(&lmad.offset)?,
        dims: lmad
            .dims
            .iter()
            .map(|d| {
                Ok(LmadDim {
                    stride: term(&d.stride)?,
                    shape: term(&d.shape)?,
                })
            })
            .collect::<Result<_, E>>()?,
    })
}

pub(super) fn translate<T>(
    lmad: &Lmad,
    f: impl Fn(VName, PrimType) -> Option<PrimExp<T>>,
) -> Option<Lmad<IndexExp<T>>> {
    try_translate(lmad, |n, t| f(n, t).ok_or(())).ok()
}

impl Lmad {
    /// Transform the index function of a view without changing its block.
    pub fn view(&self, op: &BasicOp) -> Option<Self> {
        forward(op, self)
    }

    /// Apply a prefix of fixed and ranged indices, preserving trailing dimensions.
    pub fn slice(&self, indices: &[DimIndex<SubExp>]) -> Option<Self> {
        slice(self, indices)
    }

    /// The offset and one stride per dimension form the layout context.
    /// The logical shape travels with the array type.
    pub(in crate::gpumem) fn context(&self) -> impl Iterator<Item = &IndexExp<VName>> {
        std::iter::once(&self.offset).chain(self.dims.iter().map(|d| &d.stride))
    }
    pub(in crate::gpumem) fn context_mut(&mut self) -> impl Iterator<Item = &mut IndexExp<VName>> {
        std::iter::once(&mut self.offset).chain(self.dims.iter_mut().map(|d| &mut d.stride))
    }

    /// Row-major layout in elements, starting at the beginning of a block.
    pub fn dense(shape: &[SubExp]) -> Self {
        Self {
            offset: lit(0),
            dims: dense(shape, lit(1)),
        }
    }
    /// The returned layout refers only to names visible in the calling scope.
    pub fn as_free(&self) -> ExtLmad {
        self.existential(&[])
    }
    /// Replace local names with their positions in the enclosing result list.
    pub fn existential(&self, pattern: &[VName]) -> ExtLmad {
        let Ok(layout) = try_translate(self, |v, ty| {
            let var = pattern.iter().position(|&p| p == v).map_or(Ext::Free(v), Ext::Ext);
            Ok::<_, std::convert::Infallible>(PrimExp::Leaf(var, ty))
        });
        layout
    }
}

#[cfg(test)]
#[path = "layout_tests.rs"]
mod layout_tests;
