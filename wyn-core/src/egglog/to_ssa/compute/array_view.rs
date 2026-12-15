//! A contiguous logical array. SSA storage views already carry the base offset.
//! Dimensions are in elements; the storage ABI alone determines the leaf byte stride.
use super::super::values::ScalarScope;
use super::{invalid, FuncBuilder, OptimizeError};
use crate::egglog::extract::Decode;
use crate::host::{ScalarExpr, ScalarType};
use crate::op::BinaryOperator;
use crate::ssa::types::ValueRef;
use crate::types::collection_element;
use crate::types::{self, TypeExt};
use egglog_engine::TermId;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::egglog::to_ssa) struct Dimension {
    pub(in crate::egglog::to_ssa) capacity: Option<ScalarExpr>,
    pub(in crate::egglog::to_ssa) device: ValueRef,
}
impl Dimension {
    pub(super) fn exact(host: ScalarExpr, device: ValueRef) -> Self {
        Self {
            capacity: Some(host),
            device,
        }
    }

    pub(in crate::egglog::to_ssa) fn fixed(n: u32) -> Self {
        Self::exact(ScalarExpr::U32(n), ValueRef::u32(n))
    }
}

pub(in crate::egglog::to_ssa) fn product(
    outer: ScalarExpr,
    tail: impl Iterator<Item = ScalarExpr>,
) -> ScalarExpr {
    let mut cells = outer;
    let mut late_axes = Vec::new();
    for (i, n) in tail.enumerate() {
        if cells == ScalarExpr::U32(0) || n == ScalarExpr::U32(0) {
            return ScalarExpr::U32(0);
        }
        if i > 0 && !matches!(n, ScalarExpr::U32(_)) {
            late_axes.push(n.clone());
        }
        cells = ScalarExpr::Apply {
            op: "checked-mul".into(),
            ty: ScalarType::U32,
            args: vec![cells, n],
        };
    }
    // A later empty axis makes the entire allocation empty, even if a prefix overflows.
    for axis in late_axes {
        cells = ScalarExpr::If {
            condition: Box::new(ScalarExpr::Apply {
                op: "eq".into(),
                ty: ScalarType::U32,
                args: vec![axis, ScalarExpr::U32(0)],
            }),
            yes: Box::new(ScalarExpr::U32(0)),
            no: Box::new(cells),
        };
    }
    cells
}
fn cells(b: &mut FuncBuilder, mut n: ValueRef, tail: &[Dimension]) -> Result<ValueRef, OptimizeError> {
    for axis in tail {
        if n == ValueRef::u32(0) || axis.device == ValueRef::u32(0) {
            return Ok(ValueRef::u32(0));
        }
        if n == ValueRef::u32(1) {
            n = axis.device;
        } else if axis.device != ValueRef::u32(1) {
            n = b.binary(BinaryOperator::Multiply, n, axis.device, &types::u32())?;
        }
    }
    Ok(n)
}

/// Nonempty dimensions in outermost-first order.
#[derive(Clone)]
pub(in crate::egglog::to_ssa) struct Shape {
    axes: Vec<Dimension>,
    cell_bound: Option<ScalarExpr>,
}
impl Shape {
    pub(super) fn new(outer: Dimension, inner: Vec<Dimension>) -> Self {
        Self {
            axes: std::iter::once(outer).chain(inner).collect(),
            cell_bound: None,
        }
    }
    pub(in crate::egglog::to_ssa) fn from_axes(axes: Vec<Dimension>) -> Result<Self, OptimizeError> {
        if axes.is_empty() {
            return Err(invalid("array axis"));
        }
        Ok(Self {
            axes,
            cell_bound: None,
        })
    }
    pub(in crate::egglog::to_ssa) fn operand(
        src: &Decode<'_>,
        scope: &ScalarScope,
        b: &mut FuncBuilder,
        term: TermId,
        value: ValueRef,
    ) -> Result<Option<Self>, OptimizeError> {
        if scope.lookup(term) == Some(value) {
            if let Some(view) = scope.arrays.get(&value) {
                return Ok(Some(view.shape.clone()));
            }
        }
        let Some(&sources) = src.physical.live_shapes.get(&term) else {
            return Ok(None);
        };
        Self::bind_axes(src, scope, b, (term, sources), Some(value), |b, source, _| {
            let n = scope.value(src, source, b)?;
            let device = b.extent_u32(n)?;
            Ok(Dimension {
                device,
                capacity: None,
            })
        })
        .map(Some)
    }
    pub(super) fn bind_axes(
        src: &Decode<'_>,
        scope: &ScalarScope,
        b: &mut FuncBuilder,
        (term, sources): (TermId, TermId),
        value: Option<ValueRef>,
        mut scalar: impl FnMut(&mut FuncBuilder, TermId, Option<TermId>) -> Result<Dimension, OptimizeError>,
    ) -> Result<Self, OptimizeError> {
        let bound = |b: &mut FuncBuilder| match value {
            Some(v) => Ok(v),
            None => scope.value(src, term, b),
        };
        let sources = match src.app(sources)? {
            ("RangeLength", []) => {
                return Self::from_axes(vec![Dimension {
                    device: {
                        let value = bound(b)?;
                        b.array_length(value)?
                    },
                    capacity: None,
                }])
            }
            ("BoundView", []) => {
                return scope
                    .arrays
                    .get(&bound(b)?)
                    .map(|v| v.shape.clone())
                    .ok_or_else(|| invalid("planned array view"))
            }
            ("EvaluateAxes", [axes]) => *axes,
            _ => return Err(invalid("array shape source")),
        };
        let axes = src
            .vector(sources)?
            .iter()
            .map(|&n| match src.app(n)? {
                ("I32", [size]) => Ok(Dimension::fixed(src.number(*size)?.max(0) as u32)),
                ("AxisLength", [a, d]) => {
                    let v = match value {
                        Some(value) if *a == term => value,
                        _ => scope.value(src, *a, b)?,
                    };
                    let axis = src.usize(*d)?;
                    scope
                        .arrays
                        .get(&v)
                        .and_then(|v| v.shape.axes().get(axis))
                        .cloned()
                        .ok_or_else(|| invalid("bound source axis"))
                }
                _ => scalar(b, n, src.physical.host_counts.get(&n).copied()),
            })
            .collect::<Result<_, _>>()?;
        Self::from_axes(axes)
    }
    pub(super) fn fixed(n: u32) -> Self {
        Self::new(Dimension::fixed(n), vec![])
    }
    pub(in crate::egglog::to_ssa) fn axes(&self) -> &[Dimension] {
        &self.axes
    }
    pub(in crate::egglog::to_ssa) fn outer(&self) -> &Dimension {
        &self.axes[0]
    }
    pub(super) fn inner(&self) -> &[Dimension] {
        &self.axes[1..]
    }
    pub(in crate::egglog::to_ssa) fn rank(&self) -> usize {
        self.axes.len()
    }
    pub(in crate::egglog::to_ssa) fn map_axes(
        self,
        mut f: impl FnMut(usize, Dimension) -> Result<Dimension, OptimizeError>,
    ) -> Result<Self, OptimizeError> {
        Self::from_axes(self.axes.into_iter().enumerate().map(|(i, d)| f(i, d)).collect::<Result<_, _>>()?)
    }
    pub(super) fn set_bounds(
        &mut self,
        bounds: &[TermId],
        count: impl Fn(TermId) -> Result<ScalarExpr, OptimizeError>,
    ) -> Result<(), OptimizeError> {
        if self.rank() != bounds.len() {
            return Err(invalid("allocation bound rank"));
        }
        for (axis, &bound) in self.axes.iter_mut().zip(bounds) {
            axis.capacity = Some(count(bound)?);
        }
        Ok(())
    }

    pub(super) fn with_cell_bound(mut self, bound: ScalarExpr) -> Self {
        self.cell_bound = Some(bound);
        self
    }

    pub(in crate::egglog::to_ssa) fn leaf_capacity(&self) -> Result<ScalarExpr, OptimizeError> {
        if let Some(bound) = &self.cell_bound {
            return Ok(bound.clone());
        }
        let mut axes = self
            .axes()
            .iter()
            .map(|d| d.capacity.clone())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invalid("allocation bound for every axis"))?
            .into_iter();
        Ok(product(
            axes.next().ok_or_else(|| invalid("allocation rank"))?,
            axes,
        ))
    }
    fn row(&self) -> Option<Self> {
        (self.rank() > 1).then(|| Self {
            axes: self.inner().to_vec(),
            cell_bound: None,
        })
    }

    pub(super) fn cells(&self, b: &mut FuncBuilder) -> Result<ValueRef, OptimizeError> {
        cells(b, self.outer().device, self.inner())
    }
    pub(in crate::egglog::to_ssa) fn view(self, data: ValueRef) -> ArrayView {
        ArrayView {
            data,
            shape: self,
            initial_contents: Default::default(),
        }
    }
}

#[derive(Clone)]
pub(in crate::egglog::to_ssa) struct ArrayView {
    pub(super) initial_contents: crate::host::InitialContents,
    pub(in crate::egglog::to_ssa) data: ValueRef,
    pub(in crate::egglog::to_ssa) shape: Shape,
}
impl ArrayView {
    pub(in crate::egglog::to_ssa) fn width(&self) -> ValueRef {
        self.shape.outer().device
    }
    fn subview(&self, b: &mut FuncBuilder, start: ValueRef, shape: Shape) -> Result<Self, OptimizeError> {
        let offset = cells(b, start, self.shape.inner())?;
        let length = shape.cells(b)?;
        let data = b.subview(self.data, offset, length)?;
        Ok(shape.view(data))
    }
    pub(in crate::egglog::to_ssa) fn row(
        &self,
        b: &mut FuncBuilder,
        i: ValueRef,
    ) -> Result<Option<Self>, OptimizeError> {
        let Some(shape) = self.shape.row() else {
            return Ok(None);
        };
        let ty = b.func().value_ref_type(self.data);
        if !ty.array_variant().is_some_and(types::is_array_variant_view) {
            let elem = collection_element(&ty).ok_or_else(|| invalid("private array element"))?;
            return Ok(Some(shape.view(b.read_item(self.data, i, &elem)?)));
        }
        let start = b.integer_cast(i, &types::u32())?;
        self.subview(b, start, shape).map(Some)
    }
    pub(in crate::egglog::to_ssa) fn slice(
        &self,
        b: &mut FuncBuilder,
        start: ValueRef,
        width: Dimension,
    ) -> Result<Self, OptimizeError> {
        let shape = Shape::new(width, self.shape.inner().to_vec());
        let start = b.integer_cast(start, &types::u32())?;
        let ty = b.func().value_ref_type(self.data);
        if ty.array_variant().is_some_and(types::is_array_variant_virtual) {
            let elem = ty.elem_type().ok_or_else(|| invalid("range element"))?;
            let first = b.read_item(self.data, start, elem)?;
            let step = b.project_field(self.data, 1, elem)?;
            let len = b.integer_cast(shape.outer().device, elem)?;
            let value = b.push_inst(
                crate::ssa::types::InstKind::Op {
                    tag: crate::op::OpTag::ArrayRange { has_step: true },
                    operands: vec![first, len, step],
                },
                ty,
            )?;
            return Ok(shape.view(value.into()));
        }
        if !ty.array_variant().is_some_and(types::is_array_variant_view) {
            let elem = collection_element(&ty).ok_or_else(|| invalid("private slice element"))?;
            let Some(ScalarExpr::U32(cap)) = shape.outer().capacity else {
                return Err(invalid("private slice capacity"));
            };
            let value = b.build_private(cap as usize, &elem, shape.outer().device, true, |b, i| {
                let at = b.binary(BinaryOperator::Add, start, i, &b.func().value_ref_type(start))?;
                b.read_item(self.data, at, &elem)
            })?;
            return Ok(shape.view(value));
        }
        self.subview(b, start, shape)
    }
    pub(super) fn write<'a>(
        &self,
        b: &mut FuncBuilder,
        i: ValueRef,
        value: ValueRef,
        view: impl Fn(ValueRef) -> Option<&'a ArrayView>,
    ) -> Result<(), OptimizeError> {
        if let Some(row) = self.row(b, i)? {
            return row.copy_from(b, value, view(value));
        }
        let p = b.element_place(self.data, i)?;
        super::iteration::store_value(b, p, value, view)
    }
    fn is_known_empty(&self) -> bool {
        self.shape.axes().iter().any(|axis| axis.device == ValueRef::u32(0))
    }

    pub(super) fn copy_from(
        &self,
        b: &mut FuncBuilder,
        value: ValueRef,
        source: Option<&ArrayView>,
    ) -> Result<(), OptimizeError> {
        if self.data == value || self.is_known_empty() {
            return Ok(());
        }
        if source.is_some()
            && b.func().value_ref_type(value).array_variant().is_some_and(types::is_array_variant_view)
        {
            let length = self.shape.cells(b)?;
            let Some(leaf) = b.func().value_ref_type(self.data).elem_type().cloned() else {
                return Err(invalid("view leaf"));
            };
            return b.serial_range(length, |b, i| {
                let v = b.read_item(value, i, &leaf)?;
                let p = b.element_place(self.data, i)?;
                Ok(b.store(p, v)?)
            });
        }
        let Some(elem) = collection_element(&b.func().value_ref_type(value)) else {
            return Err(invalid("array row type"));
        };
        b.serial_range(self.width(), |b, i| {
            let sub = match source {
                Some(view) => view.shape.clone().view(value).row(b, i)?,
                None => None,
            };
            let v = match &sub {
                Some(inner) => inner.data,
                None => b.read_item(value, i, &elem)?,
            };
            self.write(b, i, v, |item| sub.as_ref().filter(|row| row.data == item))
        })
    }

    pub(super) fn split_rows(
        &self,
        b: &mut FuncBuilder,
        columns: &[ArrayView],
        paths: &[Vec<usize>],
    ) -> Result<(), OptimizeError> {
        if self.is_known_empty() {
            return Ok(());
        }
        let ty = b.func().value_ref_type(self.data);
        if self.shape.rank() == 1 || ty.array_variant().is_some_and(types::is_array_variant_view) {
            let width = self.shape.cells(b)?;
            return Ok(b.copy_product_rows(self.data, width, paths, |b, j, i| {
                b.element_place(columns[i].data, j)
            })?);
        }
        b.serial_range(self.width(), |b, i| {
            let rows = columns
                .iter()
                .map(|v| v.row(b, i)?.ok_or_else(|| invalid("product destination row")))
                .collect::<Result<Vec<_>, _>>()?;
            self.row(b, i)?.ok_or_else(|| invalid("product source row"))?.split_rows(b, &rows, paths)
        })
    }
}
