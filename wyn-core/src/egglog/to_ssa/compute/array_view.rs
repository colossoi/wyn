//! Logical arrays over SSA storage views, which already carry the base offset.
//! Dimensions are in elements; the storage ABI alone determines the leaf byte stride.
use super::super::values::ScalarScope;
use super::{invalid, BindingAllocator, Destination, FuncBuilder, OptimizeError, Target};
use crate::egglog::extract::{ArrayBinding, ArrayJoin, Decode, HandleMode, Lmad};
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
        if let (ScalarExpr::U32(a), ScalarExpr::U32(b)) = (&cells, &n) {
            if let Some(size) = a.checked_mul(*b) {
                cells = ScalarExpr::U32(size);
                continue;
            }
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
    pub(in crate::egglog::to_ssa) axes: Vec<Dimension>,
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

    pub(super) fn bind(self, data: ValueRef, strides: Vec<ValueRef>, contiguous: bool) -> ArrayView {
        ArrayView {
            data,
            shape: self,
            strides,
            contiguous,
            composite: false,
            initial_contents: Default::default(),
        }
    }
}

#[derive(Clone)]
pub(in crate::egglog::to_ssa) struct ArrayView {
    pub(super) initial_contents: crate::host::InitialContents,
    pub(in crate::egglog::to_ssa) data: ValueRef,
    pub(in crate::egglog::to_ssa) shape: Shape,
    pub(in crate::egglog::to_ssa) strides: Vec<ValueRef>,
    contiguous: bool,
    composite: bool,
}

impl ArrayView {
    pub(in crate::egglog::to_ssa) fn width(&self) -> ValueRef {
        self.shape.outer().device
    }

    pub(in crate::egglog::to_ssa) fn merge(
        &mut self,
        src: &Decode,
        b: &mut FuncBuilder,
        plan: &ArrayJoin,
        data: ValueRef,
    ) -> Result<(), OptimizeError> {
        self.data = data;
        self.shape.cell_bound = None;
        self.contiguous = plan.dense.is_some();
        if let Some(layout) = plan.dense {
            self.strides = src.layout(layout)?.allocate(src, b, data, self.shape.clone())?.strides;
        }
        Ok(())
    }

    // Device views already include an offset. A private composite needs
    // a pair when the plan says an offset can cross this boundary.
    pub(in crate::egglog::to_ssa) fn edge_handle(
        &mut self,
        mode: HandleMode,
        b: &mut FuncBuilder,
    ) -> Result<ValueRef, OptimizeError> {
        if mode == HandleMode::Offset
            && !self.composite
            && b.func()
                .value_ref_type(self.data)
                .array_variant()
                .is_some_and(types::is_array_variant_composite)
        {
            self.data = b.pack(vec![self.data, ValueRef::u32(0)])?;
            self.composite = true;
        }
        Ok(self.data)
    }

    fn private_parts(&self, b: &mut FuncBuilder) -> Result<(ValueRef, ValueRef), OptimizeError> {
        if self.composite {
            Ok((b.field(self.data, 0)?, b.field(self.data, 1)?))
        } else {
            Ok((self.data, ValueRef::u32(0)))
        }
    }

    pub(in crate::egglog::to_ssa) fn direct_value(&self) -> bool {
        self.contiguous && !self.composite
    }

    pub(in crate::egglog::to_ssa) fn stride(&self, d: usize) -> Result<ValueRef, OptimizeError> {
        self.strides.get(d).copied().ok_or_else(|| invalid("array stride"))
    }

    pub(super) fn offset(&self, b: &mut FuncBuilder, i: ValueRef) -> Result<ValueRef, OptimizeError> {
        let stride = self.stride(0)?;
        if stride == ValueRef::u32(1) {
            return Ok(i);
        }
        let i = b.integer_cast(i, &types::u32())?;
        Ok(b.binary(BinaryOperator::Multiply, i, stride, &types::u32())?)
    }

    fn at(
        &self,
        b: &mut FuncBuilder,
        offset: ValueRef,
        shape: Shape,
        strides: Vec<ValueRef>,
        contiguous: bool,
    ) -> Result<Self, OptimizeError> {
        let (data, composite) =
            if b.func().value_ref_type(self.data).array_variant().is_some_and(types::is_array_variant_view)
            {
                let n = shape.cells(b)?;
                (b.subview(self.data, offset, n)?, false)
            } else {
                let (base, start) = self.private_parts(b)?;
                let at = if start == ValueRef::u32(0) {
                    offset
                } else {
                    b.binary(BinaryOperator::Add, start, offset, &types::u32())?
                };
                (b.pack(vec![base, at])?, true)
            };
        Ok(Self {
            data,
            shape,
            strides,
            contiguous,
            composite,
            initial_contents: self.initial_contents,
        })
    }

    pub(in crate::egglog::to_ssa) fn read(
        &self,
        b: &mut FuncBuilder,
        i: ValueRef,
        ty: &types::Type,
    ) -> Result<ValueRef, OptimizeError> {
        let index = self.offset(b, i)?;
        if !self.composite {
            return Ok(b.read_item(self.data, index, ty)?);
        }
        let (base, offset) = self.private_parts(b)?;
        // Composite indexing takes one coordinate per physical axis.
        let index = b.integer_cast(index, &types::u32())?;
        let mut at = b.binary(BinaryOperator::Add, offset, index, &types::u32())?;
        let source = b.func().value_ref_type(base);
        let (axes, _) = types::rectangular_axes(&source);
        let mut coords = Vec::with_capacity(axes.len());
        for axis in axes.iter().skip(1).rev() {
            let types::Type::Constructed(types::TypeName::Size(n), _) = axis else {
                return Err(invalid("composite array extent"));
            };
            let width = ValueRef::u32((*n as u32).max(1));
            coords.push(b.binary(BinaryOperator::Remainder, at, width, &types::u32())?);
            at = b.binary(BinaryOperator::Divide, at, width, &types::u32())?;
        }

        let mut value = base;
        for coord in std::iter::once(at).chain(coords.into_iter().rev()) {
            let Some(elem) = collection_element(&b.func().value_ref_type(value)) else {
                return Err(invalid("composite array element"));
            };
            value = b.read_item(value, coord, &elem)?;
        }
        Ok(value)
    }

    fn subview(&self, b: &mut FuncBuilder, start: ValueRef, shape: Shape) -> Result<Self, OptimizeError> {
        let offset = self.offset(b, start)?;
        let strides = self.strides[self.shape.rank() - shape.rank()..].to_vec();
        self.at(b, offset, shape, strides, self.contiguous)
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
        if self.direct_value() && !ty.array_variant().is_some_and(types::is_array_variant_view) {
            let elem = collection_element(&ty).ok_or_else(|| invalid("private array element"))?;
            return Ok(Some(shape.bind(
                b.read_item(self.data, i, &elem)?,
                self.strides[1..].to_vec(),
                true,
            )));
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

            return Ok(shape.bind(value.into(), self.strides.clone(), self.contiguous));
        }
        self.subview(b, start, shape)
    }

    pub(super) fn store<'a>(
        &self,
        b: &mut FuncBuilder,
        i: ValueRef,
        value: ValueRef,
        view: impl Fn(ValueRef) -> Option<&'a ArrayView>,
    ) -> Result<(), OptimizeError> {
        let i = self.offset(b, i)?;
        let p = b.element_place(self.data, i)?;
        super::iteration::store_value(b, p, value, view)
    }
    pub(super) fn is_known_empty(&self) -> bool {
        self.shape.axes().iter().any(|axis| axis.device == ValueRef::u32(0))
    }

    pub(super) fn element_type(
        b: &FuncBuilder,
        value: ValueRef,
        view: Option<&Self>,
    ) -> Result<types::Type, OptimizeError> {
        let ty = b.func().value_ref_type(value);
        if view.is_some_and(|v| v.composite) {
            let types::Type::Constructed(types::TypeName::Tuple(_), fields) = &ty else {
                return Err(invalid("private view handle"));
            };
            return Ok(types::rectangular_axes(&fields[0]).1.clone());
        }
        collection_element(&ty).ok_or_else(|| invalid("indexed element type"))
    }

    pub(super) fn copy_from(&self, b: &mut FuncBuilder, source: &Self) -> Result<(), OptimizeError> {
        if self.data == source.data || self.is_known_empty() {
            return Ok(());
        }
        // A plain copy projects the whole element into a single destination.
        source.split_rows(b, std::slice::from_ref(self), &[vec![]])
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
        if self.direct_value()
            && columns.iter().all(Self::direct_value)
            && b.func().value_ref_type(self.data).array_variant().is_some_and(types::is_array_variant_view)
        {
            let width = self.shape.cells(b)?;
            return Ok(b.copy_product_rows(self.data, width, paths, |b, j, i| {
                b.element_place(columns[i].data, j)
            })?);
        }
        if self.shape.rank() == 1 {
            let elem = Self::element_type(b, self.data, Some(self))?;
            return b.serial_range(self.width(), |b, i| {
                let item = self.read(b, i, &elem)?;
                for (column, path) in columns.iter().zip(paths) {
                    let value = b.field_path(item, path)?;
                    column.store(b, i, value, |_| None)?;
                }
                Ok(())
            });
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

impl ArrayView {
    pub(in crate::egglog::to_ssa) fn operand(
        src: &Decode,
        scope: &ScalarScope,
        b: &mut FuncBuilder,
        term: TermId,
        value: ValueRef,
    ) -> Result<Option<Self>, OptimizeError> {
        if let Some(view) = scope.arrays.get(&value) {
            return Ok(Some(view.clone()));
        }
        let Some(shape) = Shape::operand(src, scope, b, term, value)? else {
            return Ok(None);
        };
        Self::from_value(src, b, term, value, shape).map(Some)
    }

    pub(super) fn from_value(
        src: &Decode,
        b: &mut FuncBuilder,
        term: TermId,
        value: ValueRef,
        shape: Shape,
    ) -> Result<Self, OptimizeError> {
        let binding = src.value_binding(term)?;
        binding.layout.allocate(src, b, value, shape)
    }

    pub(in crate::egglog::to_ssa) fn dimension(&self, d: usize) -> Result<Dimension, OptimizeError> {
        self.shape.axes().get(d).cloned().ok_or_else(|| invalid("array axis"))
    }

    pub(in crate::egglog::to_ssa) fn apply_binding(
        &self,
        src: &Decode,
        scope: &ScalarScope,
        b: &mut FuncBuilder,
        binding: ArrayBinding<'_>,
    ) -> Result<Self, OptimizeError> {
        let layout = binding.layout;
        let (shape, offset, strides) = layout.view(src, scope, b, None)?;
        if b.func().value_ref_type(self.data).array_variant().is_some_and(types::is_array_variant_virtual) {
            return self.slice(b, offset, shape.outer().clone());
        }
        self.at(b, offset, shape, strides, layout.contiguous)
    }
}

impl Lmad<'_> {
    pub(super) fn allocate(
        &self,
        src: &Decode,
        b: &mut FuncBuilder,
        data: ValueRef,
        shape: Shape,
    ) -> Result<ArrayView, OptimizeError> {
        if !self.contiguous || shape.rank() != self.extents.len() {
            return Err(invalid("fresh block layout"));
        }
        let scope = ScalarScope::default();
        for (&param, axis) in self.extents.iter().zip(shape.axes()) {
            scope.bind(param, axis.device);
        }
        let (_, strides) = self.instantiate(src, &scope, b)?;
        Ok(shape.bind(data, strides, self.contiguous))
    }

    fn instantiate(
        &self,
        src: &Decode,
        scope: &ScalarScope,
        b: &mut FuncBuilder,
    ) -> Result<(ValueRef, Vec<ValueRef>), OptimizeError> {
        let offset = scope.value(src, self.offset, b)?;
        let offset = b.integer_cast(offset, &types::u32())?;
        let strides = self.strides.iter().map(|&s| scope.value(src, s, b)).collect::<Result<_, _>>()?;
        Ok((offset, strides))
    }

    pub(super) fn view(
        &self,
        src: &Decode,
        scope: &ScalarScope,
        b: &mut FuncBuilder,
        bounds: Option<&[ScalarExpr]>,
    ) -> Result<(Shape, ValueRef, Vec<ValueRef>), OptimizeError> {
        if bounds.is_some_and(|xs| xs.len() != self.extents.len()) {
            return Err(invalid("planned view rank"));
        }
        let mut axes = Vec::with_capacity(self.extents.len());
        for (i, &axis) in self.extents.iter().enumerate() {
            let capacity = match bounds {
                Some(xs) => Some(xs[i].clone()),
                None => scope.capacity(src, b, None, axis)?,
            };
            axes.push(Dimension {
                device: scope.value(src, axis, b)?,
                capacity,
            });
        }
        let (offset, strides) = self.instantiate(src, scope, b)?;
        Ok((Shape::from_axes(axes)?, offset, strides))
    }
}

impl Target<'_> {
    pub(super) fn bind_array(
        &self,
        src: &Decode,
        scope: &ScalarScope,
        b: &mut FuncBuilder,
        site: i64,
        binding: ArrayBinding<'_>,
        bindings: &BindingAllocator,
    ) -> Result<ArrayView, OptimizeError> {
        let ("BlockOf", [base]) = src.app(binding.block)? else {
            return Err(invalid("array block operand"));
        };
        let contents = crate::host::InitialContents::Uninitialized;
        if let Some(&copy) = src.physical.block_copies.get(&(site, binding.block)) {
            let ("CopyInto", [a, target]) = src.app(copy)? else {
                return Err(invalid("array copy"));
            };
            let target = src.array_binding(*target)?;
            let source = scope.array(src, *a, b)?;
            let shape = source.shape.clone();
            let dest = match self.destination {
                Destination::Row(row) if row.direct_value() => {
                    target.layout.allocate(src, b, row.data, shape)?
                }
                Destination::Row(_) => return Err(invalid("noncontiguous copy block")),
                _ => self.resolve(src, target, b, shape, bindings, contents)?,
            };
            dest.copy_from(b, &source)?;
            return dest.apply_binding(src, scope, b, binding);
        }
        let view = match src.physical.identity_views.get(&site) {
            Some(&original) => scope.array(src, original, b)?,
            None => scope.array(src, *base, b)?.apply_binding(src, scope, b, binding)?,
        };
        let plan = match self.destination {
            Destination::Borrow | Destination::Input(_) => return Ok(view),
            Destination::Buffer(_) => self.output_binding(src)?,
            // A row or loop block already carries its destination layout.
            Destination::Row(_) | Destination::Block(..) => binding,
            _ => return Err(invalid("view publication destination")),
        };
        let dest = self.resolve(src, plan, b, view.shape.clone(), bindings, contents)?;
        dest.copy_from(b, &view)?;
        Ok(dest)
    }
}
