//! Emit the flat traversal selected for nested maps with uniform runtime dimensions.
use super::super::compute::{
    emit_extent,
    memory::{ExtentBindings, FlatLayout},
    scalar::planned_extent_value,
};
use super::{
    array_length, callback_body, clamp_range_length, collection_element, grid_stride, index_range,
    integer_cast, invocation_value, lower_pure_value, lower_region, scan_binary, serial_range, store, view,
    workgroup_geometry, ArrayPlace, CollectiveTarget, Destination, Output, Values,
};
use crate::builtins::catalog;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::host::{ResultLayout, ScalarExpr, ScalarType};
use crate::op::{BinaryOperator, OpTag, PureViewSource};
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, LookupMap, SymbolId};
use egglog_engine::TermId;

struct Axis {
    domain: TermId,
    captures: Vec<TermId>,
    params: Vec<(SymbolId, Type)>,
    body: TermId,
    result_type: TermId,
}

fn descriptor_column_rows(src: &Decode<'_>, mut value: TermId) -> Result<usize, OptimizeError> {
    loop {
        match src.app(value)? {
            ("ArrayLit", [_, rows]) => return Ok(src.vector(*rows)?.len()),
            ("Tuple", [_, fields]) => {
                value = *src.vector(*fields)?.first().ok_or_else(|| invalid("descriptor columns"))?;
            }
            _ => return Err(invalid("descriptor column rows")),
        }
    }
}

impl Values<'_, '_> {
    pub(super) fn write_descriptor_rows(
        &mut self,
        output: ValueRef,
        layout: &ResultLayout,
        value: TermId,
    ) -> Result<(), OptimizeError> {
        let rows = match self.src.app(value)? {
            ("ArrayLit", [_, rows]) => Some(self.src.vector(*rows)?),
            ("Tuple", [_, _]) => None,
            _ => return Err(invalid("descriptor array source")),
        };
        let count = match rows {
            Some(rows) => rows.len(),
            None => descriptor_column_rows(self.src, value)?,
        };
        let ResultLayout::Array { element, stride, .. } = layout else {
            return Err(invalid("descriptor array layout"));
        };
        let words = stride / 4;
        let count = u32::try_from(count).map_err(|_| invalid("descriptor array length"))?;
        let mut payload =
            literal(count.checked_mul(words).ok_or_else(|| invalid("descriptor table size"))?);
        for index in 0..count {
            let (row, column_index) = match rows {
                Some(rows) => (rows[index as usize], None),
                None => (value, Some(index as usize)),
            };
            payload =
                self.write_descriptor_field(output, index * words, payload, element, row, column_index)?;
        }
        Ok(())
    }

    fn write_descriptor_field(
        &mut self,
        output: ValueRef,
        header: u32,
        payload: ValueRef,
        layout: &ResultLayout,
        value: TermId,
        column_index: Option<usize>,
    ) -> Result<ValueRef, OptimizeError> {
        match layout {
            ResultLayout::Tuple { fields, .. } | ResultLayout::Record { fields, .. } => {
                let ("Tuple", [_, args]) = self.src.app(value)? else {
                    return Err(invalid("descriptor product"));
                };
                let args = self.src.vector(*args)?;
                if args.len() != fields.len() {
                    return Err(invalid("descriptor product arity"));
                }
                let mut next = payload;
                for (field, &arg) in fields.iter().zip(args) {
                    next = self.write_descriptor_field(
                        output,
                        header + field.offset / 4,
                        next,
                        &field.layout,
                        arg,
                        column_index,
                    )?;
                }
                Ok(next)
            }
            ResultLayout::BufferSlice { .. } => {
                let value = if let Some(index) = column_index {
                    let ("ArrayLit", [_, rows]) = self.src.app(value)? else {
                        return Err(invalid("descriptor column source"));
                    };
                    *self
                        .src
                        .vector(*rows)?
                        .get(index)
                        .ok_or_else(|| invalid("descriptor column length"))?
                } else {
                    value
                };
                let array = self.value(value)?;
                let len = array_length(self.builder, array)?;
                let actual = self.builder.func().value_ref_type(array);
                let elem = collection_element(&actual).ok_or_else(|| invalid("descriptor payload type"))?;
                let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                let bytes =
                    scan_binary(self.builder, BinaryOperator::Multiply, payload, literal(4), &uint)?;
                let dst = ArrayPlace::Value(output);
                for (index, word) in [(header, bytes), (header + 1, len)] {
                    let at = dst.at(self.builder, literal(index), &uint)?;
                    store(self.builder, at, word)?;
                }
                serial_range(self.builder, len, |b, j| {
                    let item = ArrayPlace::Value(array).read(b, j, &elem)?;
                    let word = integer_cast(b, item, &uint)?;
                    let index = scan_binary(b, BinaryOperator::Add, payload, j, &uint)?;
                    let at = dst.at(b, index, &uint)?;
                    store(b, at, word)
                })?;
                scan_binary(self.builder, BinaryOperator::Add, payload, len, &uint)
            }
            _ => Err(invalid("descriptor field layout")),
        }
    }

    pub(super) fn planned_rectangle(
        &mut self,
        shape: TermId,
        ty: &Type,
        binding: BindingRef,
        literal_rows: Option<&[TermId]>,
    ) -> Result<ValueRef, OptimizeError> {
        let arrays = self.arrays.as_deref().ok_or_else(|| invalid("rectangle destination"))?;
        let (output, _, layout, strides) = shaped_view(
            self.src,
            arrays,
            self.builder,
            &self.params,
            &self.extents,
            shape,
            rectangle_element(ty)?,
            binding,
        )?;
        if let Some(rows) = literal_rows {
            self.write_literal_rows(
                rows,
                &layout.logical_element,
                output,
                literal(0),
                &layout.extents,
                &strides,
            )?;
        }
        self.arrays
            .as_deref_mut()
            .ok_or_else(|| invalid("rectangle destination"))?
            .flat_layouts
            .insert(output, layout);
        Ok(output)
    }

    pub(super) fn row_destination(
        &mut self,
        event: TermId,
        ty: &Type,
        to: Destination,
    ) -> Result<Option<(ValueRef, ValueRef, FlatLayout)>, OptimizeError> {
        let Some(arrays) = self.arrays.as_ref() else {
            return Ok(None);
        };
        let output = match (
            to,
            self.src.result_axes(event),
            arrays.outputs.get(&event).copied(),
        ) {
            (Destination::Buffer(output), _, _) => output,
            (Destination::Virtual, Some(axes), Some(binding)) => {
                self.planned_rectangle(axes, ty, binding, None)?
            }
            _ => return Ok(None),
        };
        let Some(layout) = self.arrays.as_ref().and_then(|a| a.flat_layouts.get(&output)).cloned() else {
            return Ok(None);
        };
        if layout.extents.len() < 2 {
            return Ok(None);
        }
        let stride = strides(self.builder, &layout.extents[1..])?.0;
        Ok(Some((output, stride, layout)))
    }

    fn write_literal_rows(
        &mut self,
        rows: &[TermId],
        leaf: &Type,
        output: ValueRef,
        start: ValueRef,
        axes: &[ValueRef],
        strides: &[ValueRef],
    ) -> Result<(), OptimizeError> {
        let ([_, inner @ ..], [stride, rest @ ..]) = (axes, strides) else {
            return Err(invalid("rectangular literal axes"));
        };
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        for (i, &row) in rows.iter().enumerate() {
            let i = literal(u32::try_from(i).map_err(|_| invalid("array literal index"))?);
            let offset = scan_binary(self.builder, BinaryOperator::Multiply, i, *stride, &uint)?;
            let base = scan_binary(self.builder, BinaryOperator::Add, start, offset, &uint)?;
            let source = self.value(row)?;
            if let Some(layout) = self.arrays.as_ref().and_then(|a| a.flat_layouts.get(&source)) {
                copy_axes(
                    self.builder,
                    source,
                    output,
                    base,
                    &[*stride],
                    &[literal(1)],
                    &layout.logical_element,
                )?;
            } else {
                copy_axes(self.builder, source, output, base, inner, rest, leaf)?;
            }
        }
        Ok(())
    }

    pub(super) fn rectangular_map(
        &mut self,
        event: TermId,
        callbacks: &[TermId],
        inputs: &[TermId],
        captures: &[TermId],
        array_type: TermId,
        to: Destination,
        width: Option<u32>,
    ) -> Result<Output, OptimizeError> {
        let ([callback], [input]) = (callbacks, inputs) else {
            return Err(invalid("rectangular map operands"));
        };
        let src = self.src;
        let axes = axes(
            src,
            *input,
            *callback,
            captures,
            array_type,
            src.rectangular_depth(event)?,
        )?;
        let last = axes.last().ok_or_else(|| invalid("rectangular map leaf"))?;
        let result_ty = src.ty(last.result_type)?;
        let element = collection_element(types::strip_existentials(&result_ty))
            .ok_or_else(|| invalid("rectangular element"))?;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let builder = &mut *self.builder;
        let arrays = self.arrays.as_deref_mut().ok_or_else(|| invalid("rectangular destination layout"))?;
        let mut host_scope = ExtentBindings::default();
        let mut dimensions = Vec::with_capacity(axes.len());
        let mut shape_params = self.params.clone();
        let mut lengths = Vec::with_capacity(axes.len());
        for axis in &axes {
            let plan =
                src.planned_length(axis.domain).ok_or_else(|| invalid("rectangular axis extent plan"))?;
            dimensions.push(
                arrays
                    .extent_in_scope(src, plan, &host_scope)?
                    .ok_or_else(|| invalid("host rectangular axis extent"))?,
            );
            let length = match src.app(axis.domain)? {
                ("RangeValue", [_, args]) => {
                    let args = src.vector(*args)?;
                    let len = *args.get(1).ok_or_else(|| invalid("rectangular range length"))?;
                    let len = lower_pure_value(src, builder, shape_params.clone(), len)?;
                    let len = clamp_range_length(builder, len)?;
                    integer_cast(builder, len, &uint)?
                }
                ("Param", _) if shape_capture_available(src, axis.domain, &shape_params)? => {
                    let domain = lower_pure_value(src, builder, shape_params.clone(), axis.domain)?;
                    array_length(builder, domain)?
                }
                _ if lengths.is_empty() => {
                    let domain = lower_pure_value(src, builder, shape_params.clone(), axis.domain)?;
                    array_length(builder, domain)?
                }
                _ => return Err(invalid("rectangular inner domain")),
            };
            lengths.push(length);
            let mut next = LookupMap::default();
            let mut next_host = ExtentBindings::default();
            for ((symbol, ty), &capture) in axis.params.iter().skip(1).zip(&axis.captures) {
                if ty.is_array() {
                    if let Some(plan) = src.planned_length(capture) {
                        if let Some(length) = arrays.extent_in_scope(src, plan, &host_scope)? {
                            next_host.lengths.insert(*symbol, length);
                        }
                    }
                } else if let Some(value) = planned_extent_value(src, arrays, &host_scope, capture)? {
                    next_host.scalar.insert(*symbol, value);
                }
                if shape_capture_available(src, capture, &shape_params)? {
                    next.insert(
                        *symbol,
                        lower_pure_value(src, builder, shape_params.clone(), capture)?,
                    );
                }
            }
            shape_params = next;
            host_scope = next_host;
        }
        let (suffix, strides) = strides(builder, &lengths)?;
        let host_count = extent_product(&dimensions);
        let binding = if let Some(&binding) = arrays.outputs.get(&event) {
            binding
        } else {
            arrays.scratch_binding(&element, host_count.clone())?
        };
        let output = view(builder, binding, &element, suffix)?;
        arrays.flat_layouts.insert(
            output,
            FlatLayout {
                binding,
                logical_element: element.clone(),
                extents: lengths.clone(),
                host_extents: dimensions,
                count: host_count,
            },
        );
        let (start, stride) = if let Some(width) = width {
            let (group, groups) = workgroup_geometry(builder, arrays.grid)?;
            let lane = invocation_value(builder, catalog().known().local_id, &uint)?;
            let base = scan_binary(builder, BinaryOperator::Multiply, group, literal(width), &uint)?;
            let start = scan_binary(builder, BinaryOperator::Add, base, lane, &uint)?;
            let stride = scan_binary(builder, BinaryOperator::Multiply, groups, literal(width), &uint)?;
            (start, stride)
        } else {
            (literal(0), literal(1))
        };
        index_range(builder, suffix, start, stride, |builder, flat| {
            let mut locals = self.params.clone();
            for ((axis, &length), &stride) in axes.iter().zip(&lengths).zip(&strides) {
                let domain = lower_pure_value(src, builder, locals.clone(), axis.domain)?;
                let axis_index = scan_binary(builder, BinaryOperator::Divide, flat, stride, &uint)?;
                let axis_index =
                    scan_binary(builder, BinaryOperator::Remainder, axis_index, length, &uint)?;
                let (symbol, ty) = &axis.params[0];
                let item = ArrayPlace::Value(domain).read(builder, axis_index, ty)?;
                let mut next = LookupMap::default();
                next.insert(*symbol, item);
                for ((symbol, _), &capture) in axis.params.iter().skip(1).zip(&axis.captures) {
                    next.insert(*symbol, lower_pure_value(src, builder, locals.clone(), capture)?);
                }
                locals = next;
            }
            let slot = ArrayPlace::Value(output).at(builder, flat, &element)?;
            lower_region(src, last.body, builder, locals, Destination::Place(slot), None)?;
            Ok(())
        })?;
        Output::Value(output).deliver(to, builder)
    }
    pub(super) fn flat_subview(
        &mut self,
        event: TermId,
        input: ValueRef,
        first: ValueRef,
        end: Option<ValueRef>,
        span: Option<crate::ast::Span>,
    ) -> Result<Option<ValueRef>, OptimizeError> {
        let Some(arrays) = self.arrays.as_deref_mut() else {
            return Ok(None);
        };
        let Some(mut layout) =
            arrays.flat_layouts.get(&input).filter(|layout| layout.extents.len() > 1).cloned()
        else {
            return Ok(None);
        };
        let builder = &mut *self.builder;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let first = integer_cast(builder, first, &uint)?;
        let row_stride = strides(builder, &layout.extents[1..])?.0;
        let offset = scan_binary(builder, BinaryOperator::Multiply, first, row_stride, &uint)?;
        let count = if let Some(end) = end {
            let end = integer_cast(builder, end, &uint)?;
            let rows = scan_binary(builder, BinaryOperator::Subtract, end, first, &uint)?;
            layout.extents[0] = rows;
            layout.host_extents[0] = arrays
                .decode_extent(self.src, self.src.event_length(event))?
                .ok_or_else(|| invalid("planned rectangular slice extent"))?;
            scan_binary(builder, BinaryOperator::Multiply, rows, row_stride, &uint)?
        } else {
            layout.extents.remove(0);
            layout.host_extents.remove(0);
            row_stride
        };
        let binding = layout.binding;
        let element = &layout.logical_element;
        let result = builder
            .push_evaluation(
                InstKind::Op {
                    tag: OpTag::StorageView(PureViewSource::Inherited),
                    operands: vec![offset, count, input],
                },
                types::view_array_with_size(
                    element,
                    Type::Constructed(TypeName::SizePlaceholder, vec![]),
                    types::buffer_tag(binding),
                ),
                span,
            )?
            .into();
        let length = extent_product(&layout.host_extents);
        layout.count = length;
        arrays.flat_layouts.insert(result, layout);
        Ok(Some(result))
    }

    /// Nested consumers index the result as rows. Materialize a fixed tile in
    /// invocation-local storage so each callback produces its own transposed value.
    pub(super) fn transpose_tile(
        &mut self,
        event: TermId,
        operand: TermId,
        input: ValueRef,
        to: Destination,
    ) -> Result<Output, OptimizeError> {
        let axes = self.src.operand_extents(event)?;
        let [Some(height), Some(width), ..] = axes.as_slice() else {
            if self.placement != super::StoragePlacement::Private
                && self.src.event_has_plan(event, "FlatTransposeStorage")?
            {
                return self.transform_layout(event, operand, input, true, to);
            }
            return Err(OptimizeError::Unsupported(
                "nonterminal transpose with dynamic tile dimensions",
            ));
        };
        let b = &mut *self.builder;
        let row_ty =
            collection_element(&b.func().value_ref_type(input)).ok_or_else(|| invalid("tile row"))?;
        let element = collection_element(&row_ty).ok_or_else(|| invalid("tile element"))?;
        let result_row = types::sized_array(*height as usize, element.clone());
        let target = CollectiveTarget::local(b, *width as usize, &result_row)?;
        serial_range(b, literal(*width), |b, column| {
            let row = CollectiveTarget::local(b, *height as usize, &element)?;
            serial_range(b, literal(*height), |b, index| {
                let source = ArrayPlace::Value(input).read(b, index, &row_ty)?;
                let value = ArrayPlace::Value(source).read(b, column, &element)?;
                row.store(b, index, &element, value)
            })?;
            let result = row.finish(b)?.value(b)?;
            target.store(b, column, &result_row, result)
        })?;
        target.finish(b)?.deliver(to, b)
    }

    pub(super) fn transform_layout(
        &mut self,
        event: TermId,
        operand: TermId,
        input: ValueRef,
        transpose: bool,
        to: Destination,
    ) -> Result<Output, OptimizeError> {
        let builder = &mut *self.builder;
        let arrays = self.arrays.as_deref_mut().ok_or_else(|| invalid("array layout storage"))?;
        let input_ty = builder.func().value_ref_type(input);
        let flat = arrays.flat_layouts.get(&input).cloned();
        let mut nested = Vec::new();
        let (source, host_source, element) = if let Some(flat) = &flat {
            (
                flat.extents.clone(),
                flat.host_extents.clone(),
                flat.logical_element.clone(),
            )
        } else {
            let shape = self.src.operand_extents(event)?;
            let [outer, inner @ ..] = shape.as_slice() else {
                return Err(invalid("layout shape plan"));
            };
            let outer = self
                .src
                .planned_length(operand)
                .map(|extent| arrays.extent_in_scope(self.src, extent, &self.extents))
                .transpose()?
                .flatten()
                .or_else(|| outer.map(ScalarExpr::U32))
                .ok_or_else(|| invalid("layout outer extent plan"))?;
            let mut extents = vec![array_length(builder, input)?];
            let mut host = vec![outer];
            for len in inner {
                let len = len.ok_or_else(|| invalid("layout inner extent plan"))?;
                extents.push(literal(len));
                host.push(ScalarExpr::U32(len));
            }
            let mut element = input_ty.clone();
            for _ in &shape {
                let next = collection_element(&element).ok_or_else(|| invalid("layout element"))?;
                nested.push(next.clone());
                element = next;
            }
            (extents, host, element)
        };
        let element = &element;
        if source.len() < 2 {
            return Err(invalid("array layout rank"));
        }
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let mut output_axes = source.clone();
        let mut host_axes = host_source.clone();
        let mut order: Vec<_> = (0..source.len()).collect();
        if transpose {
            output_axes.swap(0, 1);
            host_axes.swap(0, 1);
            order.swap(0, 1);
        }
        let (total, output_strides) = strides(builder, &output_axes)?;
        let host_count = extent_product(&host_source);
        let (dst, binding) = if let (false, Some(flat)) = (transpose, &flat) {
            // Flattening an already packed rectangle only changes its shape.
            (view(builder, flat.binding, element, total)?, flat.binding)
        } else {
            let binding = if let Some(&binding) = arrays.outputs.get(&event) {
                binding
            } else {
                arrays.scratch_binding(element, host_count.clone())?
            };
            let output = view(builder, binding, element, total)?;
            let (_, input_strides) = strides(builder, &source)?;
            serial_range(builder, total, |builder, i| {
                let mut indices = vec![literal(0); source.len()];
                for axis in 0..output_axes.len() {
                    let coordinate =
                        scan_binary(builder, BinaryOperator::Divide, i, output_strides[axis], &uint)?;
                    indices[order[axis]] = scan_binary(
                        builder,
                        BinaryOperator::Remainder,
                        coordinate,
                        output_axes[axis],
                        &uint,
                    )?;
                }
                let item = if flat.is_some() {
                    let mut offset = literal(0);
                    for (index, stride) in indices.into_iter().zip(input_strides.iter().copied()) {
                        let term = scan_binary(builder, BinaryOperator::Multiply, index, stride, &uint)?;
                        offset = scan_binary(builder, BinaryOperator::Add, offset, term, &uint)?;
                    }
                    ArrayPlace::Value(input).read(builder, offset, element)?
                } else {
                    let mut value = input;
                    for (i, ty) in indices.into_iter().zip(nested.iter()) {
                        value = ArrayPlace::Value(value).read(builder, i, ty)?;
                    }
                    value
                };
                let slot = ArrayPlace::Value(output).at(builder, i, element)?;
                store(builder, slot, item)
            })?;
            (output, binding)
        };
        if !transpose {
            output_axes.splice(..2, [strides(builder, &source[..2])?.0]);
            host_axes.splice(..2, [extent_product(&host_source[..2])]);
        }
        arrays.flat_layouts.insert(
            dst,
            FlatLayout {
                binding,
                logical_element: element.clone(),
                extents: output_axes,
                host_extents: host_axes,
                count: host_count,
            },
        );
        Output::Value(dst).deliver(to, builder)
    }
}

fn rectangle_element(ty: &Type) -> Result<&Type, OptimizeError> {
    let mut leaf = types::strip_existentials(ty);
    while leaf.is_array() {
        leaf =
            types::strip_existentials(leaf.as_tensor().ok_or_else(|| invalid("rectangle element"))?.elem);
    }
    Ok(leaf)
}

pub(in crate::egglog) fn shaped_view(
    src: &Decode<'_>,
    arrays: &super::super::compute::memory::Arrays,
    builder: &mut crate::ssa::builder::FuncBuilder,
    params: &LookupMap<SymbolId, ValueRef>,
    scope: &ExtentBindings,
    shape: TermId,
    leaf: &Type,
    binding: BindingRef,
) -> Result<(ValueRef, ValueRef, FlatLayout, Vec<ValueRef>), OptimizeError> {
    let axes = src.vector(shape)?;
    let mut extents = Vec::with_capacity(axes.len());
    let mut host_extents = Vec::with_capacity(axes.len());
    for &axis in axes {
        extents.push(emit_extent(src, arrays, builder, params, scope, axis)?);
        host_extents.push(
            arrays.extent_in_scope(src, axis, scope)?.ok_or_else(|| invalid("host rectangle extent"))?,
        );
    }
    let (length, strides) = strides(builder, &extents)?;
    let output = view(builder, binding, leaf, length)?;
    let count = extent_product(&host_extents);
    Ok((
        output,
        length,
        FlatLayout {
            binding,
            logical_element: leaf.clone(),
            extents,
            host_extents,
            count,
        },
        strides,
    ))
}

pub(in crate::egglog) fn pack_result(
    src: &Decode<'_>,
    arrays: &mut super::super::compute::memory::Arrays,
    builder: &mut crate::ssa::builder::FuncBuilder,
    params: &LookupMap<SymbolId, ValueRef>,
    shape: TermId,
    ty: &Type,
    binding: BindingRef,
    value: ValueRef,
) -> Result<ValueRef, OptimizeError> {
    let (target, _, layout, strides) = shaped_view(
        src,
        arrays,
        builder,
        params,
        &ExtentBindings::default(),
        shape,
        rectangle_element(ty)?,
        binding,
    )?;
    copy_axes(
        builder,
        value,
        target,
        literal(0),
        &layout.extents,
        &strides,
        &layout.logical_element,
    )?;
    arrays.flat_layouts.insert(target, layout);
    Ok(target)
}

pub(in crate::egglog) fn write_array_result(
    builder: &mut crate::ssa::builder::FuncBuilder,
    arrays: &super::super::compute::memory::Arrays,
    source: ValueRef,
    target: ValueRef,
    length: ValueRef,
    leaf: &Type,
    grid: Option<u32>,
) -> Result<(), OptimizeError> {
    if let Some(layout) =
        arrays.flat_layouts.get(&target).filter(|_| !arrays.flat_layouts.contains_key(&source))
    {
        let (_, steps) = strides(builder, &layout.extents)?;
        return copy_axes_on_grid(
            builder,
            source,
            target,
            literal(0),
            &layout.extents,
            &steps,
            leaf,
            grid,
        );
    }
    copy_axes_on_grid(
        builder,
        source,
        target,
        literal(0),
        &[length],
        &[literal(1)],
        leaf,
        grid,
    )
}

pub(super) fn copy_axes(
    builder: &mut crate::ssa::builder::FuncBuilder,
    value: ValueRef,
    dst: ValueRef,
    base: ValueRef,
    axes: &[ValueRef],
    strides: &[ValueRef],
    leaf: &Type,
) -> Result<(), OptimizeError> {
    copy_axes_on_grid(builder, value, dst, base, axes, strides, leaf, None)
}

fn copy_axes_on_grid(
    builder: &mut crate::ssa::builder::FuncBuilder,
    value: ValueRef,
    dst: ValueRef,
    base: ValueRef,
    axes: &[ValueRef],
    strides: &[ValueRef],
    leaf: &Type,
    grid: Option<u32>,
) -> Result<(), OptimizeError> {
    let ([n, inner @ ..], [step, rest @ ..]) = (axes, strides) else {
        let place = ArrayPlace::Value(dst).at(builder, base, leaf)?;
        return store(builder, place, value);
    };
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let item = if inner.is_empty() {
        leaf.clone()
    } else {
        collection_element(&builder.func().value_ref_type(value))
            .ok_or_else(|| invalid("rectangular source row"))?
    };
    let write = |b: &mut crate::ssa::builder::FuncBuilder, i| {
        let row = ArrayPlace::Value(value).read(b, i, &item)?;
        let offset = scan_binary(b, BinaryOperator::Multiply, i, *step, &uint)?;
        let next = scan_binary(b, BinaryOperator::Add, base, offset, &uint)?;
        copy_axes(b, row, dst, next, inner, rest, leaf)
    };
    match grid {
        Some(width) => grid_stride(builder, *n, None, width, write),
        None => serial_range(builder, *n, write),
    }
}

pub(super) fn row_view(
    builder: &mut crate::ssa::builder::FuncBuilder,
    base: ValueRef,
    index: ValueRef,
    stride: ValueRef,
    layout: &FlatLayout,
) -> Result<ValueRef, OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let offset = scan_binary(builder, BinaryOperator::Multiply, index, stride, &uint)?;
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::StorageView(PureViewSource::Inherited),
                operands: vec![offset, stride, base],
            },
            types::view_array_with_size(
                &layout.logical_element,
                Type::Constructed(TypeName::SizePlaceholder, vec![]),
                types::buffer_tag(layout.binding),
            ),
        )?
        .into())
}

pub(in crate::egglog) fn strides(
    builder: &mut crate::ssa::builder::FuncBuilder,
    extents: &[ValueRef],
) -> Result<(ValueRef, Vec<ValueRef>), OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let mut total = literal(1);
    let mut strides = Vec::with_capacity(extents.len());
    for &extent in extents.iter().rev() {
        strides.push(total);
        total = if extent == literal(0) || total == literal(0) {
            literal(0)
        } else {
            scan_binary(builder, BinaryOperator::Multiply, total, extent, &uint)?
        };
    }
    strides.reverse();
    Ok((total, strides))
}

pub(in crate::egglog) fn extent_product(extents: &[ScalarExpr]) -> ScalarExpr {
    extents.iter().fold(ScalarExpr::U32(1), |left, right| ScalarExpr::Apply {
        op: "checked-mul".into(),
        ty: ScalarType::U32,
        args: vec![left, right.clone()],
    })
}

fn axes(
    src: &Decode<'_>,
    mut domain: TermId,
    mut callback: TermId,
    captures: &[TermId],
    mut result_type: TermId,
    depth: usize,
) -> Result<Vec<Axis>, OptimizeError> {
    let mut captures = captures.to_vec();
    let mut axes = Vec::with_capacity(depth);
    for index in 0..depth {
        let (params, body) = callback_body(src, callback)?;
        if params.len() != captures.len() + 1 {
            return Err(invalid("rectangular map capture arity"));
        }
        axes.push(Axis {
            domain,
            captures,
            params,
            body,
            result_type,
        });
        if index + 1 == depth {
            break;
        }
        let (events, _, _) = src.region_parts(body)?;
        let [event] = events else {
            return Err(invalid("rectangular row producer"));
        };
        let ("Eval", [_, op, arguments, result]) = src.app(*event)? else {
            return Err(invalid("rectangular map event"));
        };
        let [input, rest @ ..] = src.vector(*arguments)? else {
            return Err(invalid("rectangular row domain"));
        };
        let [ty] = src.vector(*result)? else {
            return Err(invalid("rectangular row type"));
        };
        callback = match src.app(*op)? {
            ("CapturedMap", [f]) => *f,
            ("Map", [f]) => {
                let [f] = src.vector(*f)? else {
                    return Err(invalid("rectangular row callback"));
                };
                *f
            }
            _ => return Err(invalid("rectangular row map")),
        };
        domain = *input;
        result_type = *ty;
        captures = rest.to_vec();
    }
    Ok(axes)
}

fn shape_capture_available(
    src: &Decode<'_>,
    term: TermId,
    params: &LookupMap<SymbolId, ValueRef>,
) -> Result<bool, OptimizeError> {
    let mut work = vec![term];
    while let Some(term) = work.pop() {
        if let egglog_engine::Term::App(head, args) = src.dag.get(term) {
            match (head.as_str(), args.as_slice()) {
                ("Param", [sym, _]) if !params.contains_key(&src.symbol(*sym)?) => return Ok(false),
                ("Result", _) => return Ok(false),
                _ => work.extend(args),
            }
        }
    }
    Ok(true)
}

fn literal(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}
