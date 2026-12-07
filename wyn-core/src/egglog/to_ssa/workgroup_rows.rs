//! Emit the row traversal selected in egglog over stored or virtual inputs.
use super::super::compute::memory::{ExtentBindings, FlatLayout};
use super::super::compute::scalar::planned_extent_value;
use super::rectangular::extent_product;
use super::{
    callback_body, clamp_range_length, combine_reduction, grid_stride, guard_if, index_range, integer_cast,
    invocation_value, lower_pure_value, reduce_workgroup, scan_binary, scan_tiles, serial_range, store,
    view, workgroup_bank, workgroup_geometry, ArrayPlace, Destination, Output, Values, VirtualArray,
};
use crate::builtins::catalog;
use crate::egglog::destinations::{RowCollectives, Traversal};
use crate::egglog::extract::invalid;
use crate::egglog::OptimizeError;
use crate::op::BinaryOperator;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::LookupMap;
use egglog_engine::TermId;

impl Values<'_, '_> {
    pub(super) fn group_condition(
        &mut self,
        event: TermId,
        cond: ValueRef,
    ) -> Result<ValueRef, OptimizeError> {
        if !matches!(self.traversal, Some(Traversal::UniformGroup { .. }))
            || !self.src.event_has_plan(event, "UniformGroupControl")?
        {
            return Ok(cond);
        }
        let builder = &mut *self.builder;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let zero = ValueRef::Const(ConstantValue::U32(0));
        let one = ValueRef::Const(ConstantValue::U32(1));
        let slot = workgroup_bank(builder, &uint, 1, 2)?.at(builder, zero, &uint)?;
        let flag = builder.push_inst(InstKind::select(zero, one, cond), uint.clone())?.into();
        let lane = invocation_value(builder, catalog().known().local_id, &uint)?;
        let leader = scan_binary(builder, BinaryOperator::Equal, lane, zero, &types::bool_type())?;
        guard_if(builder, leader, |b| store(b, slot, flag))?;
        let shared = builder.push_inst(InstKind::WorkgroupUniformLoad { place: slot }, uint)?.into();
        scan_binary(
            builder,
            BinaryOperator::NotEqual,
            shared,
            zero,
            &types::bool_type(),
        )
    }

    pub(super) fn scan_broadcast_rows(
        &mut self,
        event: TermId,
        callback: TermId,
        seed: TermId,
        source: TermId,
        ty: &Type,
        to: Destination,
        width: u32,
    ) -> Result<Output, OptimizeError> {
        let src = self.src;
        let (params, body) = callback_body(src, callback)?;
        let [(_, element), _] = params.as_slice() else {
            return Err(invalid("pointwise scan combiner"));
        };
        let neutral = self.value(seed)?;
        let input = VirtualArray::Array(self.array_place(source)?);
        let Some((output, columns, _)) = self.row_destination(event, ty, to)? else {
            return Err(invalid("rectangular scan destination"));
        };
        let builder = &mut *self.builder;
        let results = &self.results;
        let rows = input.length(src, results, builder)?;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let zero = ValueRef::Const(ConstantValue::U32(0));
        let has_cells = scan_binary(
            builder,
            BinaryOperator::NotEqual,
            columns,
            zero,
            &types::bool_type(),
        )?;
        guard_if(builder, has_cells, |b| {
            scan_tiles(
                b,
                width,
                zero,
                rows,
                |b, i| input.element_at(src, results, b, i, element),
                |b, row, value| {
                    let start = scan_binary(b, BinaryOperator::Multiply, row, columns, &uint)?;
                    serial_range(b, columns, |b, column| {
                        let index = scan_binary(b, BinaryOperator::Add, start, column, &uint)?;
                        let place = ArrayPlace::Value(output).at(b, index, element)?;
                        store(b, place, value)
                    })
                },
                neutral,
                element,
                |b, a, c| combine_reduction(src, b, &params, body, &[], a, c),
            )?;
            Ok(())
        })?;
        Output::Value(output).deliver(to, builder)
    }

    pub(super) fn row_collective(
        &mut self,
        event: TermId,
        callback: TermId,
        input: TermId,
        captures: &[TermId],
        to: Destination,
        plan: RowCollectives,
    ) -> Result<Output, OptimizeError> {
        let src = self.src;
        let ("RowFoldPlan", [combine, seed, source, extent, layout]) = src.app(src.row_fold(event)?)?
        else {
            return Err(invalid("row fold plan"));
        };
        let (params, combine) = callback_body(src, *combine)?;
        let [(_, element), (_, input_element)] = params.as_slice() else {
            return Err(invalid("row combiner"));
        };
        let (row_params, body) = callback_body(src, callback)?;
        let [(row, row_type), capture_params @ ..] = row_params.as_slice() else {
            return Err(invalid("row callback"));
        };
        if capture_params.len() != captures.len() {
            return Err(invalid("row capture arity"));
        }
        let neutral = self.value(*seed)?;
        let input = self.array_place(input)?;
        let mut locals = LookupMap::default();
        for ((symbol, _), capture) in capture_params.iter().zip(captures) {
            locals.insert(*symbol, self.value(*capture)?);
        }
        let arrays = self.arrays.as_deref_mut().ok_or_else(|| invalid("row layout"))?;
        let binding = *arrays.outputs.get(&event).ok_or_else(|| invalid("row destination"))?;
        let builder = &mut *self.builder;
        let rows = input.length(builder)?;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let zero = ValueRef::Const(ConstantValue::U32(0));
        let columns = match src.app(*extent)? {
            ("FixedExtent", [n]) => Some(src.u32(*n)?),
            ("RangeExtent", [_]) => None,
            _ => return Err(invalid("row extent")),
        };
        let (layout, _) = src.app(*layout)?;
        let scan = layout != "ScalarRows";
        let mut flat_width = None;
        let output = match layout {
            "ScalarRows" => view(builder, binding, element, rows)?,
            "InlineRows" => {
                let width = columns.ok_or_else(|| invalid("inline row extent"))?;
                view(
                    builder,
                    binding,
                    &types::sized_array(width as usize, element.clone()),
                    rows,
                )?
            }
            "FlatRows" => {
                let ("RangeExtent", [width]) = src.app(*extent)? else {
                    return Err(invalid("flat row extent"));
                };
                let mut scope = ExtentBindings::default();
                for ((symbol, _), capture) in capture_params.iter().zip(captures) {
                    let host = planned_extent_value(src, arrays, &scope, *capture)?
                        .ok_or_else(|| invalid("host row extent capture"))?;
                    scope.scalar.insert(*symbol, host);
                }
                let host_extents = vec![
                    arrays.input_length(plan.source)?.ok_or_else(|| invalid("host row count"))?,
                    arrays
                        .extent_in_scope(src, *extent, &scope)?
                        .ok_or_else(|| invalid("host row width"))?,
                ];
                let width = lower_pure_value(src, builder, locals.clone(), *width)?;
                let width = clamp_range_length(builder, width)?;
                let width = integer_cast(builder, width, &uint)?;
                let cells = scan_binary(builder, BinaryOperator::Multiply, rows, width, &uint)?;
                let output = view(builder, binding, element, cells)?;
                let count = extent_product(&host_extents);
                arrays.flat_layouts.insert(
                    output,
                    FlatLayout {
                        binding,
                        logical_element: element.clone(),
                        extents: vec![rows, width],
                        host_extents,
                        count,
                    },
                );
                flat_width = Some(width);
                output
            }
            _ => return Err(invalid("row output layout")),
        };
        let output_place = ArrayPlace::Value(output);
        if src.event_has_plan(event, "NoRowElements")? {
            if !scan {
                grid_stride(builder, rows, None, plan.width, |builder, index| {
                    let place = output_place.at(builder, index, element)?;
                    store(builder, place, neutral)
                })?;
            }
            return Output::Value(output).deliver(to, builder);
        }
        let results = &self.results;
        let one_lane = plan.rows_per_group > 1;
        let emit = |builder: &mut FuncBuilder, index| {
            let source = if let Some(columns) = columns {
                let row = input.at(builder, index, row_type)?;
                VirtualArray::Array(ArrayPlace::Local(
                    row,
                    ValueRef::Const(ConstantValue::U32(columns)),
                ))
            } else {
                locals.insert(*row, input.read(builder, index, row_type)?);
                VirtualArray::from_expr(src, builder, &locals, body, *source)?
            };
            let length = source.length(src, results, builder)?;
            let read = |b: &mut FuncBuilder, i| source.element_at(src, results, b, i, input_element);
            let combine =
                |b: &mut FuncBuilder, a, c| combine_reduction(src, b, &params, combine, &[], a, c);
            let row_base = flat_width
                .map(|width| scan_binary(builder, BinaryOperator::Multiply, index, width, &uint))
                .transpose()?;
            let row_place =
                if row_base.is_none() { Some(output_place.at(builder, index, element)?) } else { None };
            let write = |b: &mut FuncBuilder, i, value| {
                let place = match row_base {
                    Some(base) => {
                        let offset = scan_binary(b, BinaryOperator::Add, base, i, &uint)?;
                        output_place.at(b, offset, element)?
                    }
                    None => {
                        let row = row_place.ok_or_else(|| invalid("inline row destination"))?;
                        if scan {
                            ArrayPlace::Local(row, length).at(b, i, element)?
                        } else {
                            row
                        }
                    }
                };
                store(b, place, value)
            };
            if one_lane {
                let accumulator = builder.new_place(element.clone());
                builder.push_void_inst(InstKind::Alloca { result: accumulator })?;
                store(builder, accumulator, neutral)?;
                serial_range(builder, length, |b, i| {
                    let prev = b.push_inst(InstKind::Load { place: accumulator }, element.clone())?;
                    let item = read(b, i)?;
                    let next = combine(b, prev.into(), item)?;
                    store(b, accumulator, next)?;
                    if scan {
                        write(b, i, next)?;
                    }
                    Ok(())
                })?;
                if !scan {
                    let value =
                        builder.push_inst(InstKind::Load { place: accumulator }, element.clone())?;
                    write(builder, zero, value.into())?;
                }
            } else if scan {
                scan_tiles(
                    builder, plan.width, zero, length, read, write, neutral, element, combine,
                )?;
            } else {
                let value =
                    reduce_workgroup(builder, plan.width, neutral, zero, length, element, read, combine)?;
                let lane = invocation_value(builder, catalog().known().local_id, &uint)?;
                let leader = scan_binary(builder, BinaryOperator::Equal, lane, zero, &types::bool_type())?;
                guard_if(builder, leader, |b| write(b, zero, value))?;
                builder.push_void_inst(InstKind::ControlBarrier)?;
            }
            Ok(())
        };
        if one_lane {
            grid_stride(builder, rows, None, plan.width, emit)?;
        } else {
            let (group, groups) = workgroup_geometry(builder, None)?;
            index_range(builder, rows, group, groups, emit)?;
        }
        Output::Value(output).deliver(to, builder)
    }
}
