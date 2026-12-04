//! Emit the segmented publication selected by the packed-bucket plan.
use super::{
    extent_expr,
    memory::{Arrays, view},
    reduction::physical_length,
};
use crate::BindingRef;
use crate::egglog::{
    OptimizeError,
    collections::collection_element,
    extract::{Decode, invalid},
    to_ssa::values::{ArrayPlace, array_length, serial_range, store},
};
use crate::host::{BufferLen, Expr, ResultShape, ScalarExpr, ScalarSource};
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::{
    builder::FuncBuilder,
    layout::{storage_elem_stride, storage_value_type},
    types::{ConstantValue, InstKind, ValueRef},
};
use crate::types::{self, Type, TypeName};
use egglog_engine::TermId;

pub(super) fn publish(
    src: &Decode<'_>,
    arrays: &mut Arrays,
    b: &mut FuncBuilder,
    plan: TermId,
    source: ValueRef,
    binding: BindingRef,
) -> Result<(Type, ScalarExpr, BufferLen, ResultShape), OptimizeError> {
    let ("PackedSegments", [outer, inner, size]) = src.app(plan)? else {
        return Err(invalid("packed bucket plan"));
    };
    let outer = src.u32(*outer)?;
    let inner = src.u32(*inner)?;
    let Some(row_count) = outer.checked_mul(inner) else {
        return Err(invalid("packed bucket row count"));
    };
    let row = child_type(&b.func().value_ref_type(source))?;
    let segment = child_type(&row)?;
    let leaf = child_type(&segment)?;
    let Some(stride) = storage_elem_stride(&storage_value_type(&leaf)) else {
        return Err(invalid("packed bucket leaf stride"));
    };
    let length = BufferLen::Computed {
        bytes: capacity(src, arrays, *size)?.multiply(Expr::Integer(stride.into())),
    };
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let outer_offsets = offsets(arrays, b, &uint, outer)?;
    let inner_offsets = offsets(arrays, b, &uint, row_count)?;
    let output_capacity = physical_length(b, binding)?;
    let output = ArrayPlace::Value(view(b, binding, &leaf, output_capacity)?);
    let cursor = b.new_place(uint.clone());
    b.push_void_inst(InstKind::Alloca { result: cursor })?;
    store(b, cursor, literal(0))?;
    write(b, outer_offsets.1, literal(0), &uint, literal(0))?;
    write(b, inner_offsets.1, literal(0), &uint, literal(0))?;
    serial_range(b, literal(outer), |b, i| {
        let row_value = ArrayPlace::Value(source).read(b, i, &row)?;
        let first = arithmetic(b, &uint, BinaryOperator::Multiply, i, literal(inner))?;
        serial_range(b, literal(inner), |b, j| {
            let segment_value = ArrayPlace::Value(row_value).read(b, j, &segment)?;
            let n = array_length(b, segment_value)?;
            let start = b.push_inst(InstKind::Load { place: cursor }, uint.clone())?.into();
            serial_range(b, n, |b, k| {
                let item = ArrayPlace::Value(segment_value).read(b, k, &leaf)?;
                let index = arithmetic(b, &uint, BinaryOperator::Add, start, k)?;
                write(b, output, index, &leaf, item)
            })?;
            let end = arithmetic(b, &uint, BinaryOperator::Add, start, n)?;
            store(b, cursor, end)?;
            let index = arithmetic(b, &uint, BinaryOperator::Add, first, j)?;
            let next = arithmetic(b, &uint, BinaryOperator::Add, index, literal(1))?;
            write(b, inner_offsets.1, next, &uint, end)
        })?;
        let next = arithmetic(b, &uint, BinaryOperator::Add, i, literal(1))?;
        let end = arithmetic(b, &uint, BinaryOperator::Add, first, literal(inner))?;
        write(b, outer_offsets.1, next, &uint, end)
    })?;
    let live = b.push_inst(InstKind::Load { place: cursor }, uint)?.into();
    let live = arrays.publish_length(b, live, false)?;
    let shape = ResultShape::Segmented {
        offsets: vec![outer_offsets.0, inner_offsets.0],
        elements: extent_expr(live.clone()),
    };
    let ty = types::view_array_with_size(
        &leaf,
        Type::Constructed(TypeName::SizePlaceholder, vec![]),
        types::buffer_tag(binding),
    );
    Ok((ty, live, length, shape))
}

fn child_type(ty: &Type) -> Result<Type, OptimizeError> {
    let Some(element) = collection_element(ty) else {
        return Err(invalid("packed bucket element"));
    };
    Ok(element)
}

fn capacity(src: &Decode<'_>, arrays: &Arrays, size: TermId) -> Result<Expr, OptimizeError> {
    if let ("SumExtent", [a, b]) = src.app(size)? {
        return Ok(Expr::Add(
            Box::new(capacity(src, arrays, *a)?),
            Box::new(capacity(src, arrays, *b)?),
        ));
    }
    let Some(extent) = arrays.planned_extent(src, size)? else {
        return Err(invalid("packed bucket host capacity"));
    };
    Ok(extent_expr(extent))
}

fn offsets(
    arrays: &mut Arrays,
    builder: &mut FuncBuilder,
    ty: &Type,
    count: u32,
) -> Result<(ScalarSource, ArrayPlace), OptimizeError> {
    let Some(length) = count.checked_add(1) else {
        return Err(invalid("packed bucket offset count"));
    };
    let binding = arrays.scratch_binding(ty, ScalarExpr::U32(length))?;
    let array = view(builder, binding, ty, literal(length))?;
    Ok((
        ScalarSource::Binding {
            set: binding.set,
            binding: binding.binding,
        },
        ArrayPlace::Value(array),
    ))
}

fn arithmetic(
    builder: &mut FuncBuilder,
    ty: &Type,
    op: BinaryOperator,
    a: ValueRef,
    b: ValueRef,
) -> Result<ValueRef, OptimizeError> {
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(op),
                operands: vec![a, b],
            },
            ty.clone(),
        )?
        .into())
}

fn write(
    builder: &mut FuncBuilder,
    array: ArrayPlace,
    index: ValueRef,
    ty: &Type,
    value: ValueRef,
) -> Result<(), OptimizeError> {
    let place = array.at(builder, index, ty)?;
    store(builder, place, value)
}

fn literal(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}
