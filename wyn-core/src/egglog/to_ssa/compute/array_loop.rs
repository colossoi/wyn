//! A loop-carried array must remain readable until the entire next value is available.
use super::super::values::{binary, guard_if, integer_cast, serial_range};
use super::array_view::Shape;
use super::*;
use crate::egglog::collections::rectangular_axes;
use crate::egglog::region::Event;
use crate::op::BinaryOperator;

pub(super) fn lower(
    lowering: &TraversalLowering<'_, '_>,
    buffers: TermId,
    event: Event,
    scalars: &ScalarScope,
    b: &mut FuncBuilder,
    bindings: &mut BindingAllocator<'_>,
) -> Result<ArrayView, OptimizeError> {
    let src = lowering.src;
    let ("ForRange", [acc, index, body]) = src.app(event.op)? else {
        return Err(invalid("planned array loop"));
    };
    let (acc, ty) = src.binder(*acc)?;
    let (index, it) = src.binder(*index)?;
    let [init, bound] = src.vector(event.args)? else {
        return Err(invalid("array loop operands"));
    };
    let initial_operand = *init;
    let init = scalars.value(src, initial_operand, b)?;
    let bound = scalars.value(src, *bound, b)?;
    let shape = Shape::operand(src, scalars, b, initial_operand, init)?
        .ok_or_else(|| invalid("initial loop shape"))?;
    if matches!(bound, ValueRef::Const(ConstantValue::I32(n)) if n <= 0) {
        return Ok(shape.view(init));
    }
    let (_, element) = rectangular_axes(&ty);
    let length = shape.cells(b)?;
    let ("CopyBack", [carry, scratch]) = src.app(buffers)? else {
        return Err(invalid("loop storage plan"));
    };
    let mut allocate = |term| -> Result<ArrayView, OptimizeError> {
        let (mode, [source]) = src.app(term)? else {
            return Err(invalid("loop buffer"));
        };
        if *source != initial_operand {
            return Err(invalid("loop capacity source"));
        }
        let binding = bindings.intermediate(&shape, element)?;
        let buffer = shape.clone().view(view(b, binding, element, length)?);
        match mode {
            "InitializedFrom" => buffer.copy_from(b, init, scalars.arrays.get(&init))?,
            "ScratchLike" => {}
            _ => return Err(invalid("loop buffer initialization")),
        }
        Ok(buffer)
    };
    let carry = allocate(*carry)?;
    let scratch = allocate(*scratch)?;
    let positive = binary(
        b,
        BinaryOperator::Greater,
        bound,
        ValueRef::Const(ConstantValue::I32(0)),
        &types::bool_type(),
    )?;
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    guard_if(b, positive, |b| {
        let rounds = integer_cast(b, bound, &uint)?;
        serial_range(b, rounds, |b, i| {
            let mut scope = scalars.clone();
            scope.locals.insert(acc, carry.data);
            scope.arrays.insert(carry.data, carry.clone());
            scope.locals.insert(index, integer_cast(b, i, &it)?);
            lowering.fill_region(*body, &mut scope, b, &scratch, bindings)?;
            carry.copy_from(b, scratch.data, Some(&scratch))
        })
    })?;
    Ok(carry)
}
