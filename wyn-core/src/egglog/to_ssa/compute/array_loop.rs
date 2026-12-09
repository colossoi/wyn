//! A loop-carried array must remain readable until the entire next value is available.
use super::array_view::Shape;
use super::*;
use crate::egglog::region::Event;
use crate::types::rectangular_axes;

pub(super) fn lower(
    lowering: &TraversalLowering<'_, '_>,
    buffers: TermId,
    event: Event,
    scalars: &mut ScalarScope,
    b: &mut FuncBuilder,
    bindings: &BindingAllocator<'_>,
) -> Result<ArrayView, OptimizeError> {
    let src = lowering.src;
    let operands = src.vector(event.args)?;
    let initial_operand = *operands.first().ok_or_else(|| invalid("array loop seed"))?;
    let mut args = scalars.operands(src, event.args, b)?;
    let init = args[0];
    let shape = Shape::operand(src, scalars, b, initial_operand, init)?
        .ok_or_else(|| invalid("initial loop shape"))?;
    if matches!(args.as_slice(), [_, ValueRef::Const(crate::ssa::types::ConstantValue::I32(n))] if *n <= 0)
    {
        return Ok(shape.view(init));
    }
    let [ty] = src.vector(event.types)? else {
        return Err(invalid("array loop result"));
    };
    let ty = src.ty(*ty)?;
    let (_, element) = rectangular_axes(&ty);
    let length = shape.cells(b)?;
    let mut allocate = |term| -> Result<ArrayView, OptimizeError> {
        let (mode, [source]) = src.app(term)? else {
            return Err(invalid("loop buffer"));
        };
        if *source != initial_operand {
            return Err(invalid("loop capacity source"));
        }
        let binding = bindings.intermediate(&shape, element, crate::host::InitialContents::Zeroed)?;
        let buffer = shape.clone().view(b.storage_view(binding, element, length)?);
        match mode {
            "InitializedFrom" => buffer.copy_from(b, init, scalars.arrays.get(&init))?,
            "ScratchLike" => {}
            _ => return Err(invalid("loop buffer initialization")),
        }
        Ok(buffer)
    };
    enum BodyTarget {
        Scratch(ArrayView),
        Carry(TermId),
    }
    let (carry, target) = match src.app(buffers)? {
        ("CopyBack", [carry, scratch]) => (allocate(*carry)?, BodyTarget::Scratch(allocate(*scratch)?)),
        ("UpdateCarry", [carry, binder]) => (allocate(*carry)?, BodyTarget::Carry(*binder)),
        _ => return Err(invalid("loop storage plan")),
    };
    scalars.arrays.insert(carry.data, carry.clone());
    args[0] = carry.data;
    scalars.lower_loop(src, b, event, &args, |scope, body, b| {
        match target {
            BodyTarget::Scratch(scratch) => {
                lowering.fill_region(body, scope, b, &scratch, bindings)?;
                carry.copy_from(b, scratch.data, Some(&scratch))?;
            }
            BodyTarget::Carry(binder) => {
                let row = shape.clone().view(scope.value(src, binder, b)?);
                lowering.fill_region(body, scope, b, &row, bindings)?;
            }
        }
        Ok(carry.data)
    })?;
    Ok(carry)
}
