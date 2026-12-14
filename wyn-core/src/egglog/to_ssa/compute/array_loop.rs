//! A loop-carried array must remain readable until the entire next value is available.
use super::array_view::Shape;
use super::*;
use crate::egglog::region::Event;
use crate::types::rectangular_axes;

pub(super) fn lower(
    lowering: &TraversalLowering<'_, '_>,
    binder: TermId,
    event: Event,
    scalars: &mut ScalarScope,
    b: &mut FuncBuilder,
    bindings: &BindingAllocator<'_>,
) -> Result<ValueRef, OptimizeError> {
    let src = lowering.src;
    let operands = src.vector(event.args)?;
    let initial_operand = *operands.first().ok_or_else(|| invalid("array loop seed"))?;
    let mut args = scalars.operands(src, event.args, b)?;
    let init = args[0];
    let shape = Shape::operand(src, scalars, b, initial_operand, init)?
        .ok_or_else(|| invalid("initial loop shape"))?;
    if matches!(args.as_slice(), [_, ValueRef::Const(crate::ssa::types::ConstantValue::I32(n))] if *n <= 0)
    {
        scalars.arrays.insert(init, shape.view(init));
        return Ok(init);
    }
    let [ty] = src.vector(event.types)? else {
        return Err(invalid("array loop result"));
    };
    let ty = src.ty(*ty)?;
    let (_, element) = rectangular_axes(&ty);
    let length = shape.cells(b)?;
    let binding = bindings.intermediate(&shape, element, crate::host::InitialContents::Zeroed)?;
    let carry = shape.clone().view(b.storage_view(binding, element, length)?);
    carry.copy_from(b, init, scalars.arrays.get(&init))?;
    scalars.arrays.insert(carry.data, carry.clone());
    args[0] = carry.data;
    scalars.lower_loop(src, b, event, &args, Some(&shape), None, |scope, body, b, _| {
        let row = shape.clone().view(scope.value(src, binder, b)?);
        lowering.fill_region(body, scope, b, &row, bindings, None)?;
        Ok(carry.data)
    })
}
