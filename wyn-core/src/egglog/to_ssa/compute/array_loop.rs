//! A loop-carried array must remain readable until the entire next value is available.
use super::array_view::Shape;
use super::*;
use crate::egglog::region::Event;
use crate::types::rectangular_axes;

// Bind only the selected allocation to the destination. A projected or forwarded
// return still denotes the value produced at this site.
fn emit_to_block(
    lowering: &TraversalLowering,
    body: TermId,
    scope: &mut ScalarScope,
    b: &mut FuncBuilder,
    binding: Destination,
    writer: i64,
    bindings: &BindingAllocator,
) -> Result<ValueRef, OptimizeError> {
    let src = lowering.src;
    scope.region_events(src, body, b, |scope, event, b| {
        lowering.region_event(body, scope, event, b, Some(binding), Some(writer), bindings)
    })?;
    scope.results.get(&writer).copied().ok_or_else(|| invalid("loop result block"))
}

pub(super) fn lower(
    lowering: &TraversalLowering<'_, '_>,
    buffers: TermId,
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
    let recipe = src.app(buffers)?;
    let bounds = match recipe {
        ("CopyBack", [_, _, capacity]) => match src.app(*capacity)? {
            ("ViewCellsCapacity", [seed]) if *seed == initial_operand => None,
            ("CapacityProduct", [bounds]) => Some(*bounds),
            _ => return Err(invalid("loop rectangle")),
        },
        ("UpdateCarry", [_]) => None,
        _ => return Err(invalid("loop storage plan")),
    };
    let shape = if let Some(bounds) = bounds {
        let bounds = src.vector(bounds)?;
        if shape.rank() != bounds.len() {
            return Err(invalid("loop axis plan"));
        }
        shape.map_axes(|axis, mut dim| {
            dim.capacity = Some(extent::count(
                src,
                lowering.params,
                lowering.inputs,
                bounds[axis],
            )?);
            Ok(dim)
        })?
    } else {
        shape
    };
    let length = shape.cells(b)?;
    let allocate = || bindings.intermediate(&shape, element, crate::host::InitialContents::Zeroed);
    let carry = shape.clone().view(b.storage_view(allocate()?, element, length)?);
    carry.copy_from(b, init, scalars.arrays.get(&init))?;
    enum BodyTarget {
        Row(ArrayView),
        Buffer(BindingRef),
        Update(TermId),
    }
    let target = match recipe {
        ("UpdateCarry", [binder]) => BodyTarget::Update(*binder),
        _ if bounds.is_some() => BodyTarget::Buffer(allocate()?),
        _ => BodyTarget::Row(shape.clone().view(b.storage_view(allocate()?, element, length)?)),
    };
    scalars.arrays.insert(carry.data, carry.clone());
    args[0] = carry.data;
    scalars.lower_loop(src, b, event, &args, Some(&shape), None, |scope, body, b, _| {
        let destination = match &target {
            BodyTarget::Row(view) => Destination::Row(view),
            BodyTarget::Buffer(binding) => Destination::Buffer(*binding),
            BodyTarget::Update(binder) => {
                let row = shape.clone().view(scope.value(src, *binder, b)?);
                lowering.fill_region(body, scope, b, &row, bindings)?;
                return Ok(carry.data);
            }
        };
        let ("CopyBack", [_, site, _]) = recipe else {
            return Err(invalid("copy-back allocation"));
        };
        let value = emit_to_block(
            lowering,
            body,
            scope,
            b,
            destination,
            src.number(*site)?,
            bindings,
        )?;
        let produced = scope.arrays.get(&value).ok_or_else(|| invalid("loop body array view"))?;
        let cells = produced.shape.cells(b)?;
        let next = produced.shape.clone().view(b.subview(carry.data, ValueRef::u32(0), cells)?);
        next.copy_from(b, value, Some(produced))?;
        let value = next.data;
        scope.arrays.insert(value, next);
        Ok(value)
    })
}

// The binding contains two contiguous blocks per row. Seed and writer target
// have distinct offsets. The two scalar backedges exchange those offsets.
pub(super) fn double_buffer_row(
    lowering: &TraversalLowering<'_, '_>,
    event: Event,
    scope: &mut ScalarScope,
    b: &mut FuncBuilder,
    bindings: &BindingAllocator<'_>,
    rows: &Dimension,
    index: ValueRef,
    shape: &Shape,
    writer: i64,
) -> Result<ValueRef, OptimizeError> {
    let src = lowering.src;
    let mut args = scope.operands(src, event.args, b)?;
    let ty = src.ty(src.vector(event.types)?[0])?;
    let (_, element) = rectangular_axes(&ty);
    let pair = Shape::new(Dimension::fixed(2), shape.axes().to_vec());
    let arena = Shape::new(rows.clone(), pair.axes().to_vec());
    let binding = bindings.intermediate(&arena, element, crate::host::InitialContents::Uninitialized)?;
    let length = arena.cells(b)?;
    let data = b.storage_view(binding, element, length)?;
    let lane = arena.view(data).row(b, index)?.ok_or_else(|| invalid("double buffer row"))?;
    let cells = shape.cells(b)?;
    let view = |b: &mut FuncBuilder, offset| -> Result<ArrayView, OptimizeError> {
        Ok(shape.clone().view(b.subview(lane.data, offset, cells)?))
    };
    view(b, ValueRef::u32(0))?.copy_from(b, args[0], scope.arrays.get(&args[0]))?;
    args[0] = b.pack(vec![ValueRef::u32(0), cells])?;
    let unpack = |scope: &mut ScalarScope, b: &mut FuncBuilder, state| {
        let current = b.field(state, 0)?;
        let v = view(b, current)?;
        let data = v.data;
        scope.arrays.insert(data, v);
        Ok(data)
    };
    scope.lower_loop(
        src,
        b,
        event,
        &args,
        None,
        Some(&unpack),
        |scope, body, b, state| {
            let current = b.field(state, 0)?;
            let spare = b.field(state, 1)?;
            let target = view(b, spare)?;
            emit_to_block(
                lowering,
                body,
                scope,
                b,
                Destination::Row(&target),
                writer,
                bindings,
            )?;
            Ok(b.pack(vec![spare, current])?)
        },
    )
}
