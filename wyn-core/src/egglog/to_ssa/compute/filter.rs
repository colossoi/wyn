//! Emit a compaction dispatch selected by egglog.
use super::super::graphics::bind_inputs;
use super::super::values::{
    array_length, callback_body, cooperative_filter, lower_pure_value, lower_region, ArrayPlace,
    Destination,
};
use super::dispatch::{ArrayTransfer, Length};
use super::memory::Arrays;
use super::producer::Transfer;
use super::reduction::write_from_leader;
use super::region::finish;
use crate::egglog::collections::collection_element;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::host::DispatchSize;
use crate::interface::publish::EntryPoint;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{EntryId, SymbolId};
use egglog_engine::TermId;

pub(super) fn compact(
    src: &Decode<'_>,
    name: &str,
    region: TermId,
    parameters: &[(SymbolId, Type)],
    consumer: &mut FuncBuilder,
    arrays: &mut Arrays,
    id: EntryId,
    event: i64,
    extent: TermId,
    width: u32,
    length: Length,
    data: TermId,
    count: TermId,
) -> Result<(EntryPoint, DispatchSize), OptimizeError> {
    let mut producer = None;
    for &member in &src.schedule(region)?.events {
        if src.event_number(member.id)? == event {
            producer = Some(member);
            break;
        }
    }
    let Some(producer) = producer else {
        return Err(invalid("filter prefix event"));
    };
    let ("Filter", [predicate]) = src.app(producer.op)? else {
        return Err(invalid("filter prefix operation"));
    };
    let ([input, captures @ ..], [array]) = (src.vector(producer.args)?, src.vector(producer.types)?)
    else {
        return Err(invalid("closed filter prefix operands"));
    };
    let array = src.ty(*array)?;
    let Some(element) = collection_element(types::strip_existentials(&array)) else {
        return Err(invalid("filter prefix element type"));
    };
    let (params, predicate) = callback_body(src, *predicate)?;
    if params.len() != captures.len() + 1 {
        return Err(invalid("closed filter predicate parameters"));
    }

    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let mut builder = FuncBuilder::new(
        arrays.inputs.iter().map(|input| input.ty.clone()).collect(),
        types::unit(),
    );
    builder.track_buffer_accesses();
    let (locals, accesses) = bind_inputs(src, &mut builder, &arrays.inputs, parameters, producer.args)?;
    let captured = captures
        .iter()
        .map(|&capture| lower_pure_value(src, &mut builder, locals.clone(), capture))
        .collect::<Result<Vec<_>, _>>()?;
    let input = lower_pure_value(src, &mut builder, locals, *input)?;
    let capacity = array_length(&mut builder, input)?;
    let host_capacity =
        arrays.planned_extent(src, extent)?.ok_or_else(|| invalid("compaction input capacity"))?;
    let transfer = if let Some(&binding) = arrays.outputs.get(&producer.id) {
        ArrayTransfer::bind(arrays, &element, binding, length)?
    } else {
        ArrayTransfer::allocate(arrays, &element, host_capacity, length)?
    };
    let output = transfer.output(&mut builder, capacity)?;
    let length = cooperative_filter(
        &mut builder,
        width,
        ArrayPlace::Value(input),
        ArrayPlace::Value(output),
        capacity,
        &element,
        |builder, value| {
            lower_region(
                src,
                predicate,
                builder,
                params
                    .iter()
                    .map(|(symbol, _)| *symbol)
                    .zip(std::iter::once(value).chain(captured.iter().copied()))
                    .collect(),
                Destination::Virtual,
                None,
            )?
            .ok_or_else(|| invalid("filter prefix predicate result"))
        },
        |_, value| Ok(value),
    )?;
    let count_output = transfer.count_place(&mut builder)?;
    let zero = ValueRef::Const(ConstantValue::U32(0));
    let place = count_output.at(&mut builder, zero, &uint)?;
    write_from_leader(&mut builder, place, length)?;

    let result = transfer.input(consumer)?;
    arrays.prefix_results.insert(producer.id, Some(result));
    arrays.dispatch_bindings.insert(data, transfer.binding());
    arrays.dispatch_bindings.insert(count, transfer.live_count()?);
    arrays.transfers.insert(producer.id, Transfer::Array(transfer));
    let entry = finish(format!("{name}_compact"), id, width, builder, accesses, arrays)?;
    Ok((
        entry,
        DispatchSize::Fixed {
            x: 1,
            y: 1,
            z: 1,
            explicit: true,
        },
    ))
}
