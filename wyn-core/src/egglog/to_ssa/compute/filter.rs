//! Emit a compaction dispatch selected by egglog.
use super::super::values::{
    ArrayPlace, Destination, callback_body, cooperative_filter, guard_if, invocation_value,
    lower_pure_value, lower_region, store,
};
use super::dispatch::{ArrayTransfer, Length};
use super::memory::Arrays;
use crate::ast::Span;
use crate::builtins::catalog;
use crate::egglog::OptimizeError;
use crate::egglog::collections::collection_element;
use crate::egglog::extract::{Decode, invalid};
use crate::flow::ExecutionModel;
use crate::host::{DispatchSize, ScalarExpr};
use crate::interface::publish::EntryPoint;
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, Terminator, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{EntryId, LookupMap};
use egglog_engine::TermId;

pub(super) fn compact(
    src: &Decode<'_>,
    name: &str,
    region: TermId,
    consumer: &mut FuncBuilder,
    arrays: &mut Arrays,
    id: EntryId,
    event: i64,
    capacity: u32,
    width: u32,
    length: Length,
) -> Result<(EntryPoint, DispatchSize), OptimizeError> {
    let mut producer = None;
    for member in src.schedule(region)?.events {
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
    let ([input], [array]) = (src.vector(producer.args)?, src.vector(producer.types)?) else {
        return Err(invalid("closed filter prefix operands"));
    };
    let array = src.ty(*array)?;
    let Some(element) = collection_element(types::strip_existentials(&array)) else {
        return Err(invalid("filter prefix element type"));
    };
    let (params, predicate) = callback_body(src, *predicate)?;
    let [(parameter, _)] = params.as_slice() else {
        return Err(invalid("closed filter predicate parameter"));
    };

    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let literal = |value| ValueRef::Const(ConstantValue::U32(value));
    let transfer = ArrayTransfer::allocate(arrays, &element, ScalarExpr::U32(capacity), length)?;
    let mut builder = FuncBuilder::new(vec![], types::unit());
    builder.track_buffer_accesses();
    let input = lower_pure_value(src, &mut builder, LookupMap::default(), *input)?;
    let output = transfer.output(&mut builder, literal(capacity))?;
    let length = cooperative_filter(
        &mut builder,
        width,
        ArrayPlace::Value(input),
        ArrayPlace::Value(output),
        literal(capacity),
        &element,
        |builder, value| {
            lower_region(
                src,
                predicate,
                builder,
                LookupMap::from_iter([(*parameter, value)]),
                Destination::Virtual,
                None,
            )?
            .ok_or_else(|| invalid("filter prefix predicate result"))
        },
    )?;
    let lane = invocation_value(&mut builder, catalog().known().local_id, &uint)?;
    let first = builder.push_inst(
        InstKind::Op {
            tag: OpTag::BinOp(BinaryOperator::Equal),
            operands: vec![lane, literal(0)],
        },
        types::bool_type(),
    )?;
    let count_output = transfer.count_place(&mut builder)?;
    guard_if(&mut builder, first.into(), |builder| {
        let place = count_output.at(builder, literal(0), &uint)?;
        store(builder, place, length)
    })?;
    builder.terminate(Terminator::Return(None))?;
    let accesses = builder.take_buffer_accesses();

    let result = transfer.input(consumer)?;
    arrays.prefix_results.insert(producer.id, result);
    let entry = EntryPoint {
        id,
        name: format!("{name}_compact"),
        execution_model: ExecutionModel::Compute {
            local_size: (width, 1, 1),
        },
        body: builder.finish()?,
        parameter_inputs: vec![],
        inputs: vec![],
        outputs: vec![],
        storage_bindings: arrays.scratch.clone(),
        stage_descriptor_storage_accesses: accesses.clone(),
        pipeline_storage_accesses: accesses,
        span: Span::generated(),
    };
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
