//! Emit the events and transfers selected for a producer dispatch.
use super::super::graphics::bind_inputs;
use super::super::values::{
    guard_if, invocation_value, lower_dispatch_members, scan_binary, store, ArrayPlace,
};
use super::memory::{view, Arrays, FlatLayout};
use super::reduction::{grid_count, grid_dispatch};
use crate::ast::Span;
use crate::builtins::catalog;
use crate::egglog::collections::collection_element;
use crate::egglog::destinations::Traversal;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::flow::ExecutionModel;
use crate::host::{DispatchSize, ScalarExpr};
use crate::interface::publish::EntryPoint;
use crate::op::BinaryOperator;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, Terminator, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{EntryId, LookupSet, SymbolId};
use egglog_engine::TermId;

pub(super) fn prepare(
    src: &Decode<'_>,
    name: &str,
    region: TermId,
    params: &[(SymbolId, Type)],
    consumer: &mut FuncBuilder,
    arrays: &mut Arrays,
    entry_id: EntryId,
    events: TermId,
    exports: TermId,
    launch: TermId,
    extent: TermId,
) -> Result<(EntryPoint, DispatchSize), OptimizeError> {
    let ("Launch1D", [_, width, mode]) = src.app(launch)? else {
        return Err(invalid("producer launch"));
    };
    let width = src.u32(*width)?;
    let traversal = match src.app(*mode)? {
        ("RectangularMap", []) => Traversal::RectangularMap(width),
        ("GridStride", []) => Traversal::GridStride(width),
        ("SerialRange", []) => Traversal::SerialRange,
        _ => return Err(invalid("producer traversal")),
    };
    let selected = src
        .set(events)?
        .iter()
        .map(|&event| {
            let ("Eval", [id, ..]) = src.app(event)? else {
                return Err(invalid("producer dispatch member"));
            };
            Ok(*id)
        })
        .collect::<Result<LookupSet<_>, _>>()?;
    let mut schedule = src.schedule(region)?.events;
    schedule.retain(|event| selected.contains(&event.id));
    if schedule.len() != selected.len() {
        return Err(invalid("scheduled producer dispatch members"));
    }
    let mut exported = Vec::new();
    let mut buffers = crate::LookupMap::default();
    let mut scalars = crate::LookupMap::default();
    for &export in src.set(exports)? {
        let id = match src.app(export)? {
            ("FlatDispatchValue", [id]) => *id,
            ("ScalarDispatchValue", [id, ty]) => {
                let ty = src.ty(*ty)?;
                let binding = arrays.scratch_binding(&ty, ScalarExpr::U32(1))?;
                scalars.insert(*id, (binding, ty));
                *id
            }
            ("LinearDispatchValue", [id, extent]) => {
                let Some(event) = schedule.iter().find(|event| event.id == *id) else {
                    return Err(invalid("producer dispatch export member"));
                };
                let [ty] = src.vector(event.types)? else {
                    return Err(invalid("producer dispatch export type"));
                };
                let ty = src.ty(*ty)?;
                let element =
                    collection_element(&ty).ok_or_else(|| invalid("producer dispatch element"))?;
                let ("FixedExtent", [length]) = src.app(*extent)? else {
                    return Err(invalid("linear dispatch extent"));
                };
                let length = src.u32(*length)?;
                let binding = arrays.scratch_binding(&element, ScalarExpr::U32(length))?;
                buffers.insert(*id, (binding, element, length));
                *id
            }
            _ => return Err(invalid("producer dispatch export")),
        };
        exported.push(id);
    }
    let mut builder = FuncBuilder::new(
        arrays.inputs.iter().map(|i| i.ty.clone()).collect(),
        types::unit(),
    );
    builder.track_buffer_accesses();
    let (locals, mut accesses) = bind_inputs(src, &mut builder, &arrays.inputs, params, region)?;
    let layouts = std::mem::take(&mut arrays.flat_layouts);
    for (&id, &(binding, ..)) in &buffers {
        arrays.outputs.insert(id, binding);
    }
    let values =
        lower_dispatch_members(src, &mut builder, locals, arrays, &schedule, &exported, traversal)?;
    for id in buffers.keys() {
        arrays.outputs.remove(id);
    }
    let produced_layouts = std::mem::replace(&mut arrays.flat_layouts, layouts);
    for event in &schedule {
        arrays.prefix_results.insert(event.id, None);
    }
    let mut layout_extent = None;
    for (id, value) in exported.into_iter().zip(values) {
        if let Some((binding, ty)) = scalars.remove(&id) {
            let writer = ArrayPlace::Value(view(&mut builder, binding, &ty, literal(1))?);
            let slot = writer.at(&mut builder, literal(0), &ty)?;
            store(&mut builder, slot, value)?;
            let reader = ArrayPlace::Value(view(consumer, binding, &ty, literal(1))?);
            let value = reader.read(consumer, literal(0), &ty)?;
            arrays.prefix_results.insert(id, Some(value));
            continue;
        }
        if let Some((binding, element, length)) = buffers.remove(&id) {
            let value = view(consumer, binding, &element, literal(length))?;
            arrays.prefix_results.insert(id, Some(value));
            continue;
        }
        let Some(layout) = produced_layouts.get(&value).cloned() else {
            return Err(invalid("producer's rectangular layout"));
        };
        layout_extent = Some(layout.count.clone());
        let value = transfer_rectangle(&mut builder, consumer, arrays, layout)?;
        arrays.prefix_results.insert(id, Some(value));
    }
    let count = if let ("LayoutExtent", []) = src.app(extent)? {
        let Some(count) = layout_extent else {
            return Err(invalid("producer's rectangular dispatch extent"));
        };
        count
    } else {
        let Some(count) = arrays.planned_extent(src, extent)? else {
            return Err(invalid("producer dispatch extent"));
        };
        count
    };
    let groups = grid_count(None, &count, width);
    let dispatch = grid_dispatch(None, count, groups);
    builder.terminate(Terminator::Return(None))?;
    for (binding, access) in builder.take_buffer_accesses() {
        accesses.entry(binding).and_modify(|prior| *prior = prior.merge(access)).or_insert(access);
    }
    let entry = EntryPoint {
        id: entry_id,
        name: format!("{name}_produce"),
        execution_model: ExecutionModel::Compute {
            local_size: (width, 1, 1),
        },
        body: builder.finish()?,
        parameter_inputs: (0..arrays.inputs.len()).map(|index| vec![index]).collect(),
        inputs: arrays.inputs.clone(),
        outputs: vec![],
        storage_bindings: arrays.scratch.clone(),
        stage_descriptor_storage_accesses: accesses.clone(),
        pipeline_storage_accesses: accesses,
        span: Span::generated(),
    };
    Ok((entry, dispatch))
}

fn transfer_rectangle(
    producer: &mut FuncBuilder,
    consumer: &mut FuncBuilder,
    arrays: &mut Arrays,
    mut layout: FlatLayout,
) -> Result<ValueRef, OptimizeError> {
    let rank = u32::try_from(layout.extents.len()).map_err(|_| invalid("rectangle rank"))?;
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let shape = arrays.scratch_binding(&uint, ScalarExpr::U32(rank))?;
    let writer = ArrayPlace::Value(view(producer, shape, &uint, literal(rank))?);
    let thread = invocation_value(producer, catalog().known().thread_id, &uint)?;
    let leader = scan_binary(
        producer,
        BinaryOperator::Equal,
        thread,
        literal(0),
        &types::bool_type(),
    )?;
    guard_if(producer, leader, |builder| {
        for (axis, &extent) in (0..).zip(&layout.extents) {
            let slot = writer.at(builder, literal(axis), &uint)?;
            store(builder, slot, extent)?;
        }
        Ok(())
    })?;
    let reader = ArrayPlace::Value(view(consumer, shape, &uint, literal(rank))?);
    layout.extents.clear();
    let mut length = literal(1);
    for axis in 0..rank {
        let extent = reader.read(consumer, literal(axis), &uint)?;
        length = scan_binary(consumer, BinaryOperator::Multiply, length, extent, &uint)?;
        layout.extents.push(extent);
    }
    let value = view(consumer, layout.binding, &layout.logical_element, length)?;
    arrays.flat_layouts.insert(value, layout);
    Ok(value)
}

fn literal(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}
