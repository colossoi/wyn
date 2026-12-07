//! Emit the events and transfers selected for a producer dispatch.
use super::super::graphics::bind_inputs;
use super::super::values::{
    guard_if, invocation_value, lower_dispatch_members, scan_binary, store, ArrayPlace,
};
use super::dispatch::{member_ids, ArrayTransfer};
use super::memory::{scalar_type, view, Arrays, FlatLayout};
use super::reduction::{bind_partials, grid_count, grid_dispatch, write_from_leader, PartialReduction};
use super::region::finish;
use crate::builtins::catalog;
use crate::egglog::destinations::Traversal;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::host::{DispatchSize, ScalarExpr, ScalarSource};
use crate::interface::publish::EntryPoint;
use crate::op::BinaryOperator;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{BindingRef, EntryId, SymbolId};
use egglog_engine::TermId;

/// A dispatch export contains physical resources. Its SSA handle belongs to each consuming shader.
pub(in crate::egglog) enum Transfer {
    Scalar(BindingRef, Type),
    Array(ArrayTransfer),
    Rectangle(FlatLayout<(BindingRef, u32)>),
}

impl Transfer {
    pub(in crate::egglog) fn read(
        &self,
        builder: &mut FuncBuilder,
        layouts: &mut crate::LookupMap<ValueRef, FlatLayout>,
    ) -> Result<ValueRef, OptimizeError> {
        match self {
            Self::Scalar(binding, ty) => {
                let reader = ArrayPlace::Value(view(builder, *binding, ty, literal(1))?);
                reader.read(builder, literal(0), ty)
            }
            Self::Array(transfer) => transfer.input(builder),
            Self::Rectangle(layout) => {
                let (shape, rank) = layout.extents;
                let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                let reader = ArrayPlace::Value(view(builder, shape, &uint, literal(rank))?);
                let mut length = literal(1);
                let mut axes = Vec::with_capacity(rank as usize);
                for axis in 0..rank {
                    let extent = reader.read(builder, literal(axis), &uint)?;
                    length = scan_binary(builder, BinaryOperator::Multiply, length, extent, &uint)?;
                    axes.push(extent);
                }
                let value = view(builder, layout.binding, &layout.logical_element, length)?;
                layouts.insert(value, layout.with_extents(axes));
                Ok(value)
            }
        }
    }
}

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
    partials: &[PartialReduction],
) -> Result<(EntryPoint, DispatchSize), OptimizeError> {
    let ("Launch1D", [_, width, mode]) = src.app(launch)? else {
        return Err(invalid("producer launch"));
    };
    let width = src.u32(*width)?;
    let traversal = match src.app(*mode)? {
        ("RectangularMap", []) => Traversal::RectangularMap(width),
        ("SerialRange", []) => Traversal::SerialRange,
        ("WorkgroupFold", []) => Traversal::WorkgroupFold(width),
        _ => return Err(invalid("producer traversal")),
    };
    let selected = member_ids(src, events)?;
    let schedule: Vec<_> =
        src.schedule(region)?.events.iter().copied().filter(|event| selected.contains(&event.id)).collect();
    if schedule.len() != selected.len() {
        return Err(invalid("scheduled producer dispatch members"));
    }
    let mut exported = Vec::new();
    let mut scalars = crate::LookupMap::default();
    for &export in src.set(exports)? {
        let id = match src.app(export)? {
            ("FlatDispatchValue", [id]) => *id,
            (kind @ ("ScalarDispatchValue" | "ReadbackDispatchValue"), [id, ty]) => {
                let ty = src.ty(*ty)?;
                let binding = match (kind, arrays.outputs.get(id)) {
                    ("ScalarDispatchValue", Some(&binding)) => binding,
                    _ => arrays.scratch_binding(&ty, ScalarExpr::U32(1))?,
                };
                if kind == "ReadbackDispatchValue" {
                    let ty = scalar_type(&ty)?;
                    let source = ScalarSource::Binding {
                        set: binding.set,
                        binding: binding.binding,
                    };
                    let value = ScalarExpr::Read {
                        source,
                        offset: 0,
                        ty,
                    };
                    arrays.prefix_scalar_reads.insert(*id, (value, ty));
                }
                scalars.insert(*id, (binding, ty));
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
    let (locals, accesses) = bind_inputs(src, &mut builder, &arrays.inputs, params, region)?;
    bind_partials(&mut builder, arrays, partials)?;
    let (values, produced_layouts) = arrays.in_shader(|arrays| {
        let values =
            lower_dispatch_members(src, &mut builder, locals, arrays, &schedule, &exported, traversal);
        (values, std::mem::take(&mut arrays.flat_layouts))
    });
    let values = values?;
    arrays.partial_reduction_inputs.clear();
    for event in &schedule {
        arrays.prefix_results.insert(event.id, None);
    }
    let mut layout_extent = None;
    for (id, value) in exported.into_iter().zip(values) {
        let transfer = if let Some((binding, ty)) = scalars.remove(&id) {
            let writer = ArrayPlace::Value(view(&mut builder, binding, &ty, literal(1))?);
            let slot = writer.at(&mut builder, literal(0), &ty)?;
            if matches!(traversal, Traversal::WorkgroupFold(_)) {
                write_from_leader(&mut builder, slot, value)?;
            } else {
                store(&mut builder, slot, value)?;
            }
            Transfer::Scalar(binding, ty)
        } else {
            let layout =
                produced_layouts.get(&value).ok_or_else(|| invalid("producer's rectangular layout"))?;
            layout_extent = Some(layout.count.clone());
            transfer_rectangle(&mut builder, arrays, layout)?
        };
        let value = transfer.read(consumer, &mut arrays.flat_layouts)?;
        arrays.prefix_results.insert(id, Some(value));
        arrays.transfers.insert(id, transfer);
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
    let entry = finish(
        format!("{name}_{}_produce", entry_id.0),
        entry_id,
        width,
        builder,
        accesses,
        arrays,
    )?;
    Ok((entry, dispatch))
}

fn transfer_rectangle(
    producer: &mut FuncBuilder,
    arrays: &mut Arrays,
    layout: &FlatLayout,
) -> Result<Transfer, OptimizeError> {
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
    Ok(Transfer::Rectangle(layout.with_extents((shape, rank))))
}

fn literal(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}
