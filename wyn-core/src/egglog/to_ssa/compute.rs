//! Emit compute entries and publish their storage and source result bindings.
use super::graphics::{bind_inputs, input};
use super::values::{
    array_length, guard_if, invocation_value, lower_region_with_arrays, project_field, scan_binary,
    serial_range, store, ArrayPlace, Destination,
};
use crate::ast::Span;
use crate::egglog::collections::collection_element;
use crate::egglog::destinations::Traversal;
use crate::egglog::extract::{invalid, Decode, LengthPublication};
use crate::egglog::OptimizeError;
use crate::flow::ExecutionModel;
use crate::host::{
    Access, ComputePipeline, ComputeStage, DispatchSize, Expr, ModuleInterface, Pipeline, ResultKind,
    ResultShape, SourceResultBinding,
};
use crate::host::{ScalarExpr, ScalarSource, ScalarTask, ScalarType};
use crate::interface::publish::{
    reconcile_storage_binding_access, EntryOutput, EntryPoint, ModuleInterfacePublish, OutputHost,
};
use crate::interface::results::result_layout_with_storage;
use crate::interface::{BindingExposure, EntryOutputKind};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::storage_value_type;
use crate::ssa::types::{ConstantValue, EntryPoint as ShaderEntry, InstKind, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, EntryId, LookupMap, LookupSet, ResourceAccess};
use egglog_engine::TermId;
use memory::{bytes, view, Arrays, LoopUpload};
use std::num::NonZeroU32;
use wyn_base::IdSource;

mod branch;
mod dispatch;
mod filter;
pub(super) mod memory;
mod packed;
mod producer;
mod repeated;
pub(super) mod reduction;
pub(super) mod scalar;
pub(super) mod scan;

fn extent_expr(count: ScalarExpr) -> Expr {
    match count {
        ScalarExpr::I32(count) => Expr::Integer(i64::from(count)),
        ScalarExpr::U32(count) => Expr::Integer(i64::from(count)),
        _ => Expr::Scalar(count),
    }
}

fn upload_scalar(
    src: &Decode<'_>,
    plan: TermId,
    stage: &str,
    arrays: &mut Arrays,
    builder: &mut FuncBuilder,
    module: &mut ModuleInterface,
) -> Result<ValueRef, OptimizeError> {
    let ("UploadScalar", [region, element]) = src.app(plan)? else {
        return Err(invalid("host scalar transfer"));
    };
    let value = scalar::lower(src, *region, arrays)?;
    let (members, _, _) = src.region_parts(*region)?;
    for &member in members {
        let ("Eval", [id, ..]) = src.app(member)? else {
            return Err(invalid("host transfer evaluation"));
        };
        arrays.prefix_results.insert(*id, None);
    }
    let element = src.ty(*element)?;
    let ty = memory::scalar_type(&element)?;
    let binding = arrays.scratch_binding(&element, ScalarExpr::U32(1))?;
    let output = view(builder, binding, &element, ValueRef::Const(ConstantValue::U32(1)))?;
    let local =
        ArrayPlace::Value(output).read(builder, ValueRef::Const(ConstantValue::U32(0)), &element)?;
    module.scalar_tasks.push(ScalarTask {
        stage: stage.into(),
        destination: ScalarSource::Binding {
            set: binding.set,
            binding: binding.binding,
        },
        offset: 0,
        ty,
        value,
        replaces_dispatch: false,
    });
    Ok(local)
}

pub(super) fn lower(
    src: &Decode<'_>,
    entry: TermId,
    name: &str,
    owner: &str,
    inputs: TermId,
    outputs: TermId,
    expr: TermId,
    ids: &mut IdSource<EntryId>,
    module: &mut ModuleInterface,
    next: &mut u32,
    draw_lengths: &mut LookupMap<BindingRef, (usize, Expr)>,
) -> Result<Vec<ShaderEntry>, OptimizeError> {
    let launch = src.launch(name)?;
    let mut traversal = launch.traversal;
    let shader_name = match traversal {
        Traversal::StagedFold(_) => format!("{name}_combine"),
        Traversal::StagedScan(_) => format!("{name}_offsets"),
        _ => format!("{name}_compute"),
    };
    let parallel = matches!(
        launch.traversal,
        Traversal::GridStride(_) | Traversal::RectangularMap(_)
    );
    if launch.grid.is_some()
        && !matches!(
            traversal,
            Traversal::StagedFold(_) | Traversal::StagedScan(_) | Traversal::GridStride(_)
        )
    {
        return Err(OptimizeError::Unsupported(
            "authored grid for this compute traversal",
        ));
    }
    let mut local_size = (launch.width, 1, 1);
    let mut dispatch = DispatchSize::Fixed {
        x: launch.groups,
        y: 1,
        z: 1,
        explicit: true,
    };
    let inputs = src.vector(inputs)?.iter().map(|t| input(src, *t)).collect::<Result<Vec<_>, _>>()?;
    let (params, body) = src.function_body(expr)?;
    let mut builder = FuncBuilder::new(inputs.iter().map(|i| i.ty.clone()).collect(), types::unit());
    builder.track_buffer_accesses();
    let (mut locals, mut accesses) = bind_inputs(src, &mut builder, &inputs, &params, body)?;
    let (_, _, ret) = src.region_parts(body)?;
    let mut arrays = Arrays {
        inputs,
        parameters: params.iter().enumerate().map(|(index, (symbol, _))| (*symbol, index)).collect(),
        outputs: Default::default(),
        output_types: LookupMap::default(),
        grid: launch.grid,
        scratch: vec![],
        next: *next,
        prefix_results: LookupMap::default(),
        dispatch_output: None,
        prefix_scalar_reads: LookupMap::default(),
        fold_input: None,
        partial_reduction_inputs: LookupMap::default(),
        reduction_map: None,
        skipped_reduction_map: None,
        loop_uploads: LookupMap::default(),
        map_uploads: LookupMap::default(),
        scan_phase: None,
        scan_map: None,
        flat_layouts: LookupMap::default(),
    };
    if let Traversal::RangeScatter { map, .. } = traversal {
        let schedule = src.schedule(body)?;
        let mut extent = None;
        for event in &schedule.events {
            if src.event_number(event.id)? == map {
                let [range] = src.vector(event.args)? else {
                    return Err(invalid("planned scatter range"));
                };
                extent = src.planned_length(*range);
                break;
            }
        }
        let extent = extent.ok_or_else(|| invalid("planned scatter extent"))?;
        let count = arrays.planned_extent(src, extent)?.ok_or_else(|| invalid("host scatter extent"))?;
        dispatch = DispatchSize::linear(extent_expr(count), launch.width)
            .map_err(|error| OptimizeError::Output(error.to_string()))?;
    }
    if let Traversal::RowCollectives(plan) = traversal {
        let Some(rows) = arrays.input_length(plan.source)? else {
            return Err(invalid("workgroup row count"));
        };
        let groups = reduction::chunk_count(&rows, plan.rows_per_group, 0, plan.limit);
        dispatch = reduction::grid_dispatch(None, rows, groups);
    }
    let mut slots = Vec::new();
    let fields = src.vector(outputs)?;
    for (i, &slot) in fields.iter().enumerate() {
        let ("StorageOutput", [ty, set, binding, aliases]) = src.app(slot)? else {
            return Err(invalid("storage result"));
        };
        let borrowed = src.borrowed_entry_output(name, i)?;
        let binding = if let Some(symbol) = borrowed {
            let Some(input) = arrays.parameters.get(&symbol).and_then(|&index| arrays.inputs.get(index))
            else {
                return Err(invalid("borrowed array input"));
            };
            let Some(binding) = input.storage_binding() else {
                return Err(invalid("borrowed array binding"));
            };
            binding
        } else {
            BindingRef::new(src.u32(*set)?, src.u32(*binding)?)
        };
        let ty = src.ty(*ty)?;
        if let Some(producer) = src.output_producer(entry, i)? {
            if !arrays.outputs.contains_key(&producer) {
                let target = match src.packed_bucket(entry, i) {
                    Some(plan) => packed::producer_binding(src, &mut arrays, plan, binding)?,
                    None => binding,
                };
                arrays.outputs.insert(producer, target);
                arrays.output_types.insert(producer, ty.clone());
            }
        }
        slots.push((ty, binding, *aliases, borrowed.is_some()));
    }
    let mut prefix = Vec::new();
    let mut joined_bindings = LookupSet::default();
    let mut bindings = branch::Bindings::default();
    let generated = dispatch::plan(src, name)?;
    let mut single_publisher = None;
    if let Traversal::StagedScan(width) = traversal {
        let Some(generated) = generated else {
            return Err(invalid("generated scan dispatches"));
        };
        let plan = scan::prepare(
            src,
            name,
            body,
            &params,
            &mut builder,
            &mut arrays,
            module,
            ids,
            width,
            &generated.steps,
            generated.length,
        )?;
        if let Some(input) = plan.input {
            accesses.remove(&input);
        }
        for (binding, access) in plan.accesses {
            accesses.insert(binding, access);
        }
        prefix.extend(plan.stages);
        dispatch = plan.dispatch;
    } else if let Some(generated) = generated {
        let output = |slot: usize| slots.get(slot).map(|slot| slot.1);
        let mut steps = generated.steps;
        steps.reverse();
        while let Some(step) = steps.pop() {
            let phase = match step {
                dispatch::Step::Compact { event, extent, width } => filter::compact(
                    src,
                    name,
                    body,
                    &params,
                    &mut builder,
                    &mut arrays,
                    ids.next_id(),
                    event,
                    extent,
                    width,
                    generated.length,
                )?,
                dispatch::Step::Produce {
                    events,
                    exports,
                    launch,
                    extent,
                } => producer::prepare(
                    src,
                    name,
                    body,
                    &params,
                    &mut builder,
                    &mut arrays,
                    ids.next_id(),
                    events,
                    exports,
                    launch,
                    extent,
                )?,
                dispatch::Step::Region(plan) => bindings.region(
                    src, plan, name, &params, &mut arrays, ids.next_id(), prefix.len(), output,
                )?,
                dispatch::Step::Repeat(plan) => {
                    let completion = repeated::emit(
                        src, plan, name, &params, &mut arrays, &mut bindings, module, ids, &mut prefix,
                    )?;
                    for &step in src.vector(completion)?.iter().rev() {
                        steps.push(dispatch::decode_step(src, step)?);
                    }
                    continue;
                }
                dispatch::Step::CopyBuffer(plan) => {
                    let (width, copy) = bindings.copy(src, plan, &locals, &mut builder, &mut arrays, output)?;
                    local_size = (width, 1, 1);
                    dispatch = copy;
                    continue;
                }
                dispatch::Step::PublishBuffer(plan) => {
                    bindings.publish(src, plan, &locals, &mut builder, &mut arrays)?;
                    continue;
                }
                dispatch::Step::SelectBuffer(plan) => {
                    let (binding, join) = bindings.join(
                        src, plan, &locals, &mut builder, &mut arrays, module.pipelines.len(), output,
                    )?;
                    joined_bindings.insert(binding);
                    module.buffer_joins.push(join);
                    continue;
                }
                dispatch::Step::Body(launch) => {
                    let ("Launch1D", [groups, width, mode]) = src.app(launch)? else {
                        return Err(invalid("dispatch body launch"));
                    };
                    if !matches!(src.app(*mode)?, ("SerialRange", [])) {
                        return Err(invalid("dispatch body traversal"));
                    }
                    traversal = Traversal::SerialRange;
                    local_size = (src.u32(*width)?, 1, 1);
                    dispatch = DispatchSize::Fixed { x: src.u32(*groups)?, y: 1, z: 1, explicit: true };
                    continue;
                }
                dispatch::Step::Fold(width) => {
                    traversal = Traversal::StagedFold(width);
                    continue;
                }
                dispatch::Step::Continue { width, maps, extents } => {
                    let mut domains = src.set(extents)?.iter().map(|&extent| {
                        arrays.planned_extent(src, extent)?.ok_or_else(|| invalid("continuation extent"))
                    });
                    let count = domains.try_fold(ScalarExpr::U32(1), |count, domain| {
                        Ok::<_, OptimizeError>(ScalarExpr::Apply {
                            op: "max".into(),
                            ty: ScalarType::U32,
                            args: vec![count, domain?],
                        })
                    })?;
                    dispatch = reduction::grid_dispatch(
                        None,
                        count.clone(),
                        reduction::grid_count(None, &count, width),
                    );
                    traversal = Traversal::GridStride(width);
                    local_size = (width, 1, 1);
                    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                    let id = invocation_value(
                        &mut builder,
                        crate::builtins::catalog().known().thread_id,
                        &uint,
                    )?;
                    single_publisher = Some(scan_binary(
                        &mut builder,
                        crate::op::BinaryOperator::Equal,
                        id,
                        ValueRef::Const(ConstantValue::U32(0)),
                        &types::bool_type(),
                    )?);
                    let mut direct_outputs = LookupMap::default();
                    for &map in src.set(maps)? {
                        let ("Eval", [id, ..]) = src.app(map)? else {
                            return Err(invalid("dispatch continuation map"));
                        };
                        let target = arrays.outputs.get(id).copied()
                            .ok_or_else(|| invalid("dispatch continuation output"))?;
                        direct_outputs.insert(*id, target);
                    }
                    arrays.outputs = direct_outputs;
                    continue;
                }
                _ => return Err(invalid("compute dispatch step")),
            };
            prefix.push(phase);
        }
    }
    if let Traversal::StagedFold(width) = traversal {
        let phase = reduction::chunks(
            src,
            name,
            body,
            &params,
            &mut builder,
            &locals,
            &mut arrays,
            module,
            ids.next_id(),
            width,
        )?;
        accesses.remove(&phase.source_binding);
        for binding in phase.partials {
            accesses.insert(binding, ResourceAccess::Read);
        }
        traversal = Traversal::WorkgroupFold(width);
        local_size = (width, 1, 1);
        prefix.push((phase.entry, phase.dispatch));
    }
    let lengths = src.kernel_input_lengths(name)?;
    if !lengths.is_empty() {
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let count = u32::try_from(lengths.len()).map_err(|_| invalid("kernel length count"))?;
        let binding = arrays.scratch_binding(&uint, ScalarExpr::U32(count))?;
        let metadata = view(&mut builder, binding, &uint, ValueRef::Const(ConstantValue::U32(count)))?;
        let launch_input = src.kernel_length_input(name)?;
        for (word, symbol) in (0u32..).zip(lengths) {
            let Some(input) = arrays.parameters.get(&symbol).and_then(|&index| arrays.inputs.get(index)) else {
                return Err(invalid("kernel length parameter"));
            };
            let value = memory::input_length_expr(input)?;
            if launch_input == Some(symbol) && matches!(traversal, Traversal::WorkgroupFilter(_)) {
                // Filter tiles share one workgroup and publish the survivor count independently.
                dispatch = reduction::grid_dispatch(arrays.grid, value.clone(), ScalarExpr::U32(launch.groups));
            }
            let input_binding = input.storage_binding().ok_or_else(|| invalid("kernel length binding"))?;
            let element = input.ty.elem_type().cloned().ok_or_else(|| invalid("kernel length element"))?;
            let index = ValueRef::Const(ConstantValue::U32(word));
            let length = ArrayPlace::Value(metadata).read(&mut builder, index, &uint)?;
            let bounded = view(&mut builder, input_binding, &element, length)?;
            locals.insert(symbol, bounded);
            module.scalar_tasks.push(ScalarTask {
                stage: shader_name.clone(),
                destination: ScalarSource::Binding {
                    set: binding.set,
                    binding: binding.binding,
                },
                offset: word.checked_mul(4).ok_or_else(|| invalid("kernel length offset"))?,
                ty: ScalarType::U32,
                value,
                replaces_dispatch: false,
            });
        }
    }
    for &(event, upload) in src.host_loop_uploads(body) {
        let (kind, [transfer]) = src.app(upload)? else {
            return Err(invalid("host loop upload"));
        };
        let value = upload_scalar(src, *transfer, &shader_name, &mut arrays, &mut builder, module)?;
        let upload = match kind {
            "UploadCount" => LoopUpload::Count(value),
            "UploadLoopResult" => LoopUpload::Result(value),
            _ => return Err(invalid("host loop upload kind")),
        };
        arrays.loop_uploads.insert(event, upload);
    }
    for &(event, expression, transfer) in src.host_map_uploads(body) {
        let value = upload_scalar(src, transfer, &shader_name, &mut arrays, &mut builder, module)?;
        arrays.map_uploads.entry(event).or_default().insert(expression, value);
    }
    let mut actual = None;
    if let ([(_, binding, _, _)], ("Result", [event, _])) = (slots.as_slice(), src.app(ret)?) {
        if let Some([cond, yes, no]) = src.conditional_map_inputs(*event)?.filter(|_| !arrays.prefix_results.contains_key(event)) {
            let get = |id| locals.get(&id).copied().ok_or_else(|| invalid("conditional map input"));
            let yes = array_length(&mut builder, get(yes)?)?;
            let no = array_length(&mut builder, get(no)?)?;
            let uint = Type::Constructed(TypeName::UInt(32), vec![]);
            let size = builder.push_inst(InstKind::select(no, yes, get(cond)?), uint)?.into();
            let (ty, _, _, _) = &slots[0];
            let element = collection_element(types::strip_existentials(ty))
                .ok_or_else(|| invalid("conditional map element"))?;
            let dest = view(&mut builder, *binding, &element, size)?;
            actual = Some(dest);
        }
    }
    let host_result =
        if src.executes_on_host(name)? { Some(scalar::lower(src, body, &arrays)?) } else { None };
    let result = lower_region_with_arrays(
        src,
        body,
        &mut builder,
        locals,
        actual.map_or(Destination::Virtual, Destination::Buffer),
        Some(traversal),
        &mut arrays,
    )?
    .or(actual);
    let index = module.pipelines.len();
    let mut outputs = Vec::new();
    let n = slots.len();
    for (i, (ty, binding, aliases, borrowed)) in slots.into_iter().enumerate() {
        let aggregate = result.ok_or_else(|| invalid("compute return value"))?;
        let producer = src.output_producer(entry, i)?;
        // Preserve the planned handoff's view and shape when the result is a product.
        let transferred = producer.and_then(|site| arrays.prefix_results.get(&site).copied().flatten());
        let value = if let Some(value) = transferred {
            value
        } else if n == 1 {
            aggregate
        } else {
            let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), types) =
                builder.func().value_ref_type(aggregate)
            else {
                return Err(invalid("entry result product"));
            };
            let ty = types.get(i).ok_or_else(|| invalid("result field"))?.clone();
            project_field(&mut builder, aggregate, i as u32, &ty)?
        };
        let physical = builder.func().value_ref_type(value);
        let element = physical.elem_type().filter(|_| physical.array_variant().is_some()).or_else(|| {
            types::as_soa_tuple(&physical)?;
            types::strip_existentials(&ty).elem_type()
        });
        let flat_layout = arrays.flat_layouts.get(&value).cloned();
        let mut packed_type = None;
        let (count, length, shape) = if let Some(plan) = src.packed_bucket(entry, i) {
            let (ty, live, length, shape) =
                packed::publish(src, &mut arrays, &mut builder, plan, value, binding)?;
            packed_type = Some(ty);
            (live, length, shape)
        } else if let Some(element) = element {
            let source = if borrowed { Some(binding) } else { types::array_view_buffer(&physical) };
            let extent = match bindings.capacity(binding) {
                Some(capacity) => capacity,
                None => src.published_capacity(entry, i)?,
            };
            let count = if matches!(src.app(extent)?, ("LayoutExtent", [])) {
                flat_layout.as_ref().ok_or_else(|| invalid("planned layout capacity"))?.count.clone()
            } else {
                arrays.planned_extent(src, extent)?.ok_or_else(|| invalid("planned output extent"))?
            };
            let len = array_length(&mut builder, value)?;
            if parallel {
                if source != Some(binding) || n != 1 {
                    return Err(invalid("parallel result written directly into its storage"));
                }
                dispatch = if let Some((x, y, z)) = launch.grid {
                    DispatchSize::Fixed {
                        x,
                        y,
                        z,
                        explicit: true,
                    }
                } else {
                    DispatchSize::linear(extent_expr(count.clone()), launch.width)
                        .map_err(|error| OptimizeError::Output(error.to_string()))?
                };
            }
            if !borrowed && source != Some(binding) {
                let dest = view(&mut builder, binding, element, len)?;
                let copy = |builder: &mut FuncBuilder| {
                    serial_range(builder, len, |b, idx| {
                        let item = ArrayPlace::Value(value).read(b, idx, element)?;
                        let place = ArrayPlace::Value(dest).at(b, idx, element)?;
                        store(b, place, item)
                    })
                };
                if let Some(leader) = single_publisher {
                    guard_if(&mut builder, leader, copy)?;
                } else if matches!(
                    traversal,
                    Traversal::WorkgroupFold(_) | Traversal::WorkgroupFilter(_)
                ) {
                    let leader = reduction::leader(&mut builder)?;
                    guard_if(&mut builder, leader, copy)?;
                } else {
                    copy(&mut builder)?;
                }
            }
            // A parallel result can be bound by a downstream stage even when its live length is zero.
            // Reserve one physical element, while publishing the actual domain separately.
            let capacity = if parallel && !borrowed {
                match count {
                    ScalarExpr::U32(n) => ScalarExpr::U32(n.max(1)),
                    count => ScalarExpr::Apply {
                        op: "max".into(),
                        ty: crate::host::ScalarType::U32,
                        args: vec![count, ScalarExpr::U32(1)],
                    },
                }
            } else {
                count
            };
            let length = bytes(capacity, element)?;
            let live = match src.published_length(entry, i)? {
                LengthPublication::Host(extent) => {
                    arrays.planned_extent(src, extent)?.ok_or_else(|| invalid("host output extent plan"))?
                }
                LengthPublication::Layout => {
                    flat_layout.as_ref().ok_or_else(|| invalid("planned layout length"))?.count.clone()
                }
                LengthPublication::Device if parallel => {
                    return Err(invalid("host extent for a distributed result"));
                }
                LengthPublication::Device => arrays.publish_length(&mut builder, len, launch.width > 1)?,
            };
            let shape = ResultShape::Rectangular(match &flat_layout {
                Some(layout) => layout.host_extents.iter().cloned().map(extent_expr).collect(),
                None => vec![extent_expr(live.clone())],
            });
            (live, length, shape)
        } else {
            if let Some(value) = host_result.clone() {
                let ty = memory::scalar_type(&physical)?;
                module.scalar_tasks.push(crate::host::ScalarTask {
                    stage: shader_name.clone(),
                    destination: crate::host::ScalarSource::Binding {
                        set: binding.set,
                        binding: binding.binding,
                    },
                    offset: 0,
                    ty,
                    value,
                    replaces_dispatch: true,
                });
            }
            let one = ValueRef::Const(ConstantValue::U32(1));
            let dest = view(&mut builder, binding, &physical, one)?;
            let place = ArrayPlace::Value(dest).at(
                &mut builder,
                ValueRef::Const(ConstantValue::U32(0)),
                &physical,
            )?;
            if let Some(leader) = single_publisher {
                guard_if(&mut builder, leader, |builder| store(builder, place, value))?;
            } else if matches!(
                traversal,
                Traversal::WorkgroupFold(_) | Traversal::WorkgroupFilter(_)
            ) {
                reduction::write_from_leader(&mut builder, place, value)?;
            } else {
                store(&mut builder, place, value)?;
            }
            (
                ScalarExpr::I32(1),
                bytes(ScalarExpr::I32(1), &physical)?,
                ResultShape::default(),
            )
        };
        let slice_type = if let Some(producer) = producer {
            src.slice_output_type(producer)?
        } else {
            None
        };
        let (layout_ty, storage_ty) = if let Some(ty) = packed_type {
            (ty.clone(), ty)
        } else if let Some(ty) = slice_type {
            let element = collection_element(&ty).ok_or_else(|| invalid("slice output row"))?;
            let size = ty.array_size().cloned().ok_or_else(|| invalid("slice output capacity type"))?;
            let storage =
                types::view_array_with_size(&storage_value_type(&element), size, types::buffer_tag(binding));
            (ty, storage)
        } else if let Some(layout) = flat_layout {
            let size = Type::Constructed(TypeName::SizePlaceholder, vec![]);
            let region = types::buffer_tag(binding);
            (
                types::view_array_with_size(&layout.logical_element, size.clone(), region.clone()),
                types::view_array_with_size(&storage_value_type(&layout.logical_element), size, region),
            )
        } else if let Some(element) = element.filter(|element| element.is_array()) {
            let ty = types::strip_existentials(&ty);
            let size = ty
                .array_size()
                .cloned()
                .unwrap_or_else(|| Type::Constructed(TypeName::SizePlaceholder, vec![]));
            let logical_row = collection_element(ty).ok_or_else(|| invalid("logical storage row"))?;
            (
                types::make_array1(
                    logical_row,
                    types::array_variant_composite(),
                    size.clone(),
                    types::no_buffer(),
                ),
                types::view_array_with_size(&storage_value_type(element), size, types::buffer_tag(binding)),
            )
        } else {
            (ty.clone(), storage_value_type(types::strip_existentials(&ty)))
        };
        if src.draws_use_output_length(name, i)? {
            draw_lengths.insert(binding, (index, extent_expr(count.clone())));
        }
        if !borrowed {
            outputs.push(EntryOutput {
                ty: storage_ty.clone(),
                kind: EntryOutputKind::Storage {
                    exposure: BindingExposure::Host(binding),
                },
                host: OutputHost {
                    length: Some(length),
                    elements: Some((index, extent_expr(count))),
                    target: None,
                },
            });
            if bindings.capacity(binding).is_none() && !joined_bindings.contains(&binding) {
                accesses.insert(binding, ResourceAccess::Write);
            }
        }
        for &alias in src.vector(aliases)? {
            let ("SourceField", [ordinal, label, kind]) = src.app(alias)? else {
                return Err(invalid("source result"));
            };
            let kind = match src.text(*kind)? {
                "tuple" => ResultKind::TupleField,
                "record" => ResultKind::RecordField,
                "value" => ResultKind::Value,
                _ => return Err(invalid("source result kind")),
            };
            module.source_results.push(SourceResultBinding {
                entry: owner.into(),
                name: src.text(*label)?.into(),
                kind,
                layout: result_layout_with_storage(&layout_ty, &storage_ty),
                shape: shape.clone(),
                result: src.usize(*ordinal)?,
                pipeline_index: index,
                set: binding.set,
                binding: binding.binding,
            });
        }
    }
    builder.terminate(Terminator::Return(None))?;
    for scratch in &arrays.scratch {
        if prefix.is_empty() {
            accesses.insert(scratch.binding, ResourceAccess::ReadWrite);
        }
    }
    // A result can also feed a later calculation in this invocation. Its descriptor
    // must allow the loads, even when the source declaration only exposes an output.
    for (binding, access) in builder.take_buffer_accesses() {
        accesses.entry(binding).and_modify(|old| *old = old.merge(access)).or_insert(access);
    }
    *next = arrays.next;
    let entry = EntryPoint {
        id: ids.next_id(),
        name: shader_name.clone(),
        execution_model: ExecutionModel::Compute { local_size },
        body: builder.finish()?,
        parameter_inputs: (0..arrays.inputs.len()).map(|i| vec![i]).collect(),
        inputs: arrays.inputs,
        outputs,
        storage_bindings: arrays.scratch,
        stage_descriptor_storage_accesses: accesses.clone(),
        pipeline_storage_accesses: accesses,
        span: Span::generated(),
    };
    let mut stages = Vec::new();
    let mut entries = Vec::new();
    for (mut phase_entry, dispatch_size) in prefix {
        phase_entry.outputs.extend(
            entry
                .outputs
                .iter()
                .filter(|out| {
                    let EntryOutputKind::Storage {
                        exposure: BindingExposure::Host(binding),
                    } = out.kind
                    else {
                        return false;
                    };
                    phase_entry
                        .stage_descriptor_storage_accesses
                        .get(&binding)
                        .is_some_and(|access| *access == ResourceAccess::Write)
                })
                .cloned(),
        );
        let entry = phase_entry;
        let ExecutionModel::Compute { local_size } = entry.execution_model else {
            return Err(invalid("compute prefix model"));
        };
        stages.push(ComputeStage {
            entry_point: entry.name.clone(),
            owner: owner.into(),
            workgroup_size: local_size,
            dispatch_size,
            dependencies: entries.len().checked_sub(1).map(|prior| (index, prior)).into_iter().collect(),
            uses: Default::default(),
        });
        entries.push(entry);
    }
    stages.push(ComputeStage {
        entry_point: shader_name,
        owner: owner.into(),
        workgroup_size: local_size,
        dispatch_size: dispatch,
        dependencies: entries.len().checked_sub(1).map(|prior| (index, prior)).into_iter().collect(),
        uses: Default::default(),
    });
    entries.push(entry);
    module.pipelines.push(Pipeline::Compute(ComputePipeline {
        stages,
        bindings: vec![],
        default_total_threads: NonZeroU32::new(
            launch.grid.map_or(launch.groups, |(x, y, z)| x * y * z) * launch.width,
        ),
    }));
    let mut associations = vec![vec![]; index];
    associations.push(entries.iter().map(|entry| entry.id).collect());
    let refs = entries.iter().collect::<Vec<_>>();
    module
        .publish_implicit_bindings(&refs, &associations, |_| owner)
        .map_err(|e| OptimizeError::Output(e.to_string()))?;
    let Pipeline::Compute(pipeline) = &mut module.pipelines[index] else {
        return Err(invalid("compute pipeline"));
    };
    for (stage, entry) in pipeline.stages.iter_mut().zip(&entries) {
        for (i, b) in pipeline.bindings.iter().enumerate() {
            if let Some((set, slot)) = b.slot() {
                if let Some(access) =
                    entry.stage_descriptor_storage_accesses.get(&BindingRef::new(set, slot))
                {
                    stage.uses.record(
                        i,
                        match access {
                            ResourceAccess::Read => Access::ReadOnly,
                            ResourceAccess::Write => Access::WriteOnly,
                            ResourceAccess::ReadWrite => Access::ReadWrite,
                        },
                    );
                }
            } else {
                stage.uses.record(i, Access::ReadOnly);
            }
        }
    }
    reconcile_storage_binding_access(&mut pipeline.bindings, pipeline.stages.iter().map(|s| &s.uses));
    Ok(entries.into_iter().map(EntryPoint::into_shader).collect())
}
