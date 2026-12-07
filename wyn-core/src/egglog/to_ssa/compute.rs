//! Emit compute entries and publish their storage and source result bindings.
use super::graphics::{bind_inputs, input};
use super::values::{
    array_length, guard_if, invocation_value, lower_bound_region, project_field, scan_binary, serial_range,
    store, ArrayPlace, Destination,
};
use crate::ast::Span;
use crate::egglog::collections::collection_element;
use crate::egglog::destinations::{Launch, Traversal};
use crate::egglog::extract::{invalid, Decode, LengthPublication};
use crate::egglog::OptimizeError;
use crate::flow::ExecutionModel;
use crate::host::{
    Access, ComputePipeline, ComputeStage, DispatchBranch, DispatchSize, Expr, ModuleInterface, Pipeline,
    ResultKind, ResultShape, SourceResultBinding,
};
use crate::host::{ScalarExpr, ScalarSource, ScalarTask, ScalarType};
use crate::interface::publish::{
    reconcile_storage_binding_access, EntryOutput, EntryPoint, ModuleInterfacePublish, OutputHost,
};
use crate::interface::results::{result_layout, result_layout_with_storage};
use crate::interface::{BindingExposure, EntryOutputKind};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::{storage_elem_stride, storage_value_type};
use crate::ssa::types::{ConstantValue, EntryPoint as ShaderEntry, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, EntryId, LookupMap, LookupSet, ResourceAccess};
use egglog_engine::TermId;
use memory::{bytes, view, Arrays, LoopUpload};
use std::num::NonZeroU32;
use wyn_base::IdSource;

mod dispatch;
mod filter;
pub(super) mod memory;
mod region;
pub(in crate::egglog) use region::emit_extent;
mod accumulators;
mod producer;
pub(super) mod reduction;
mod repeated;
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

pub(super) fn single_body_launch(src: &Decode<'_>, name: &str) -> Result<Launch, OptimizeError> {
    let plan = dispatch::plan(src, name)?;
    let [dispatch::Step::Body(body)] = plan.steps.as_slice() else {
        return Err(invalid("scalar or unit dispatch body"));
    };
    src.launch(name, *body)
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
    let plan = dispatch::plan(src, name)?;
    let root = src.launch(name, plan.launch)?;
    let default_total_threads =
        NonZeroU32::new(root.grid.map_or(root.groups, |(x, y, z)| x * y * z) * root.width);
    let terminal = plan.steps.last().copied().ok_or_else(|| invalid("empty compute dispatch plan"))?;
    let terminal = match terminal {
        dispatch::Step::Prefix { apply, .. } => dispatch::decode_step(src, apply)?,
        step => step,
    };
    let has_tail = matches!(
        terminal,
        dispatch::Step::Body(_) | dispatch::Step::Fold { .. } | dispatch::Step::Continue { .. }
    );
    let launch = match terminal {
        dispatch::Step::Body(body) if body != plan.launch => src.launch(name, body)?,
        _ => root,
    };
    let mut traversal = launch.traversal;
    let shader_name = match (terminal, traversal) {
        (dispatch::Step::Fold { .. }, _) | (_, Traversal::StagedFold(_)) => format!("{name}_combine"),
        (_, Traversal::StagedScan(_) | Traversal::AccumulateLanes { .. }) => format!("{name}_offsets"),
        _ => format!("{name}_compute"),
    };
    let parallel = matches!(
        launch.traversal,
        Traversal::InvocationX | Traversal::GridStride(_) | Traversal::RectangularMap(_)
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
    let mut arrays = Arrays {
        input_lengths: None,
        dispatch_bindings: LookupMap::default(),
        inputs,
        parameters: params.iter().enumerate().map(|(index, (symbol, _))| (*symbol, index)).collect(),
        outputs: Default::default(),
        output_types: LookupMap::default(),
        grid: launch.grid,
        scratch: vec![],
        next: *next,
        prefix_results: LookupMap::default(),
        transfers: LookupMap::default(),
        dispatch_output: None,
        prefix_scalar_reads: LookupMap::default(),
        result_exports: None,
        result_extents: Default::default(),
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
    let mut symbols = src.kernel_input_lengths(name)?;
    // Region shaders may size loop carries or branch results from an entry
    // input, even when their expression tree has no direct parameter read.
    if plan.steps.iter().any(|step| matches!(step, dispatch::Step::Repeat(_) | dispatch::Step::Choose(_))) {
        for ((symbol, _), input) in params.iter().zip(&arrays.inputs) {
            if input.storage_binding().is_some()
                && input.ty.is_runtime_sized_array()
                && !symbols.contains(symbol)
            {
                symbols.push(*symbol);
            }
        }
    }
    if !symbols.is_empty() {
        let count = u32::try_from(symbols.len()).map_err(|_| invalid("kernel length count"))?;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let binding = arrays.scratch_binding(&uint, ScalarExpr::U32(count))?;
        let launch_input = src.kernel_length_input(name)?;
        let mut inputs = Vec::with_capacity(symbols.len());
        for symbol in symbols {
            let input = &arrays.inputs[arrays.parameters[&symbol]];
            let value = memory::input_length_expr(input)?;
            if launch_input == Some(symbol)
                && matches!(
                    traversal,
                    Traversal::WorkgroupFilter(_) | Traversal::MaskedLanes { .. }
                )
            {
                dispatch =
                    reduction::grid_dispatch(arrays.grid, value.clone(), ScalarExpr::U32(launch.groups));
            }
            inputs.push((symbol, value));
        }
        arrays.input_lengths = Some(memory::InputLengths { binding, inputs });
        arrays.bind_logical_lengths(&mut builder, &mut locals)?;
    }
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
    let mut exports = Vec::new();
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
            let producer = src.storage_writer(producer);
            if !arrays.outputs.contains_key(&producer) {
                arrays.outputs.insert(producer, binding);
                arrays.output_types.insert(producer, ty.clone());
            }
        }
        if let Some(LengthPublication::AfterReadback(value, _)) = src.published_length(entry, i)? {
            if !exports.contains(&value) {
                exports.push(value);
            }
        }
        slots.push((ty, binding, *aliases, borrowed.is_some()));
    }
    let mut prefix = Vec::new();
    let mut joined_bindings = LookupSet::default();
    let mut bindings = region::Bindings::default();
    let mut single_publisher = None;
    let mut partials = Vec::new();
    let mut published = LookupSet::default();
    if let (
        [dispatch::Step::Prefix { carries, .. }],
        dispatch::Step::Body(_),
        Traversal::AccumulateLanes { plan: states, width },
    ) = (plan.steps.as_slice(), terminal, traversal)
    {
        let group = accumulators::prepare(
            src,
            name,
            body,
            &params,
            states,
            width,
            *carries,
            &mut builder,
            &mut arrays,
            module,
            ids,
            |slot| slots.get(slot).map(|s| s.1),
            &mut bindings.values,
            &mut published,
            None,
        )?;
        prefix.extend(group.stages);
        dispatch = group.dispatch;
    } else if let (
        [dispatch::Step::Prefix { carries, roles, .. }],
        dispatch::Step::Body(_),
        Traversal::StagedScan(width),
    ) = (plan.steps.as_slice(), terminal, traversal)
    {
        let scan = scan::prepare(
            src,
            name,
            body,
            &params,
            &mut builder,
            &mut arrays,
            module,
            ids,
            width,
            *carries,
            *roles,
            plan.length,
            &bindings,
            None,
        )?;
        if let Some(input) = scan.input {
            accesses.remove(&input);
        }
        for (binding, access) in scan.accesses {
            accesses.insert(binding, access);
        }
        prefix.extend(scan.stages);
        dispatch = scan.dispatch;
    } else {
        let output = |slot: usize| slots.get(slot).map(|slot| slot.1);
        let mut control_depth = 0;
        let mut steps = plan.steps;
        steps.reverse();
        while let Some(step) = steps.pop() {
            let phase = match step {
                dispatch::Step::Compact {
                    event,
                    extent,
                    width,
                    data,
                    count,
                } => filter::compact(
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
                    plan.length,
                    data,
                    count,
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
                    &std::mem::take(&mut partials),
                )?,
                dispatch::Step::Empty(plan) => {
                    repeated::emit_setup(src, plan, name, &arrays, ids.next_id())?
                }
                dispatch::Step::Fields(plan) => bindings.fields(
                    src,
                    plan,
                    name,
                    &params,
                    &mut arrays,
                    ids.next_id(),
                    prefix.len(),
                    output,
                )?,
                dispatch::Step::HostFields(plan) => bindings.host_fields(
                    src,
                    plan,
                    name,
                    &mut arrays,
                    module,
                    ids.next_id(),
                    prefix.len(),
                    output,
                )?,
                dispatch::Step::Prefix {
                    carries,
                    roles,
                    apply,
                } => {
                    scan::region(
                        src,
                        apply,
                        name,
                        &params,
                        &mut arrays,
                        &mut bindings,
                        module,
                        ids,
                        carries,
                        roles,
                        &mut prefix,
                        &mut builder,
                        output,
                    )?;
                    continue;
                }
                dispatch::Step::Region(plan) => bindings.region(
                    src,
                    plan,
                    name,
                    &params,
                    &mut arrays,
                    ids.next_id(),
                    prefix.len(),
                    output,
                )?,
                dispatch::Step::Choose(plan) => {
                    control_depth += 1;
                    let ("ChooseDispatch", [inputs, _, allocations, yes, _]) = src.app(plan)? else {
                        return Err(invalid("conditional dispatch"));
                    };
                    let scope = bindings.host_actuals(src, &arrays, *inputs)?;
                    for &allocation in src.vector(*allocations)? {
                        bindings.allocate(src, &mut arrays, allocation, &scope, output)?;
                    }
                    steps.push(dispatch::Step::OtherArm(plan, prefix.len()));
                    for &step in src.vector(*yes)?.iter().rev() {
                        steps.push(dispatch::decode_step(src, step)?);
                    }
                    continue;
                }
                dispatch::Step::OtherArm(plan, start) => {
                    let ("ChooseDispatch", [_, _, _, _, no]) = src.app(plan)? else {
                        return Err(invalid("conditional dispatch"));
                    };
                    steps.push(dispatch::Step::FinishChoice(plan, start, prefix.len()));
                    for &step in src.vector(*no)?.iter().rev() {
                        steps.push(dispatch::decode_step(src, step)?);
                    }
                    continue;
                }
                dispatch::Step::FinishChoice(plan, start, split) => {
                    control_depth -= 1;
                    if start == prefix.len() {
                        continue;
                    }
                    let ("ChooseDispatch", [inputs, condition, allocations, _, _]) = src.app(plan)? else {
                        return Err(invalid("conditional dispatch"));
                    };
                    let scope = bindings.host_actuals(src, &arrays, *inputs)?;
                    let (condition, _) = scalar::planned_extent_value(src, &arrays, &scope, *condition)?
                        .ok_or_else(|| invalid("host branch predicate"))?;
                    let mut outputs = Vec::new();
                    for &allocation in src.vector(*allocations)? {
                        let ("DispatchBuffer", [target, _, _]) = src.app(allocation)? else {
                            return Err(invalid("conditional output"));
                        };
                        let binding = arrays.dispatch_binding(*target)?;
                        outputs.push(ScalarSource::Binding {
                            set: binding.set,
                            binding: binding.binding,
                        });
                    }
                    module.dispatch_branches.push(DispatchBranch {
                        pipeline: module.pipelines.len(),
                        yes: start..split,
                        no: split..prefix.len(),
                        condition,
                        outputs,
                    });
                    continue;
                }
                dispatch::Step::Repeat(plan) => {
                    control_depth += 1;
                    repeated::begin(src, plan, &mut arrays, &mut bindings, prefix.len(), &mut steps)?;
                    continue;
                }
                dispatch::Step::StartBody(plan, setup) => {
                    repeated::start_body(src, plan, setup, prefix.len(), &mut steps)?;
                    continue;
                }
                dispatch::Step::FinishRepeat(plan, setup, body_start) => {
                    control_depth -= 1;
                    repeated::finish_body(
                        src,
                        plan,
                        setup,
                        body_start,
                        prefix.len(),
                        &arrays,
                        &bindings,
                        module,
                        &mut steps,
                    )?;
                    continue;
                }
                dispatch::Step::CopyBuffer(plan) => {
                    let mut copy = FuncBuilder::new(
                        arrays.inputs.iter().map(|input| input.ty.clone()).collect(),
                        types::unit(),
                    );
                    copy.track_buffer_accesses();
                    let (mut inputs, accesses) =
                        bind_inputs(src, &mut copy, &arrays.inputs, &params, body)?;
                    arrays.bind_logical_lengths(&mut copy, &mut inputs)?;
                    let (width, launch) =
                        bindings.copy(src, plan, &inputs, &mut copy, &mut arrays, output)?;
                    let entry = region::finish(
                        format!("{name}_copy_{}", prefix.len()),
                        ids.next_id(),
                        width,
                        copy,
                        accesses,
                        &arrays,
                    )?;
                    (entry, launch)
                }
                dispatch::Step::PublishFields(plan) => {
                    if control_depth == 0 {
                        bindings.publish_fields(src, plan, &locals, &mut builder, &mut arrays)?;
                    }
                    continue;
                }
                dispatch::Step::PublishBuffer(plan) => {
                    // A nested consumer gets its actuals from its own region plan.
                    // Only entry-scope publications bind values in the terminal shader.
                    if control_depth == 0 {
                        bindings.publish(src, plan, &locals, &mut builder, &mut arrays)?;
                    }
                    continue;
                }
                dispatch::Step::SelectBuffer(plan) => {
                    let (binding, join) = bindings.join(
                        src,
                        plan,
                        &locals,
                        &mut builder,
                        &mut arrays,
                        module.pipelines.len(),
                        output,
                    )?;
                    joined_bindings.insert(binding);
                    module.buffer_joins.push(join);
                    continue;
                }
                // The terminal launch was decoded before binding its inputs and dimensions.
                dispatch::Step::Body(_) if steps.is_empty() => continue,
                dispatch::Step::Fold { events, width } => {
                    let id = ids.next_id();
                    let stage_name = if steps.is_empty() {
                        format!("{name}_chunks")
                    } else {
                        format!("{name}_{}_chunks", id.0)
                    };
                    let phase = reduction::chunks(
                        src,
                        name,
                        body,
                        &params,
                        &mut arrays,
                        module,
                        id,
                        width,
                        events,
                        stage_name,
                    )?;
                    if steps.is_empty() {
                        reduction::bind_partials(&mut builder, &mut arrays, &phase.partials)?;
                        accesses.remove(&phase.source_binding);
                        for partial in phase.partials {
                            accesses.insert(partial.binding, ResourceAccess::Read);
                        }
                        traversal = Traversal::WorkgroupFold(width);
                        local_size = (width, 1, 1);
                    } else {
                        partials = phase.partials;
                    }
                    (phase.entry, phase.dispatch)
                }
                dispatch::Step::UploadValue { result, transfer } => {
                    let value =
                        upload_scalar(src, transfer, &shader_name, &mut arrays, &mut builder, module)?;
                    arrays.prefix_results.insert(result, Some(value));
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
                        let target = arrays
                            .outputs
                            .get(id)
                            .copied()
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
    let host_result =
        if src.executes_on_host(name)? { Some(scalar::lower(src, body, &arrays)?) } else { None };
    if !exports.is_empty() {
        arrays.result_exports = Some((body, exports));
    }
    let result = lower_bound_region(
        src,
        body,
        &mut builder,
        locals.clone(),
        Destination::Virtual,
        Some(traversal),
        &mut arrays,
        std::mem::take(&mut bindings.values),
        memory::ExtentBindings::default(),
    )?;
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
        let value = match producer.zip(producer.and_then(|id| src.result_axes(id))) {
            Some((id, shape)) if src.event_has_plan(id, "PackEntryResult")? => super::values::pack_result(
                src,
                &mut arrays,
                &mut builder,
                &locals,
                shape,
                &ty,
                binding,
                value,
            )?,
            _ => value,
        };
        let physical = builder.func().value_ref_type(value);
        let element = physical.elem_type().filter(|_| physical.array_variant().is_some()).or_else(|| {
            types::as_soa_tuple(&physical)?;
            types::strip_existentials(&ty).elem_type()
        });
        let flat_layout = arrays.flat_layouts.get(&value).cloned();
        let inline_rows = flat_layout.as_ref().and_then(|layout| {
            let row = types::strip_existentials(&ty).elem_type()?;
            storage_elem_stride(&storage_value_type(row))?;
            Some((layout, row))
        });
        let (count, length, shape) = if let Some(element) = element {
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
                if let Some((x, y, z)) = launch.grid {
                    dispatch = DispatchSize::Fixed {
                        x,
                        y,
                        z,
                        explicit: true,
                    };
                } else if launch.groups == 0 {
                    dispatch = DispatchSize::linear(extent_expr(count.clone()), launch.width)
                        .map_err(|error| OptimizeError::Output(error.to_string()))?;
                }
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
            // Inline rows use their ABI stride even when a row has no logical cells.
            let (capacity, storage_element) = match inline_rows {
                Some((layout, row)) => (layout.host_extents[0].clone(), row),
                None => (count, element),
            };
            let capacity = if parallel && !borrowed {
                match capacity {
                    ScalarExpr::U32(n) => ScalarExpr::U32(n.max(1)),
                    count => ScalarExpr::Apply {
                        op: "max".into(),
                        ty: crate::host::ScalarType::U32,
                        args: vec![count, ScalarExpr::U32(1)],
                    },
                }
            } else {
                capacity
            };
            let length = bytes(capacity, storage_element)?;
            let Some(publication) = src.published_length(entry, i)? else {
                return Err(invalid("output length plan"));
            };
            let live = match publication {
                LengthPublication::AfterReadback(_, extent) => arrays
                    .extent_in_scope(src, extent, &arrays.result_extents)?
                    .ok_or_else(|| invalid("result extent after scalar readback"))?,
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
                Some(layout) if inline_rows.is_some() => vec![extent_expr(layout.host_extents[0].clone())],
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
            let storage = storage_value_type(types::strip_existentials(&ty));
            let direct = producer.and_then(|id| arrays.transfers.get(&id)).is_some_and(
                |transfer| matches!(transfer, producer::Transfer::Scalar(target, _) if *target == binding),
            );
            if !direct && !published.contains(&i) {
                let one = ValueRef::Const(ConstantValue::U32(1));
                let dest = view(&mut builder, binding, &storage, one)?;
                let place = ArrayPlace::Value(dest).at(
                    &mut builder,
                    ValueRef::Const(ConstantValue::U32(0)),
                    &storage,
                )?;
                if let Some(leader) = single_publisher {
                    guard_if(&mut builder, leader, |builder| store(builder, place, value))?;
                } else if matches!(
                    traversal,
                    Traversal::WorkgroupFold(_)
                        | Traversal::WorkgroupFilter(_)
                        | Traversal::IndexedLanes { .. }
                ) {
                    reduction::write_from_leader(&mut builder, place, value)?;
                } else {
                    store(&mut builder, place, value)?;
                }
            }
            (
                ScalarExpr::I32(1),
                bytes(ScalarExpr::I32(1), &storage)?,
                ResultShape::default(),
            )
        };
        let slice_type =
            if let Some(producer) = producer { src.slice_output_type(producer)? } else { None };
        let (layout_ty, storage_ty) = if producer.and_then(|id| src.packed_result_words(id)).is_some() {
            (ty.clone(), physical.clone())
        } else if let Some(ty) = slice_type {
            let element = collection_element(&ty).ok_or_else(|| invalid("slice output row"))?;
            let size = ty.array_size().cloned().ok_or_else(|| invalid("slice output capacity type"))?;
            let storage = types::view_array_with_size(
                &storage_value_type(&element),
                size,
                types::buffer_tag(binding),
            );
            (ty, storage)
        } else if let Some(layout) = &flat_layout {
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
                    target: Some(super::graphics::compute_output_name(name, i, n > 1)),
                },
            });
            if transferred.is_none()
                && bindings.capacity(binding).is_none()
                && !joined_bindings.contains(&binding)
            {
                accesses.insert(binding, ResourceAccess::Write);
            }
        }
        let layout = if producer.and_then(|id| src.packed_result_words(id)).is_some() {
            crate::interface::results::descriptor_rows(&ty)
                .ok_or_else(|| invalid("packed source result type"))?
        } else if inline_rows.is_some() {
            result_layout(&ty)
        } else {
            result_layout_with_storage(&layout_ty, &storage_ty)
        };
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
                layout: layout.clone(),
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
    if let Some(table) = &arrays.input_lengths {
        for (stage, access) in prefix
            .iter()
            .map(|(phase, _)| (&phase.name, &phase.stage_descriptor_storage_accesses))
            .chain(std::iter::once((&shader_name, &accesses)))
        {
            if access.contains_key(&table.binding) {
                for (word, (_, value)) in table.inputs.iter().enumerate() {
                    module.scalar_tasks.push(ScalarTask {
                        stage: stage.clone(),
                        destination: ScalarSource::Binding {
                            set: table.binding.set,
                            binding: table.binding.binding,
                        },
                        offset: u32::try_from(word * 4).map_err(|_| invalid("kernel length offset"))?,
                        ty: ScalarType::U32,
                        value: value.clone(),
                        replaces_dispatch: false,
                    });
                }
            }
        }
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
                        .is_some_and(|access| *access != ResourceAccess::Read)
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
    if has_tail {
        stages.push(ComputeStage {
            entry_point: shader_name,
            owner: owner.into(),
            workgroup_size: local_size,
            dispatch_size: dispatch,
            dependencies: entries.len().checked_sub(1).map(|prior| (index, prior)).into_iter().collect(),
            uses: Default::default(),
        });
        entries.push(entry);
    }
    module.pipelines.push(Pipeline::Compute(ComputePipeline {
        stages,
        bindings: vec![],
        default_total_threads,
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
