//! Emit unfused compute traversals in region order and publish their storage and logical shapes.
use super::inputs::{bind_inputs, input};
use super::values::ScalarScope;
use crate::ast::Span;
use crate::egglog::extract::{
    event_number, invalid, ArrayBinding, Decode, IntermediateStorage, StageExecution, TileGrid, TilePass,
};
use crate::egglog::OptimizeError;
use crate::flow::ExecutionModel;
use crate::host::{ComputeStage, DispatchSize, Expr, ResultShape, ScalarExpr, ScalarSource, ScalarType};
use crate::interface::publish::{
    ComputePhase, EntryInput, EntryOutput, EntryPoint, ModulePublisher, OutputHost, OutputResult,
    StorageBindingDecl,
};
use crate::interface::results::result_layout_with_storage;
use crate::interface::{BindingExposure, EntryOutputKind};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::storage_value_type;
use crate::ssa::types::{Terminator, ValueRef};
use crate::types::rectangular_axes;
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, EntryId, LookupMap};
use egglog_engine::TermId;
use memory::{bytes, BindingAllocator};

mod array_view;
pub(super) use array_view::product;
pub(super) use array_view::ArrayView;
pub(super) use array_view::Dimension;
pub(super) use array_view::Shape;
mod extent;
mod host_repeat;
mod host_scalar;
mod iteration;
pub(super) use iteration::{local as emit_private, private_value};
mod memory;
mod memory_loop;
use iteration::TraversalLowering;

pub(super) fn max_capacity(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    if a == b {
        return a;
    }
    if let (ScalarExpr::U32(x), ScalarExpr::U32(y)) = (&a, &b) {
        return ScalarExpr::U32((*x).max(*y));
    }
    host_scalar::apply("max", ScalarType::U32, vec![a, b])
}
fn allocation_count(count: ScalarExpr) -> ScalarExpr {
    max_capacity(count, ScalarExpr::U32(1))
}

#[derive(Clone, Copy)]
enum Destination<'a> {
    Borrow,
    Row(&'a ArrayView),
    Block(ValueRef, TermId),
    Scratch,
    Buffer(BindingRef),
    Input(BindingRef),
    Workgroup {
        id: u32,
        elements: u32,
    },
}

struct Target<'a> {
    ty: Type,
    destination: Destination<'a>,
    output: Option<(TermId, &'a crate::egglog::SourceOutput)>,
}
impl Target<'_> {
    fn binding(&self) -> Result<BindingRef, OptimizeError> {
        match self.destination {
            Destination::Buffer(binding) | Destination::Input(binding) => Ok(binding),
            Destination::Borrow
            | Destination::Scratch
            | Destination::Workgroup { .. }
            | Destination::Row(_)
            | Destination::Block(..) => Err(invalid("external result binding")),
        }
    }

    fn output_binding<'d>(&self, src: &'d Decode) -> Result<ArrayBinding<'d>, OptimizeError> {
        let (output, _) = self.output.ok_or_else(|| invalid("entry output"))?;
        src.external_binding(output)
    }

    fn writer<'d>(
        &self,
        src: &'d Decode,
        op: TermId,
        site: i64,
        field: usize,
    ) -> Result<ArrayBinding<'d>, OptimizeError> {
        if !types::strip_existentials(&self.ty).is_array() {
            return src.scalar_binding();
        }
        src.field_binding(op, site, field)
    }

    fn resolve(
        &self,
        src: &Decode,
        plan: ArrayBinding<'_>,
        b: &mut FuncBuilder,
        shape: Shape,
        bindings: &BindingAllocator,
        contents: crate::host::InitialContents,
    ) -> Result<ArrayView, OptimizeError> {
        let element = self.storage_element();
        let binding = match self.destination {
            Destination::Borrow => return Err(invalid("allocation for borrowed block")),
            Destination::Row(row) => return Ok(row.clone()),
            Destination::Block(data, term) => {
                let cells = shape.cells(b)?;
                let data = b.subview(data, ValueRef::u32(0), cells)?;
                return src.array_binding(term)?.layout.allocate(src, b, data, shape);
            }
            Destination::Workgroup { id, elements } => {
                let data = b.fixed_scratch(element, id, elements)?;
                return plan.layout.allocate(src, b, data, shape);
            }
            Destination::Buffer(binding) | Destination::Input(binding) => binding,
            Destination::Scratch => bindings.intermediate(&shape, element, contents)?,
        };
        let length = shape.cells(b)?;
        let data = b.storage_view(binding, element, length)?;
        let mut view = plan.layout.allocate(src, b, data, shape)?;
        view.initial_contents = contents;
        Ok(view)
    }

    fn bind(
        &self,
        scope: &mut ScalarScope,
        builder: &mut FuncBuilder,
        view: ArrayView,
    ) -> Result<ValueRef, OptimizeError> {
        let data = view.data;
        if types::strip_existentials(&self.ty).is_array() {
            scope.arrays.insert(data, view);
            Ok(data)
        } else {
            Ok(builder.read_element(data, ValueRef::u32(0), self.storage_element())?)
        }
    }

    fn storage_element(&self) -> &Type {
        rectangular_axes(&self.ty).1
    }

    fn element(&self) -> &Type {
        let ty = types::strip_existentials(&self.ty);
        ty.elem_type().filter(|_| ty.is_array()).unwrap_or(ty)
    }
}

fn bind_results(
    scalars: &mut ScalarScope,
    builder: &mut FuncBuilder,
    destinations: &[Target],
    results: Vec<ArrayView>,
    arity: usize,
) -> Result<super::values::Results, OptimizeError> {
    if destinations.len() != results.len() || (arity != 1 && arity != results.len()) {
        return Err(invalid("output field count"));
    }
    let mut values = super::values::Results::new();
    for (target, view) in destinations.iter().zip(results) {
        values.push(target.bind(scalars, builder, view)?);
    }
    if arity == 1 && values.len() > 1 {
        return Ok(smallvec::smallvec![builder.pack(values.into_vec())?]);
    }
    Ok(values)
}

impl StageExecution {
    fn lanes(self) -> Option<u32> {
        match self {
            Self::SingleInvocation => None,
            Self::Segmented { lanes, .. }
            | Self::GridStride { lanes, .. }
            | Self::OrderedTiles { lanes, .. } => Some(lanes),
        }
    }

    fn grid(
        self,
        count: impl FnOnce(TermId) -> Result<ScalarExpr, OptimizeError>,
    ) -> Result<DispatchSize, OptimizeError> {
        Ok(match self {
            Self::OrderedTiles { width, lanes, groups } => {
                let elements = Expr::Scalar(count(width)?);
                let tiles =
                    elements.clone().ceiling(lanes).map_err(|e| OptimizeError::Output(e.to_string()))?;
                let groups = Expr::Min(
                    Box::new(Expr::Integer(groups.into())),
                    Box::new(Expr::Max(Box::new(Expr::Integer(1)), Box::new(tiles))),
                );
                DispatchSize::Computed {
                    elements,
                    groups: [groups, Expr::Integer(1), Expr::Integer(1)],
                }
            }
            Self::SingleInvocation => Self::groups_x(1),
            Self::Segmented { width, .. } => DispatchSize::linear(Expr::Scalar(count(width)?), 1)
                .map_err(|e| OptimizeError::Output(e.to_string()))?,
            Self::GridStride { width, lanes } => DispatchSize::linear(Expr::Scalar(count(width)?), lanes)
                .map_err(|e| OptimizeError::Output(e.to_string()))?,
        })
    }
    fn groups_x(x: u32) -> DispatchSize {
        DispatchSize::Fixed {
            x,
            y: 1,
            z: 1,
            explicit: true,
        }
    }

    fn stage(self, name: &str, owner: &str, dispatch_size: DispatchSize) -> ComputeStage {
        ComputeStage {
            checks: vec![],
            entry_point: name.into(),
            owner: owner.into(),
            workgroup_size: (self.lanes().unwrap_or(1), 1, 1),
            dispatch_size,
            dependencies: vec![],
            uses: Default::default(),
        }
    }
}
struct StageBuilder<'a> {
    inputs: &'a [EntryInput],
    shader: FuncBuilder,
    accesses: LookupMap<BindingRef, crate::ResourceAccess>,
}

impl<'a> StageBuilder<'a> {
    fn new(inputs: &'a [EntryInput]) -> Self {
        let mut shader = FuncBuilder::new(
            inputs.iter().map(|input| input.ty.clone()).collect(),
            types::unit(),
        );
        shader.track_buffer_accesses();
        Self {
            inputs,
            shader,
            accesses: Default::default(),
        }
    }

    fn bind<'s>(
        &mut self,
        lowering: &TraversalLowering,
        roots: &[TermId],
        axes: &[(TermId, Vec<ScalarExpr>)],
        bindings: &BindingAllocator,
    ) -> Result<ScalarScope<'s>, OptimizeError> {
        let mut arrays = LookupMap::default();
        let slots = axes.iter().flat_map(|(_, ns)| ns).filter(|n| !matches!(n, ScalarExpr::U32(_))).count();
        let (locals, accesses) = bind_inputs(
            lowering.src,
            &mut self.shader,
            self.inputs,
            lowering.params,
            roots,
            |b, i, binding, ty| {
                let (param, axes) = &axes[i];
                if axes.is_empty() {
                    return Ok(b.input_view(binding, ty)?);
                }
                let dimensions = axes
                    .iter()
                    .cloned()
                    .map(|n| bindings.input_dimension(b, n, slots))
                    .collect::<Result<_, _>>()?;
                let shape = Shape::from_axes(dimensions)?;
                let cells = shape.cells(b)?;
                let data = b.binding_view(binding, cells, ty.clone())?;
                let layout = lowering.src.external_binding(*param)?.layout;
                arrays.insert(data, layout.allocate(lowering.src, b, data, shape)?);
                Ok(data)
            },
        )?;
        self.accesses = accesses;
        let mut scope = ScalarScope::new(locals);
        scope.arrays = arrays;
        Ok(scope)
    }

    fn finish(
        mut self,
        stage: ComputeStage,
        id: EntryId,
        outputs: Vec<EntryOutput>,
        (storage_bindings, tasks): (Vec<StorageBindingDecl>, Vec<crate::host::ScalarTask>),
    ) -> Result<ComputePhase, OptimizeError> {
        self.shader.terminate(Terminator::Return(None))?;
        for (binding, access) in self.shader.take_buffer_accesses() {
            self.accesses.entry(binding).and_modify(|old| *old = old.merge(access)).or_insert(access);
        }
        let entry = EntryPoint {
            id,
            name: stage.entry_point.clone(),
            execution_model: ExecutionModel::Compute {
                local_size: stage.workgroup_size,
            },
            body: self.shader.finish()?,
            parameter_inputs: (0..self.inputs.len()).map(|i| vec![i]).collect(),
            inputs: self.inputs.to_vec(),
            outputs,
            storage_bindings,
            stage_descriptor_storage_accesses: self.accesses,
            pipeline_storage_accesses: Default::default(),
            span: Span::generated(),
        };
        Ok((stage, entry, tasks))
    }
}

pub(super) fn empty(
    src: &Decode,
    body: TermId,
    name: &str,
    id: EntryId,
    module: &mut ModulePublisher,
) -> Result<(), OptimizeError> {
    let execution = *src.physical.stages.get(&body).ok_or_else(|| invalid("empty stage"))?;
    let stage = execution.stage(
        name,
        name,
        execution.grid(|_| Err(invalid("empty stage extent")))?,
    );
    let phase = StageBuilder::new(&[]).finish(stage, id, vec![], Default::default())?;
    Ok(module.add_compute_phases(vec![phase])?)
}

fn entry_output(
    src: &Decode<'_>,
    params: &[(crate::SymbolId, Type)],
    inputs: &[EntryInput],
    operand: TermId,
    target: &Target<'_>,
    view: Option<&ArrayView>,
    mut device_count: impl FnMut(ValueRef) -> Result<ScalarExpr, OptimizeError>,
) -> Result<EntryOutput, OptimizeError> {
    let logical = types::strip_existentials(&target.ty);
    let rank = view.map_or_else(|| rectangular_axes(logical).0.len(), |v| v.shape.rank());
    let mut dimensions = Vec::with_capacity(rank);

    for axis in 0..rank {
        let host = if logical.is_array() {
            let &recipe = src
                .physical
                .published_axes
                .get(&(operand, axis))
                .ok_or_else(|| invalid("published result axis"))?;
            match src.app(recipe)? {
                ("HostAxis", [n]) => extent::count(src, params, inputs, *n)?,
                ("DeviceAxis", []) => {
                    let dim = &view.ok_or_else(|| invalid("device result axis"))?.shape.axes()[axis];
                    device_count(dim.device)?
                }
                _ => return Err(invalid("axis publication")),
            }
        } else {
            ScalarExpr::U32(1)
        };
        dimensions.push(host);
    }
    let length = match view {
        Some(v) if !matches!(target.destination, Destination::Input(_)) => Some(bytes(
            allocation_count(v.shape.leaf_capacity()?),
            target.storage_element(),
        )?),
        _ => None,
    };
    shaped_output(
        target,
        dimensions,
        length,
        view.map(|v| v.initial_contents).unwrap_or_default(),
    )
}

fn shaped_output(
    target: &Target<'_>,
    dimensions: Vec<ScalarExpr>,
    length: Option<crate::host::BufferLen>,
    initial_contents: crate::host::InitialContents,
) -> Result<EntryOutput, OptimizeError> {
    let binding = target.binding()?;
    let logical = types::strip_existentials(&target.ty);
    let element = target.storage_element();
    let live = Expr::Scalar(array_view::product(
        dimensions[0].clone(),
        dimensions.iter().skip(1).cloned(),
    ));
    let shape = if logical.is_array() {
        ResultShape::Rectangular(dimensions.into_iter().map(Expr::Scalar).collect())
    } else {
        ResultShape::default()
    };
    let storage_ty = storage_value_type(element);
    let (_, source) = target.output.ok_or_else(|| invalid("entry result"))?;
    let mut layout = result_layout_with_storage(&source.element, &storage_ty);
    let mut element_axes = 0;
    if logical.is_array() {
        let mut stride = crate::ssa::layout::storage_elem_stride(&storage_ty)
            .ok_or_else(|| invalid("rectangular leaf stride"))?;
        let dims = shape.expressions();
        for dim in dims[1..].iter().rev() {
            let Expr::Scalar(ScalarExpr::U32(count)) = dim else {
                break;
            };
            layout = crate::host::ResultLayout::Sequence {
                element: Box::new(layout),
                count: *count,
                stride,
            };
            stride = stride.checked_mul(*count).ok_or_else(|| invalid("rectangular row stride"))?;
            element_axes += 1;
        }
        let length = match dims[..dims.len() - element_axes] {
            [Expr::Scalar(ScalarExpr::U32(n))] => Some(n),
            _ => None,
        };
        layout = crate::host::ResultLayout::Array {
            element: Box::new(layout),
            length,
            stride,
        };
    }
    Ok(EntryOutput {
        ty: if logical.is_array() {
            types::make_array1(
                storage_ty.clone(),
                types::array_variant_composite(),
                Type::Constructed(TypeName::SizePlaceholder, vec![]),
                types::no_buffer(),
            )
        } else {
            storage_ty.clone()
        },
        kind: EntryOutputKind::Storage {
            exposure: BindingExposure::Host(binding),
        },
        host: OutputHost {
            length,
            elements: Some(live),
            result: Some(OutputResult {
                initial_contents,
                layout,
                element_axes,
                shape,
                aliases: source.aliases.clone(),
            }),
            target: None,
        },
    })
}

pub(super) fn lower(
    src: &Decode<'_>,
    name: &str,
    owner: &str,
    sources: &[crate::egglog::SourceOutput],
    inputs: TermId,
    outputs: TermId,
    expr: TermId,
    ids: &mut wyn_base::IdSource<EntryId>,
    module: &mut ModulePublisher,
    next: &mut u32,
) -> Result<(), OptimizeError> {
    let (params, region) = src.function_body(expr)?;
    let (inputs, input_axes): (Vec<EntryInput>, Vec<_>) = src
        .vector(inputs)?
        .iter()
        .map(|&id| input(src, id).map(|(param, axes)| (param, (id, axes))))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .unzip();
    let mut targets = Vec::new();
    for &out in src.vector(outputs)? {
        let (kind, [ty, set, slot, source]) = src.app(out)? else {
            return Err(invalid("storage output"));
        };
        let binding = BindingRef::new(src.u32(*set)?, src.u32(*slot)?);
        targets.push(Target {
            ty: src.ty(*ty)?,
            destination: match kind {
                "InputBackedOutput" => Destination::Input(binding),
                "StorageOutput" => Destination::Buffer(binding),
                _ => return Err(invalid("entry result backing")),
            },
            output: Some((
                out,
                sources.get(src.usize(*source)?).ok_or_else(|| invalid("source output"))?,
            )),
        });
    }
    let lowering = TraversalLowering {
        src,
        params: &params,
        inputs: &inputs,
    };
    if let Some(plan) = src.physical.host_repeats.get(&region) {
        return host_repeat::lower(
            &lowering,
            region,
            plan,
            name,
            owner,
            &input_axes,
            &targets,
            ids,
            module,
            next,
        );
    }
    let schedule = src.schedule(region)?;
    if src.physical.view_entries.contains(name) {
        let outputs = targets
            .iter()
            .enumerate()
            .map(|(slot, target)| {
                let operand = src.physical.field(schedule.result, slot, targets.len())?;
                entry_output(src, &params, &inputs, operand, target, None, |_| {
                    Err(invalid("host view has a device axis"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(module.add_host_views(owner, &inputs, outputs)?);
    }
    let execution = *src.physical.stages.get(&region).ok_or_else(|| invalid("stage execution"))?;
    let host_entry = src.physical.host_entries.get(name).is_some_and(|regions| regions.contains(&region));
    let mut checks = Vec::new();
    for &n in src.physical.range_extents.get(&region).into_iter().flatten() {
        let (v, ty) = extent::value(src, &params, &inputs, n)?;
        match v {
            ScalarExpr::I32(k) if k < 0 => {
                return Err(OptimizeError::Output("negative array length".into()))
            }
            ScalarExpr::I32(_) | ScalarExpr::U32(_) => (),
            _ => checks.push((n, host_scalar::apply("checked-size", ty, vec![v]))),
        }
    }

    let fixed = src.physical.grids.get(&region).copied();
    let mut grid = if let Some([x, y, z, n]) = fixed {
        if n != 1
            && (execution.lanes().is_none()
                || src.physical.tiles.get(&region).is_some_and(|p| !p.partial_per_group))
        {
            return Err(OptimizeError::Unsupported("multiple groups for a serial stage"));
        }
        if n.checked_mul(execution.lanes().unwrap_or(1)).is_none() {
            return Err(invalid("dispatch size"));
        }
        DispatchSize::Fixed {
            x,
            y,
            z,
            explicit: true,
        }
    } else {
        execution.grid(|width| {
            // A live dispatch can check its own range as it computes the grid.
            // Replaced dispatches still need their independent checks.
            if !host_entry
                && matches!(
                    execution,
                    StageExecution::GridStride { .. } | StageExecution::Segmented { .. }
                )
            {
                if let Some(i) = checks.iter().position(|(n, _)| *n == width) {
                    return Ok(checks.remove(i).1);
                }
            }
            extent::count(src, &params, &inputs, width)
        })?
    };
    // Even an empty traversal must publish its independent scalar outputs.
    if matches!(execution, StageExecution::GridStride { .. })
        && targets.iter().any(|t| !types::strip_existentials(&t.ty).is_array())
    {
        if let DispatchSize::Computed { groups, .. } = &mut grid {
            groups[0] = Expr::Max(Box::new(Expr::Integer(1)), Box::new(groups[0].clone()));
        }
    }
    let tile = match execution {
        StageExecution::OrderedTiles { .. } => {
            Some(src.physical.tiles.get(&region).ok_or_else(|| invalid("tile schedule"))?)
        }
        _ => None,
    };
    let passes = tile.map_or(&[][..], |recipe| recipe.passes.as_slice());
    let fixed_count = fixed.map(|[_, _, _, n]| Expr::Integer(n.into()));
    let partials = if tile.is_some_and(|recipe| recipe.partial_per_group) {
        let length = match (&grid, &fixed_count) {
            (DispatchSize::Computed { groups, .. }, _) => &groups[0],
            (_, Some(n)) => n,
            _ => return Err(invalid("partial grid")),
        };
        let slot = BindingRef::new(crate::interface::lowering::AUTO_STORAGE_SET, *next);
        *next = next.checked_add(1).ok_or_else(|| invalid("partial binding"))?;
        Some((slot, length))
    } else {
        None
    };
    let dimensions = std::cell::RefCell::new(Vec::new());
    let mut phases = Vec::new();
    for i in 0..passes.len().max(1) {
        let pass = passes.get(i).map(|&(kernel, _)| kernel);
        let last = i + 1 >= passes.len();
        let shader_name = if fixed.is_some() && matches!(pass, Some(TilePass::SeededPrefixes)) {
            format!("{name}_offsets")
        } else if last {
            format!("{name}_compute")
        } else {
            format!("{name}_compute_{i}")
        };
        let mut phase = StageBuilder::new(&inputs);
        let bindings = BindingAllocator::new(&shader_name, next, &dimensions, partials);
        let mut scalars = phase.bind(&lowering, &[region], &input_axes, &bindings)?;
        let one_group = matches!(passes.get(i), Some((_, TileGrid::OneGroup)));
        if !one_group {
            scalars.grid = fixed;
        }
        let builder = &mut phase.shader;
        if pass.is_some() {
            for input in &inputs {
                if let Some(slot) = input.storage_binding() {
                    phase.accesses.remove(&slot);
                }
            }
        }
        let mut published = None;
        let mut direct = vec![None; targets.len()];
        let emit = |scope: &mut ScalarScope, body, e, builder: &mut FuncBuilder| {
            lowering.region_event(body, scope, e, builder, None, None, &bindings, None)
        };
        scalars.emit_event = Some(&emit);
        let returned = schedule.returned_writer;
        let host_result = if host_entry {
            let [target] = targets.as_slice() else {
                return Err(invalid("host scalar target"));
            };
            let (value, ty) = host_scalar::lower(src, &schedule.events, schedule.result, &params, &inputs)?;
            let binding = target.binding()?;
            published = Some(vec![target.resolve(
                src,
                src.scalar_binding()?,
                builder,
                Shape::fixed(1),
                &bindings,
                crate::host::InitialContents::Uninitialized,
            )?]);
            Some(crate::host::ScalarTask {
                stage: shader_name.clone(),
                destination: binding.into(),
                offset: 0,
                value,
                ty,
                replaces_dispatch: true,
            })
        } else {
            None
        };
        let mut events = schedule.events.as_slice();
        if host_result.is_some() {
            events = &[];
        } else if let Some(&(length, export, result)) = src.physical.host_prefixes.get(&region) {
            let (prefix, device) = events.split_at(length);
            let value = host_scalar::lower(src, prefix, result, &params, &inputs)?;
            let ty = match value.1 {
                ScalarType::I32 => types::i32(),
                ScalarType::U32 => types::u32(),
                ScalarType::Bool => types::bool_type(),
                ScalarType::F32 => types::f32(),
            };
            scalars.results.insert((export, 0), bindings.upload(builder, &ty, value)?);
            events = device;
        }
        for &event in events {
            let site = event_number(src.dag, event.id)?;
            if let StageExecution::Segmented { lanes, .. } = execution {
                let Some(&inner) = src.physical.row_folds.get(&(region, site)) else {
                    return Err(invalid("row fold"));
                };
                scalars.segment = Some((inner, lanes));
            }
            if let Some(&(term, ty)) = src.physical.host_loop_bounds.get(&(region, site)) {
                let value = extent::value(src, &params, &inputs, term)?;
                scalars.bind(term, bindings.upload(builder, &src.ty(ty)?, value)?);
            }
            if let Some(&plan) = src.physical.memory_loops.get(&(region, site)) {
                let value =
                    memory_loop::emit(&lowering, plan, event, &mut scalars, builder, &bindings, None)?;
                scalars.results.insert((site, 0), value);
                continue;
            }
            let op = event.op;
            if !src.physical.writers.contains(&(op, site)) {
                scalars.bind_event(src, event, builder, |scope, b| scope.event(src, event, b))?;
                continue;
            }
            let returned = returned == Some(event.id);
            if tile.and_then(|recipe| recipe.private_initializer) == Some(site) {
                let v = emit_private(src, &mut scalars, builder, op, site, event.types)?;
                scalars.results.insert((site, 0), v);
                continue;
            }
            let scratch;
            let destinations = if returned {
                targets.as_slice()
            } else {
                scratch = src
                    .result_fields(event.types)?
                    .into_iter()
                    .enumerate()
                    .map(|(field, ty)| {
                        let placement = src
                            .physical
                            .intermediate
                            .get(&(region, site, field))
                            .ok_or_else(|| invalid("intermediate placement"))?;
                        let destination = match *placement {
                            IntermediateStorage::Output(i) => {
                                return Ok(Target {
                                    ty,
                                    destination: targets[i].destination,
                                    output: targets[i].output,
                                })
                            }
                            IntermediateStorage::Workgroup { id, elements } => {
                                Destination::Workgroup { id, elements }
                            }
                            IntermediateStorage::Borrow => Destination::Borrow,
                            IntermediateStorage::Scratch => Destination::Scratch,
                            IntermediateStorage::Input(binding) => Destination::Input(binding),
                        };
                        Ok(Target {
                            ty,
                            destination,
                            output: None,
                        })
                    })
                    .collect::<Result<Vec<_>, OptimizeError>>()?;
                &scratch
            };
            let arity = src.vector(event.types)?.len();
            let values = if src.physical.branch_destinations.contains_key(&(op, site)) {
                lowering.choose(event, &mut scalars, builder, destinations, &bindings)?
            } else {
                let views = lowering.emit(
                    crate::egglog::region::Event { op, ..event },
                    &scalars,
                    builder,
                    destinations,
                    &bindings,
                    Some(execution),
                    pass,
                )?;
                if returned {
                    published = Some(views);
                    continue;
                }
                bind_results(&mut scalars, builder, destinations, views, arity)?
            };
            for (field, value) in values.into_iter().enumerate() {
                if returned {
                    direct[field] = scalars.arrays.get(&value).cloned();
                } else if let Some(&IntermediateStorage::Output(i)) =
                    src.physical.intermediate.get(&(region, site, field))
                {
                    direct[i] = scalars.arrays.get(&value).cloned();
                }
                scalars.results.insert((site, field), value);
            }
        }
        let published = if let Some(views) = published {
            views
        } else if targets.is_empty() {
            // The scheduled events have run. Unit has no value to publish.
            Vec::new()
        } else {
            let result = scalars.value(src, schedule.result, builder)?;
            lowering.publish_value(
                &scalars,
                schedule.result,
                builder,
                result,
                &targets,
                &bindings,
                None,
                &direct,
                None,
            )?
        };
        let mut counts: LookupMap<ValueRef, ScalarExpr> = LookupMap::default();
        if published.len() != targets.len() {
            return Err(invalid("result extents"));
        }
        let mut outputs = Vec::new();
        if last {
            for (slot, (target, view)) in targets.iter().zip(&published).enumerate() {
                let operand = src.physical.field(schedule.result, slot, targets.len())?;
                outputs.push(entry_output(
                    src,
                    &params,
                    &inputs,
                    operand,
                    target,
                    Some(view),
                    |v| {
                        if let Some(count) = counts.get(&v) {
                            return Ok(count.clone());
                        }
                        let count = bindings.publish_count(builder, v)?;
                        counts.insert(v, count.clone());
                        Ok(count)
                    },
                )?);
            }
        }
        let (storage_bindings, mut tasks) = bindings.finish();
        tasks.extend(host_result);
        let dispatch = if one_group { StageExecution::groups_x(1) } else { grid.clone() };
        let mut stage = execution.stage(&shader_name, owner, dispatch);
        if i == 0 {
            stage.checks.extend(checks.drain(..).map(|(_, check)| check));
        }
        phases.push(phase.finish(stage, ids.next_id(), outputs, (storage_bindings, tasks))?);
    }
    Ok(module.add_compute_phases(phases)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_capacity_agrees_with_fixed_storage_aliases() {
        for (n, expected) in [(0, 4), (7, 28)] {
            assert_eq!(
                bytes(allocation_count(ScalarExpr::U32(n)), &types::i32()).unwrap(),
                crate::host::BufferLen::Fixed { bytes: expected }
            );
        }
    }
}
