//! Emit unfused compute traversals in region order and publish their storage and logical shapes.
use super::inputs::{bind_inputs, input};
use super::values::ScalarScope;
use crate::ast::Span;
use crate::egglog::extract::{
    event_number, invalid, Decode, IntermediateStorage, StageExecution, TileGrid, TilePass,
};
use crate::egglog::OptimizeError;
use crate::flow::ExecutionModel;
use crate::host::{
    ComputeStage, DispatchSize, Expr, ResultKind, ResultShape, ScalarExpr, ScalarSource, ScalarType,
};
use crate::interface::publish::{
    EntryInput, EntryOutput, EntryPoint, ModulePublisher, OutputHost, OutputResult,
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

mod array_loop;
mod array_view;
pub(super) use array_view::product;
pub(super) use array_view::ArrayView;
pub(super) use array_view::Dimension;
pub(super) use array_view::Shape;
mod extent;
mod host_scalar;
mod iteration;
pub(super) use iteration::local as emit_private;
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
    ScalarExpr::Apply {
        op: "max".into(),
        ty: ScalarType::U32,
        args: vec![a, b],
    }
}
fn allocation_count(count: ScalarExpr) -> ScalarExpr {
    if let ScalarExpr::U32(n) = count {
        return ScalarExpr::U32(n.max(1));
    }
    ScalarExpr::Apply {
        op: "max".into(),
        ty: ScalarType::U32,
        args: vec![count, ScalarExpr::U32(1)],
    }
}

#[derive(Clone, Copy)]
enum Destination<'a> {
    Row(&'a ArrayView),
    Scratch,
    Buffer(BindingRef),
    Input(BindingRef),
    Workgroup {
        id: u32,
        words: u32,
    },
}

struct Target<'a> {
    ty: Type,
    destination: Destination<'a>,
    aliases: Option<TermId>,
}
impl Target<'_> {
    fn binding(&self) -> Result<BindingRef, OptimizeError> {
        match self.destination {
            Destination::Buffer(binding) | Destination::Input(binding) => Ok(binding),
            Destination::Scratch | Destination::Workgroup { .. } | Destination::Row(_) => {
                Err(invalid("external result binding"))
            }
        }
    }

    fn resolve(
        &self,
        b: &mut FuncBuilder,
        shape: Shape,
        bindings: &BindingAllocator,
        contents: crate::host::InitialContents,
    ) -> Result<ArrayView, OptimizeError> {
        let element = self.storage_element();
        let binding = match self.destination {
            Destination::Row(row) => return Ok(shape.view(row.data)),
            Destination::Workgroup { id, words } => {
                return Ok(shape.view(b.fixed_scratch(element, id, words)?))
            }
            Destination::Buffer(binding) | Destination::Input(binding) => binding,
            Destination::Scratch => bindings.intermediate(&shape, element, contents)?,
        };
        let length = shape.cells(b)?;
        Ok(ArrayView {
            initial_contents: contents,
            ..shape.view(b.storage_view(binding, element, length)?)
        })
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
) -> Result<ValueRef, OptimizeError> {
    if destinations.len() != results.len() {
        return Err(invalid("output field count"));
    }
    let mut values = Vec::new();
    for (target, view) in destinations.iter().zip(results) {
        let elem = target.storage_element();
        let array = view.data;
        let value = if types::strip_existentials(&target.ty).is_array() {
            scalars.arrays.insert(array, view);
            array
        } else {
            builder.read_element(array, ValueRef::u32(0), elem)?
        };
        values.push(value);
    }
    Ok(builder.pack(values)?)
}

impl StageExecution {
    fn lanes(self) -> Option<u32> {
        match self {
            Self::SingleInvocation => None,
            Self::GridStride { lanes, .. } | Self::OrderedTiles { lanes, .. } => Some(lanes),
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
            Self::SingleInvocation => Self::one_group(),
            Self::GridStride { width, lanes } => DispatchSize::linear(Expr::Scalar(count(width)?), lanes)
                .map_err(|e| OptimizeError::Output(e.to_string()))?,
        })
    }
    fn one_group() -> DispatchSize {
        DispatchSize::Fixed {
            x: 1,
            y: 1,
            z: 1,
            explicit: true,
        }
    }

    fn stage(self, name: &str, owner: &str, dispatch_size: DispatchSize) -> ComputeStage {
        ComputeStage {
            entry_point: name.into(),
            owner: owner.into(),
            workgroup_size: (self.lanes().unwrap_or(1), 1, 1),
            dispatch_size,
            dependencies: vec![],
            uses: Default::default(),
        }
    }
}
pub(super) fn empty(
    src: &Decode,
    body: TermId,
    name: &str,
    id: EntryId,
    module: &mut ModulePublisher,
) -> Result<(), OptimizeError> {
    let mut builder = FuncBuilder::new(vec![], types::unit());
    builder.terminate(Terminator::Return(None))?;
    let execution = *src.physical.stages.get(&body).ok_or_else(|| invalid("empty stage"))?;
    let stage = execution.stage(
        name,
        name,
        execution.grid(|_| Err(invalid("empty stage extent")))?,
    );
    let local_size = stage.workgroup_size;
    let entry = EntryPoint {
        id,
        name: name.into(),
        body: builder.finish()?,
        execution_model: ExecutionModel::Compute { local_size },
        inputs: vec![],
        parameter_inputs: vec![],
        outputs: vec![],
        storage_bindings: vec![],
        stage_descriptor_storage_accesses: Default::default(),
        pipeline_storage_accesses: Default::default(),
        span: Span::generated(),
    };
    Ok(module.add_compute(stage, entry, vec![])?)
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
    let binding = target.binding()?;
    let logical = types::strip_existentials(&target.ty);
    let element = target.storage_element();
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
    let live = Expr::Scalar(array_view::product(
        dimensions[0].clone(),
        dimensions.iter().skip(1).cloned(),
    ));
    let length = match view {
        Some(v) if !matches!(target.destination, Destination::Input(_)) => {
            Some(bytes(allocation_count(v.shape.leaf_capacity()?), element)?)
        }
        _ => None,
    };
    let shape = if logical.is_array() {
        ResultShape::Rectangular(dimensions.into_iter().map(Expr::Scalar).collect())
    } else {
        ResultShape::default()
    };
    let storage_ty = storage_value_type(element);
    let mut layout = result_layout_with_storage(element, &storage_ty);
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
    let Some(aliases) = target.aliases else {
        return Err(invalid("entry result aliases"));
    };
    let mut fields = Vec::new();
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
        fields.push((src.usize(*ordinal)?, src.text(*label)?.into(), kind));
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
                initial_contents: view.map(|v| v.initial_contents).unwrap_or_default(),
                layout,
                element_axes,
                shape,
                aliases: fields,
            }),
            target: None,
        },
    })
}

pub(super) fn lower(
    src: &Decode<'_>,
    name: &str,
    owner: &str,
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
        .map(|id| input(src, *id))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .unzip();
    let mut targets = Vec::new();
    for &out in src.vector(outputs)? {
        let (kind, [ty, set, slot, aliases]) = src.app(out)? else {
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
            aliases: Some(*aliases),
        });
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
    let count = |w| extent::count(src, &params, &inputs, w);
    let grid = execution.grid(count)?;
    let tile = match execution {
        StageExecution::OrderedTiles { .. } => {
            Some(src.physical.tiles.get(&region).ok_or_else(|| invalid("tile schedule"))?)
        }
        _ => None,
    };
    let passes = tile.map_or(&[][..], |recipe| recipe.passes.as_slice());
    let partials = if tile.is_some_and(|recipe| recipe.partial_per_group) {
        let DispatchSize::Computed { groups, .. } = &grid else {
            return Err(invalid("partial grid"));
        };
        let slot = BindingRef::new(crate::interface::lowering::AUTO_STORAGE_SET, *next);
        *next = next.checked_add(1).ok_or_else(|| invalid("partial binding"))?;
        Some((slot, &groups[0]))
    } else {
        None
    };
    let dimensions = std::cell::RefCell::new(Vec::new());
    let mut phases = Vec::new();
    for i in 0..passes.len().max(1) {
        let pass = passes.get(i).map(|&(kernel, _)| kernel);
        let last = i + 1 >= passes.len();
        let shader_name = if last { format!("{name}_compute") } else { format!("{name}_compute_{i}") };
        let mut builder = FuncBuilder::new(
            inputs.iter().map(|input| input.ty.clone()).collect(),
            types::unit(),
        );
        builder.track_buffer_accesses();
        let (locals, mut accesses) = bind_inputs(src, &mut builder, &inputs, &params, region)?;
        if pass.is_some() {
            for input in &inputs {
                if let Some(slot) = input.storage_binding() {
                    accesses.remove(&slot);
                }
            }
        }
        let mut scalars = ScalarScope::new(locals);
        let mut published = None;
        let bindings = BindingAllocator::new(&shader_name, next, &dimensions, partials);
        for ((sym, _), axes) in params.iter().zip(&input_axes) {
            if axes.is_empty() {
                continue;
            }
            if let Some(&data) = scalars.locals.get(sym) {
                let dimensions = axes
                    .iter()
                    .cloned()
                    .map(|n| bindings.dimension(&mut builder, n))
                    .collect::<Result<_, _>>()?;
                scalars.arrays.insert(data, Shape::from_axes(dimensions)?.view(data));
            }
        }
        let lowering = TraversalLowering {
            src,
            params: &params,
            inputs: &inputs,
        };
        let emit = |scope: &mut ScalarScope, body, builder: &mut FuncBuilder| {
            lowering.emit_region(body, scope, builder, None, &bindings)
        };
        scalars.emit_region = Some(&emit);
        let returned = schedule.returned_writer;
        let host_result =
            if src.physical.host_entries.get(name).is_some_and(|regions| regions.contains(&region)) {
                let [target] = targets.as_slice() else {
                    return Err(invalid("host scalar target"));
                };
                let (value, ty) =
                    host_scalar::lower(src, &schedule.events, schedule.result, &params, &inputs)?;
                let binding = target.binding()?;
                published = Some(vec![target.resolve(
                    &mut builder,
                    Shape::fixed(1),
                    &bindings,
                    crate::host::InitialContents::Uninitialized,
                )?]);
                Some(crate::host::ScalarTask {
                    stage: shader_name.clone(),
                    destination: ScalarSource::Binding {
                        set: binding.set,
                        binding: binding.binding,
                    },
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
            scalars.results.insert(export, bindings.upload(&mut builder, &ty, value)?);
            events = device;
        }
        for &event in events {
            let site = event_number(src.dag, event.id)?;
            if let Some(&(term, ty)) = src.physical.host_loop_bounds.get(&(region, site)) {
                let value = extent::value(src, &params, &inputs, term)?;
                scalars.substitutions.insert(term, bindings.upload(&mut builder, &src.ty(ty)?, value)?);
            }
            if let Some(&plan) = src.physical.memory_loops.get(&(region, site)) {
                let value =
                    memory_loop::emit(&lowering, plan, event, &mut scalars, &mut builder, &bindings)?;
                scalars.results.insert(site, value);
                continue;
            }
            if let Some(&buffers) = src.physical.loop_storage.get(&(event.op, site)) {
                let value =
                    array_loop::lower(&lowering, buffers, event, &mut scalars, &mut builder, &bindings)?;
                scalars.results.insert(site, value);
                continue;
            }
            let op = if src.physical.spaces.contains_key(&event.op)
                || src.physical.branch_destinations.contains_key(&(event.op, site))
            {
                event.op
            } else {
                let value = match src
                    .physical
                    .reused_partials
                    .get(&site)
                    .and_then(|old| scalars.results.get(old))
                {
                    Some(&value) => value,
                    None => scalars.event(src, event, &mut builder)?,
                };
                scalars.results.insert(site, value);
                continue;
            };
            let returned = returned == Some(event.id);
            if tile.and_then(|recipe| recipe.private_initializer) == Some(site) {
                let [ty] = src.vector(event.types)? else {
                    return Err(invalid("carry initializer type"));
                };
                let v = emit_private(src, &mut scalars, &mut builder, op, site, &src.ty(*ty)?)?;
                scalars.results.insert(site, v);
                continue;
            }
            let scratch;
            let destinations = if returned {
                targets.as_slice()
            } else {
                let [ty] = src.vector(event.types)? else {
                    return Err(invalid("traversal result type"));
                };
                let ty = src.ty(*ty)?;
                let fields = match types::strip_existentials(&ty) {
                    Type::Constructed(TypeName::Tuple(_), fields) => fields.clone(),
                    _ => vec![ty],
                };
                scratch = fields
                    .into_iter()
                    .enumerate()
                    .map(|(field, ty)| {
                        let placement = src
                            .physical
                            .intermediate
                            .get(&(region, site, field))
                            .ok_or_else(|| invalid("intermediate placement"))?;
                        let destination = match *placement {
                            IntermediateStorage::Workgroup { id, words } => {
                                Destination::Workgroup { id, words }
                            }
                            IntermediateStorage::Scratch => Destination::Scratch,
                            IntermediateStorage::Input(binding) => Destination::Input(binding),
                        };
                        Ok(Target {
                            ty,
                            destination,
                            aliases: None,
                        })
                    })
                    .collect::<Result<Vec<_>, OptimizeError>>()?;
                &scratch
            };
            let results = lowering.emit(
                crate::egglog::region::Event { op, ..event },
                &scalars,
                &mut builder,
                destinations,
                &bindings,
                Some(execution),
                pass,
            )?;
            if returned {
                published = Some(results);
                continue;
            }
            let value = bind_results(&mut scalars, &mut builder, destinations, results)?;
            scalars.results.insert(site, value);
        }
        let published = if let Some(views) = published {
            views
        } else {
            let result = scalars.value(src, schedule.result, &mut builder)?;
            lowering.publish_value(
                &scalars,
                schedule.result,
                &mut builder,
                result,
                &targets,
                &bindings,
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
                        let count = bindings.publish_count(&mut builder, v)?;
                        counts.insert(v, count.clone());
                        Ok(count)
                    },
                )?);
            }
        }
        let (storage_bindings, mut tasks) = bindings.finish();
        tasks.extend(host_result);
        builder.terminate(Terminator::Return(None))?;
        for (binding, access) in builder.take_buffer_accesses() {
            accesses.entry(binding).and_modify(|old| *old = old.merge(access)).or_insert(access);
        }

        let dispatch = if matches!(passes.get(i), Some((_, TileGrid::OneGroup))) {
            StageExecution::one_group()
        } else {
            grid.clone()
        };
        let stage = execution.stage(&shader_name, owner, dispatch);
        let local_size = stage.workgroup_size;
        let entry = EntryPoint {
            id: ids.next_id(),
            name: shader_name,
            execution_model: ExecutionModel::Compute { local_size },
            body: builder.finish()?,
            parameter_inputs: (0..inputs.len()).map(|i| vec![i]).collect(),
            inputs: inputs.to_vec(),
            outputs,
            storage_bindings,
            stage_descriptor_storage_accesses: accesses,
            pipeline_storage_accesses: Default::default(),
            span: Span::generated(),
        };
        phases.push((stage, entry, tasks));
    }
    if let Some(((_, final_entry, _), earlier)) = phases.split_last_mut() {
        for (_, entry, _) in earlier {
            entry.outputs.extend(
                final_entry
                    .outputs
                    .iter()
                    .filter(|out| {
                        out.storage_binding().is_some_and(|binding| {
                            entry.stage_descriptor_storage_accesses.contains_key(&binding)
                        })
                    })
                    .cloned(),
            );
        }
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
