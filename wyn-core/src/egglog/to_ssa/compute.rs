//! Emit unfused compute traversals in region order and publish their storage and logical shapes.
use super::graphics::{bind_inputs, compute_output_name, input};
use super::values::{read_element, ScalarScope};
use crate::ast::Span;
use crate::egglog::collections::rectangular_axes;
use crate::egglog::extract::{event_number, invalid, Decode};
use crate::egglog::OptimizeError;
use crate::flow::ExecutionModel;
use crate::host::{
    Access, ComputePipeline, ComputeStage, DispatchSize, Expr, ModuleInterface, Pipeline, ResultKind,
    ResultShape, ScalarExpr, ScalarSource, ScalarType, SourceResultBinding,
};
use crate::interface::publish::{
    reconcile_storage_binding_access, EntryInput, EntryOutput, EntryPoint, ModuleInterfacePublish,
    OutputHost,
};
use crate::interface::results::result_layout_with_storage;
use crate::interface::{BindingExposure, EntryOutputKind};
use crate::op::{OpTag, PureViewSource};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::storage_value_type;
use crate::ssa::types::{ConstantValue, EntryPoint as ShaderEntry, InstKind, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, EntryId, LookupMap, ResourceAccess};
use egglog_engine::{Read, TermId};
use memory::{bytes, view, BindingAllocator};
use std::num::NonZeroU32;

mod array_loop;
mod array_view;
pub(super) use array_view::ArrayView;
pub(super) use array_view::Dimension;
pub(super) use array_view::Shape;
mod extent;
mod iteration;
pub(super) use iteration::{build_private, local as emit_private};
mod memory;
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
            Destination::Buffer(binding) => Ok(binding),
            Destination::Scratch | Destination::Workgroup { .. } | Destination::Row(_) => {
                Err(invalid("external result binding"))
            }
        }
    }

    fn resolve(
        &self,
        b: &mut FuncBuilder,
        shape: Shape,
        bindings: &mut BindingAllocator,
    ) -> Result<ArrayView, OptimizeError> {
        let element = self.storage_element();
        let binding = match self.destination {
            Destination::Row(row) => return Ok(shape.view(row.data)),
            Destination::Workgroup { id, words } => {
                return Ok(shape.view(fixed_scratch(b, element, id, words)?))
            }
            Destination::Buffer(binding) => binding,
            Destination::Scratch => bindings.intermediate(&shape, element)?,
        };
        let length = shape.cells(b)?;
        Ok(shape.view(view(b, binding, element, length)?))
    }

    fn storage_element(&self) -> &Type {
        rectangular_axes(&self.ty).1
    }

    fn element(&self) -> &Type {
        let ty = types::strip_existentials(&self.ty);
        ty.elem_type().filter(|_| ty.is_array()).unwrap_or(ty)
    }
}

fn fixed_scratch(b: &mut FuncBuilder, ty: &Type, id: u32, n: u32) -> Result<ValueRef, OptimizeError> {
    let stored = storage_value_type(ty);
    let view_ty = types::view_array_with_size(
        &stored,
        Type::Constructed(TypeName::Size(n as usize), vec![]),
        types::no_buffer(),
    );
    Ok(b.push_inst(
        InstKind::Op {
            tag: OpTag::StorageView(PureViewSource::Workgroup { id, count: n }),
            operands: vec![
                ValueRef::Const(ConstantValue::U32(0)),
                ValueRef::Const(ConstantValue::U32(n)),
            ],
        },
        view_ty,
    )?
    .into())
}
fn serial_stage(
    module: &mut ModuleInterface,
    name: &str,
    owner: &str,
    local_size: (u32, u32, u32),
    grid: (u32, u32, u32),
) {
    let stage = ComputeStage {
        entry_point: name.into(),
        owner: owner.into(),
        workgroup_size: local_size,
        dispatch_size: DispatchSize::Fixed {
            x: grid.0,
            y: grid.1,
            z: grid.2,
            explicit: true,
        },
        dependencies: vec![],
        uses: Default::default(),
    };
    module.pipelines.push(Pipeline::Compute(ComputePipeline {
        stages: vec![stage],
        bindings: vec![],
        default_total_threads: NonZeroU32::new(local_size.0 * local_size.1 * local_size.2),
    }));
}
pub(super) fn empty(
    src: &Decode,
    name: &str,
    id: EntryId,
    module: &mut ModuleInterface,
) -> Result<ShaderEntry, OptimizeError> {
    let mut builder = FuncBuilder::new(vec![], types::unit());
    builder.terminate(Terminator::Return(None))?;
    let &(local_size, grid) = src.physical.geometry.get(name).ok_or_else(|| invalid("compute geometry"))?;
    serial_stage(module, name, name, local_size, grid);
    Ok(ShaderEntry {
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
    })
}
pub(super) fn lower(
    src: &Decode<'_>,
    name: &str,
    owner: &str,
    inputs: TermId,
    outputs: TermId,
    expr: TermId,
    id: EntryId,
    module: &mut ModuleInterface,
    next: &mut u32,
    lengths: &mut LookupMap<BindingRef, (usize, Expr)>,
) -> Result<ShaderEntry, OptimizeError> {
    if !src.graph.read(|db| db.contains("AutomaticGrid", name))? {
        return Err(OptimizeError::Unsupported("authored traversal grid"));
    }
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
        let ("StorageOutput", [ty, set, slot, aliases]) = src.app(out)? else {
            return Err(invalid("storage output"));
        };
        targets.push(Target {
            ty: src.ty(*ty)?,
            destination: Destination::Buffer(BindingRef::new(src.u32(*set)?, src.u32(*slot)?)),
            aliases: Some(*aliases),
        });
    }
    let index = module.pipelines.len();
    let shader_name = format!("{name}_compute");
    let mut builder = FuncBuilder::new(
        inputs.iter().map(|input| input.ty.clone()).collect(),
        types::unit(),
    );
    builder.track_buffer_accesses();
    let (locals, mut accesses) = bind_inputs(src, &mut builder, &inputs, &params, region)?;
    let schedule = src.schedule(region)?;
    let mut scalars = ScalarScope::new(locals);
    let mut published = None;
    let mut bindings = BindingAllocator::new(&shader_name, next, &mut module.scalar_tasks);
    for ((sym, _), axes) in params.iter().zip(input_axes) {
        if axes.is_empty() {
            continue;
        }
        if let Some(&data) = scalars.locals.get(sym) {
            let dimensions =
                axes.into_iter().map(|n| bindings.dimension(&mut builder, n)).collect::<Result<_, _>>()?;
            scalars.arrays.insert(data, Shape::from_axes(dimensions)?.view(data));
        }
    }
    let lowering = TraversalLowering {
        src,
        params: &params,
        inputs: &inputs,
    };
    let returned = schedule.returned_writer;
    for &event in &schedule.events {
        let site = event_number(src.dag, event.id)?;
        if let Some(&buffers) = src.physical.loop_storage.get(&(event.op, site)) {
            let view = array_loop::lower(&lowering, buffers, event, &scalars, &mut builder, &mut bindings)?;
            let value = view.data;
            scalars.arrays.insert(value, view);
            scalars.results.insert(site, value);
            continue;
        }
        let op = if src.physical.spaces.contains_key(&event.op)
            || src.physical.branch_destinations.contains(&(event.op, site))
        {
            event.op
        } else {
            let value =
                match src.physical.reused_partials.get(&site).and_then(|old| scalars.results.get(old)) {
                    Some(&value) => value,
                    None => scalars.event(src, event, &mut builder)?,
                };
            scalars.results.insert(site, value);
            continue;
        };
        let returned = returned == Some(event.id);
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
                        Some((id, words)) => Destination::Workgroup { id, words },
                        None => Destination::Scratch,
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
            &mut bindings,
        )?;
        if returned {
            published = Some(results);
            continue;
        }
        let mut values = Vec::new();
        for (target, view) in destinations.iter().zip(results) {
            let elem = target.storage_element();
            let array = view.data;
            let value = if types::strip_existentials(&target.ty).is_array() {
                scalars.arrays.insert(array, view);
                array
            } else {
                read_element(&mut builder, array, ValueRef::Const(ConstantValue::U32(0)), elem)?
            };
            values.push(value);
        }
        let value = super::values::pack(&mut builder, values)?;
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
            &mut bindings,
        )?
    };
    let mut counts: LookupMap<ValueRef, ScalarExpr> = LookupMap::default();
    if published.len() != targets.len() {
        return Err(invalid("result extents"));
    }
    let mut outputs = Vec::new();
    for (slot, (target, view)) in targets.iter().zip(published).enumerate() {
        let shape = &view.shape;
        let binding = target.binding()?;
        let logical = types::strip_existentials(&target.ty);
        let element = target.storage_element();
        let mut dimensions = Vec::with_capacity(shape.rank());
        let operand = src.physical.field(schedule.result, slot, targets.len())?;
        for (axis, dim) in shape.axes().iter().enumerate() {
            let host = if logical.is_array() {
                let &recipe = src
                    .physical
                    .published_axes
                    .get(&(operand, axis))
                    .ok_or_else(|| invalid("published result axis"))?;
                match src.app(recipe)? {
                    ("HostAxis", [n]) => extent::count(src, &params, &inputs, *n)?,
                    ("DeviceAxis", []) => match counts.entry(dim.device) {
                        std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(bindings.publish_count(&mut builder, dim.device)?).clone()
                        }
                    },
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
        let capacity = allocation_count(shape.leaf_capacity()?);
        let shape = if logical.is_array() {
            ResultShape::Rectangular(dimensions.into_iter().map(Expr::Scalar).collect())
        } else {
            ResultShape::default()
        };
        let storage_ty = storage_value_type(element);
        let output = EntryOutput {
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
                length: Some(bytes(capacity, element)?),
                elements: Some((index, live.clone())),
                target: Some(compute_output_name(name, slot, targets.len() > 1)),
            },
        };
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
        lengths.insert(binding, (index, live));
        let Some(aliases) = target.aliases else {
            return Err(invalid("entry result aliases"));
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
                element_axes,
                shape: shape.clone(),
                result: src.usize(*ordinal)?,
                pipeline_index: index,
                set: binding.set,
                binding: binding.binding,
            });
        }

        outputs.push(output);
    }
    let storage_bindings = bindings.into_declarations();
    builder.terminate(Terminator::Return(None))?;
    for (binding, access) in builder.take_buffer_accesses() {
        accesses.entry(binding).and_modify(|old| *old = old.merge(access)).or_insert(access);
    }
    for target in &targets {
        accesses.entry(target.binding()?).or_insert(ResourceAccess::Write);
    }
    let &(local_size, grid) = src.physical.geometry.get(name).ok_or_else(|| invalid("compute geometry"))?;
    serial_stage(module, &shader_name, owner, local_size, grid);
    let entry = EntryPoint {
        id,
        name: shader_name.clone(),
        execution_model: ExecutionModel::Compute { local_size },
        body: builder.finish()?,
        parameter_inputs: (0..inputs.len()).map(|i| vec![i]).collect(),
        inputs,
        outputs,
        storage_bindings,
        stage_descriptor_storage_accesses: accesses.clone(),
        pipeline_storage_accesses: accesses,
        span: Span::generated(),
    };
    let mut associations = vec![vec![]; index];
    associations.push(vec![entry.id]);
    module
        .publish_implicit_bindings(&[&entry], &associations, |_| owner)
        .map_err(|e| OptimizeError::Output(e.to_string()))?;
    let Pipeline::Compute(pipeline) = &mut module.pipelines[index] else {
        return Err(invalid("compute pipeline"));
    };
    let stage = &mut pipeline.stages[0];
    for (i, b) in pipeline.bindings.iter().enumerate() {
        if let Some((set, slot)) = b.slot() {
            if let Some(access) = entry.stage_descriptor_storage_accesses.get(&BindingRef::new(set, slot)) {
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
    reconcile_storage_binding_access(&mut pipeline.bindings, pipeline.stages.iter().map(|s| &s.uses));
    Ok(entry.into_shader())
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
