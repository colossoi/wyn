//! Emit unfused compute traversals in region order and publish their storage and logical shapes.
use super::graphics::{bind_inputs, compute_output_name, input};
use super::values::{read_element, ScalarScope};
use crate::ast::Span;
use crate::egglog::extract::{event_number, invalid, Decode};
use crate::egglog::OptimizeError;
use crate::flow::ExecutionModel;
use crate::host::{
    Access, ComputePipeline, ComputeStage, DispatchSize, Expr, InitialContents, ModuleInterface, Pipeline,
    ResultKind, ResultShape, ScalarExpr, ScalarSource, ScalarTask, ScalarType, SourceResultBinding,
};
use crate::interface::lowering::AUTO_STORAGE_SET;
use crate::interface::publish::{
    reconcile_storage_binding_access, EntryInput, EntryOutput, EntryPoint, ModuleInterfacePublish,
    OutputHost, StorageBindingDecl, StorageHost,
};
use crate::interface::results::result_layout_with_storage;
use crate::interface::{BindingExposure, EntryOutputKind, StorageRole};
use crate::op::OpTag;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::storage_value_type;
use crate::ssa::types::{ConstantValue, EntryPoint as ShaderEntry, InstKind, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, EntryId, LookupMap, ResourceAccess};
use egglog_engine::{Read, TermId};
use memory::{bytes, view};
use std::num::NonZeroU32;

mod array_loop;
mod extent;
mod iteration;
mod memory;
use iteration::{emit, publish_value};

// Runtime storage buffers can reserve a physical element even for an empty logical input.
// Use the same host length for the loop bound and the published shape.
fn device_width(
    builder: &mut FuncBuilder,
    count: &ScalarExpr,
    stage: &str,
    module: &mut ModuleInterface,
    next: &mut u32,
) -> Result<(ValueRef, Vec<StorageBindingDecl>), OptimizeError> {
    if let ScalarExpr::U32(n) = count {
        return Ok((ValueRef::Const(ConstantValue::U32(*n)), vec![]));
    }
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let binding = BindingRef::new(AUTO_STORAGE_SET, *next);
    let Some(after) = next.checked_add(1) else {
        return Err(invalid("available storage binding"));
    };
    *next = after;
    let table = view(builder, binding, &uint, ValueRef::Const(ConstantValue::U32(1)))?;
    let length = read_element(builder, table, ValueRef::Const(ConstantValue::U32(0)), &uint)?;
    module.scalar_tasks.push(ScalarTask {
        stage: stage.into(),
        destination: ScalarSource::Binding {
            set: binding.set,
            binding: binding.binding,
        },
        offset: 0,
        ty: ScalarType::U32,
        value: count.clone(),
        replaces_dispatch: false,
    });
    let storage = StorageBindingDecl {
        binding,
        role: StorageRole::Intermediate,
        elem_ty: uint,
        host: StorageHost {
            initial_contents: InitialContents::Zeroed,
            logical_resource: format!("{stage}_width_{}", binding.binding),
            length: bytes(ScalarExpr::U32(1), &types::i32())?,
        },
    };
    Ok((length, vec![storage]))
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

struct Target {
    ty: Type,
    binding: BindingRef,
    aliases: Option<TermId>,
}
impl Target {
    fn element(&self) -> &Type {
        let ty = types::strip_existentials(&self.ty);
        ty.elem_type().filter(|_| ty.is_array()).unwrap_or(ty)
    }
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
    let inputs: Vec<EntryInput> =
        src.vector(inputs)?.iter().map(|id| input(src, *id)).collect::<Result<_, _>>()?;
    let mut targets = Vec::new();
    for &out in src.vector(outputs)? {
        let ("StorageOutput", [ty, set, slot, aliases]) = src.app(out)? else {
            return Err(invalid("storage output"));
        };
        targets.push(Target {
            ty: src.ty(*ty)?,
            binding: BindingRef::new(src.u32(*set)?, src.u32(*slot)?),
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
    let mut sizes = LookupMap::default();
    let mut extents = None;
    let mut storage_bindings = Vec::new();
    for (ordinal, &event) in schedule.events.iter().enumerate() {
        let site = event_number(src.dag, event.id)?;
        if let Some((value, extent, n)) = array_loop::lower(
            src,
            event,
            &scalars,
            &params,
            &inputs,
            &sizes,
            &mut builder,
            &shader_name,
            module,
            next,
            &mut storage_bindings,
        )? {
            sizes.insert(value, (extent, n));
            scalars.results.insert(site, value);
            continue;
        }
        let Some(&plan) = src.physical.traversals.get(&event.op) else {
            let value =
                match src.physical.reused_partials.get(&site).and_then(|old| scalars.results.get(old)) {
                    Some(&value) => value,
                    None => scalars.event(src, event, &mut builder)?,
                };
            scalars.results.insert(site, value);
            continue;
        };
        let ("SerialTraversal", [op]) = src.app(plan)? else {
            return Err(invalid("serial traversal"));
        };
        let returned = ordinal + 1 == schedule.events.len()
            && matches!(src.app(schedule.result)?,("Result",[id,slot]) if *id==event.id && src.number(*slot)?==0);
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
                .map(|ty| {
                    let binding = BindingRef::new(AUTO_STORAGE_SET, *next);
                    *next = next.checked_add(1).ok_or_else(|| invalid("available intermediate binding"))?;
                    Ok(Target {
                        ty,
                        binding,
                        aliases: None,
                    })
                })
                .collect::<Result<Vec<_>, OptimizeError>>()?;
            &scratch
        };
        let (results, bindings) = emit(
            src,
            *op,
            &params,
            &inputs,
            &scalars,
            &sizes,
            &mut builder,
            destinations,
            &shader_name,
            module,
            next,
        )?;
        storage_bindings.extend(bindings);
        if returned {
            extents = Some(results.into_iter().map(|(extent, _)| extent).collect::<Vec<_>>());
            continue;
        }
        let mut values = Vec::new();
        for (target, (extent, n)) in destinations.iter().zip(results) {
            let elem = target.element();
            let capacity = allocation_count(extent.capacity.clone());
            storage_bindings.push(StorageBindingDecl {
                binding: target.binding,
                role: StorageRole::Intermediate,
                elem_ty: storage_value_type(elem),
                host: StorageHost {
                    initial_contents: InitialContents::Zeroed,
                    logical_resource: format!("{shader_name}_intermediate_{}", target.binding.binding),
                    length: bytes(capacity, elem)?,
                },
            });
            let array = view(&mut builder, target.binding, elem, n)?;
            let value = if types::strip_existentials(&target.ty).is_array() {
                sizes.insert(array, (extent, n));
                array
            } else {
                read_element(&mut builder, array, ValueRef::Const(ConstantValue::U32(0)), elem)?
            };
            values.push(value);
        }
        let value = if let [value] = values.as_slice() {
            *value
        } else {
            let ty = types::tuple(values.iter().map(|v| builder.func().value_ref_type(*v)).collect());
            builder
                .push_inst(
                    InstKind::Op {
                        tag: OpTag::Tuple,
                        operands: values,
                    },
                    ty,
                )?
                .into()
        };
        scalars.results.insert(site, value);
    }
    let extents = if let Some(extents) = extents {
        extents
    } else {
        let result = scalars.value(src, schedule.result, &mut builder)?;
        publish_value(&mut builder, result, &targets, &sizes, |b, v| {
            iteration::forwarded_extent(
                b,
                v,
                &scalars,
                &params,
                &inputs,
                &shader_name,
                module,
                next,
                &mut storage_bindings,
            )
        })?
        .into_iter()
        .map(|(extent, _)| extent)
        .collect()
    };
    builder.terminate(Terminator::Return(None))?;
    if extents.len() != targets.len() {
        return Err(invalid("result extents"));
    }
    let mut outputs = Vec::new();
    for (slot, (target, extent)) in targets.iter().zip(extents).enumerate() {
        let binding = target.binding;
        let logical = types::strip_existentials(&target.ty);
        let element = target.element();
        let live = Expr::Scalar(extent.live.clone());
        let capacity = allocation_count(extent.capacity);
        let shape = if logical.is_array() {
            ResultShape::Rectangular(vec![live.clone()])
        } else {
            ResultShape::default()
        };
        let storage_ty = storage_value_type(logical);
        let output = EntryOutput {
            ty: storage_ty.clone(),
            kind: EntryOutputKind::Storage {
                exposure: BindingExposure::Host(binding),
            },
            host: OutputHost {
                length: Some(bytes(capacity, element)?),
                elements: Some((index, live.clone())),
                target: Some(compute_output_name(name, slot, targets.len() > 1)),
            },
        };
        let layout = result_layout_with_storage(&target.ty, &storage_ty);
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
                shape: shape.clone(),
                result: src.usize(*ordinal)?,
                pipeline_index: index,
                set: binding.set,
                binding: binding.binding,
            });
        }

        outputs.push(output);
    }
    for (binding, access) in builder.take_buffer_accesses() {
        accesses.entry(binding).and_modify(|old| *old = old.merge(access)).or_insert(access);
    }
    for target in &targets {
        accesses.entry(target.binding).or_insert(ResourceAccess::Write);
    }
    let local_size = (1, 1, 1);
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
    let stage = ComputeStage {
        entry_point: shader_name,
        owner: owner.into(),
        workgroup_size: local_size,
        dispatch_size: DispatchSize::Fixed {
            x: 1,
            y: 1,
            z: 1,
            explicit: true,
        },
        dependencies: vec![],
        uses: Default::default(),
    };
    module.pipelines.push(Pipeline::Compute(ComputePipeline {
        stages: vec![stage],
        bindings: vec![],
        default_total_threads: NonZeroU32::new(1),
    }));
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
