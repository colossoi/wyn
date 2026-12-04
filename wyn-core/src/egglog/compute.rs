//! Emit compute entries and publish their storage and source result bindings.
use super::destinations::Traversal;
use super::extract::{invalid, Decode};
use super::graphics::{bind_inputs, input};
use super::values::{lower_region_with_arrays, serial_range, ArrayPlace, Destination};
use super::OptimizeError;
use crate::ast::Span;
use crate::flow::ExecutionModel;
use crate::host::ScalarExpr;
use crate::host::{
    Access, ComputePipeline, ComputeStage, DispatchSize, Expr, ModuleInterface, Pipeline, ResultKind,
    ResultShape, SourceResultBinding,
};
use crate::interface::publish::{
    reconcile_storage_binding_access, EntryOutput, EntryPoint, ModuleInterfacePublish, OutputHost,
};
use crate::interface::results::result_layout_with_storage;
use crate::interface::{BindingExposure, EntryOutputKind};
use crate::op::OpTag;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, EntryPoint as ShaderEntry, InstKind, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{BindingRef, EntryId, LookupMap, ResourceAccess};
use egglog_engine::TermId;
use memory::{bytes, view, Arrays};
use std::num::NonZeroU32;

pub(super) mod memory;

fn direct_result(src: &Decode<'_>, mut term: TermId) -> Result<TermId, OptimizeError> {
    while let ("TupleProj", [_, tuple, index]) = src.app(term)? {
        let ("Tuple", [_, fields]) = src.app(*tuple)? else {
            break;
        };
        term = *src.vector(*fields)?.get(src.usize(*index)?).ok_or_else(|| invalid("output field"))?;
    }
    Ok(term)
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
) -> Result<ShaderEntry, OptimizeError> {
    let launch = src.launch(name)?;
    if !matches!(launch.traversal, Traversal::SerialRange) || launch.width != 1 || launch.groups != 1 {
        return Err(invalid("serial kernel launch"));
    }
    let inputs = src.vector(inputs)?.iter().map(|t| input(src, *t)).collect::<Result<Vec<_>, _>>()?;
    let (params, body) = src.function_body(expr)?;
    let mut builder = FuncBuilder::new(inputs.iter().map(|i| i.ty.clone()).collect(), types::unit());
    let (locals, mut accesses) = bind_inputs(src, &mut builder, &inputs, &params, body)?;
    let (_, _, ret) = src.region_parts(body)?;
    let mut arrays = Arrays {
        inputs,
        outputs: Default::default(),
        capacities: Default::default(),
        scratch: vec![],
        next: *next,
    };
    let mut slots = Vec::new();
    let fields = src.vector(outputs)?;
    for (i, &slot) in fields.iter().enumerate() {
        let ("StorageOutput", [ty, set, binding, aliases]) = src.app(slot)? else {
            return Err(invalid("storage result"));
        };
        let binding = BindingRef::new(src.u32(*set)?, src.u32(*binding)?);
        let ty = src.ty(*ty)?;
        let field = if fields.len() == 1 {
            Some(ret)
        } else if let ("Tuple", [_, xs]) = src.app(ret)? {
            src.vector(*xs)?.get(i).copied()
        } else {
            None
        };
        if let Some(field) = field {
            if let ("Result", [event, _]) = src.app(direct_result(src, field)?)? {
                if types::strip_existentials(&ty).elem_type().is_some() {
                    arrays.outputs.entry(*event).or_insert(binding);
                }
            }
        }
        slots.push((ty, binding, *aliases));
    }
    let result = lower_region_with_arrays(
        src,
        body,
        &mut builder,
        locals,
        Destination::Virtual,
        Some(launch.traversal),
        Some(&mut arrays),
    )?;
    let index = module.pipelines.len();
    let mut outputs = Vec::new();
    let n = slots.len();
    for (i, (ty, binding, aliases)) in slots.into_iter().enumerate() {
        let aggregate = result.ok_or_else(|| invalid("compute return value"))?;
        let value = if n == 1 {
            aggregate
        } else {
            let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), types) =
                builder.func().value_ref_type(aggregate)
            else {
                return Err(invalid("entry result product"));
            };
            let ty = types.get(i).ok_or_else(|| invalid("result field"))?.clone();
            builder
                .push_inst(
                    InstKind::Op {
                        tag: OpTag::Project { index: i as u32 },
                        operands: vec![aggregate],
                    },
                    ty,
                )?
                .into()
        };
        let physical = builder.func().value_ref_type(value);
        let (count, length, shape) =
            if let Some(element) = physical.elem_type().filter(|_| physical.array_variant().is_some()) {
                let source = types::array_view_buffer(&physical);
                let (count, len) = if let Some(source) = source {
                    let count = arrays.capacity(source, element)?;
                    let len = builder
                        .push_inst(
                            InstKind::Op {
                                tag: OpTag::StorageViewLen,
                                operands: vec![value],
                            },
                            Type::Constructed(TypeName::UInt(32), vec![]),
                        )?
                        .into();
                    (count, len)
                } else if let Some(Type::Constructed(TypeName::Size(n), _)) = physical.array_size() {
                    let n = u32::try_from(*n).map_err(|_| invalid("result extent"))?;
                    (ScalarExpr::U32(n), ValueRef::Const(ConstantValue::U32(n)))
                } else {
                    return Err(invalid("compute result array backing"));
                };
                if source != Some(binding) {
                    let dest = view(&mut builder, binding, element, len)?;
                    serial_range(&mut builder, len, |b, idx| {
                        let item = ArrayPlace::Value(value).read(b, idx, element)?;
                        let place = ArrayPlace::Value(dest).at(b, idx, element)?;
                        b.push_void_inst(InstKind::Store { place, value: item })?;
                        Ok(())
                    })?;
                }
                let length = bytes(count.clone(), element)?;
                let shape = ResultShape::Rectangular(vec![Expr::Scalar(count.clone())]);
                (count, length, shape)
            } else {
                let one = ValueRef::Const(ConstantValue::U32(1));
                let dest = view(&mut builder, binding, &physical, one)?;
                let place = ArrayPlace::Value(dest).at(
                    &mut builder,
                    ValueRef::Const(ConstantValue::U32(0)),
                    &physical,
                )?;
                builder.push_void_inst(InstKind::Store { place, value })?;
                (
                    ScalarExpr::I32(1),
                    bytes(ScalarExpr::I32(1), &physical)?,
                    ResultShape::default(),
                )
            };
        outputs.push(EntryOutput {
            ty: ty.clone(),
            kind: EntryOutputKind::Storage {
                exposure: BindingExposure::Host(binding),
            },
            host: OutputHost {
                length: Some(length),
                elements: Some((index, Expr::Scalar(count))),
                target: None,
            },
        });
        accesses.insert(binding, ResourceAccess::Write);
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
                layout: result_layout_with_storage(&ty, &ty),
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
        accesses.insert(scratch.binding, ResourceAccess::ReadWrite);
    }
    // A result can also feed a later calculation in this invocation. Its descriptor
    // must allow the loads, even when the source declaration only exposes an output.
    let mut backing = LookupMap::default();
    for inst in builder.func().insts.values() {
        if let InstKind::ViewIndex { view, result, .. } = &inst.data {
            if let Some(binding) = types::array_view_buffer(&builder.func().value_ref_type(*view)) {
                backing.insert(*result, binding);
            }
        }
    }
    for inst in builder.func().insts.values() {
        if let InstKind::Load { place } = &inst.data {
            if let Some(binding) = backing.get(place) {
                accesses
                    .entry(*binding)
                    .and_modify(|access| *access = access.merge(ResourceAccess::Read))
                    .or_insert(ResourceAccess::Read);
            }
        }
    }
    *next = arrays.next;
    let entry = EntryPoint {
        id,
        name: name.into(),
        execution_model: ExecutionModel::Compute {
            local_size: (1, 1, 1),
        },
        body: builder.finish()?,
        parameter_inputs: (0..arrays.inputs.len()).map(|i| vec![i]).collect(),
        inputs: arrays.inputs,
        outputs,
        storage_bindings: arrays.scratch,
        stage_descriptor_storage_accesses: accesses.clone(),
        pipeline_storage_accesses: accesses,
        span: Span::generated(),
    };
    module.pipelines.push(Pipeline::Compute(ComputePipeline {
        stages: vec![ComputeStage {
            entry_point: name.into(),
            owner: owner.into(),
            workgroup_size: (1, 1, 1),
            dispatch_size: DispatchSize::Fixed {
                x: 1,
                y: 1,
                z: 1,
                explicit: true,
            },
            dependencies: vec![],
            uses: Default::default(),
        }],
        bindings: vec![],
        default_total_threads: NonZeroU32::new(1),
    }));
    let mut associations = vec![vec![]; index];
    associations.push(vec![id]);
    module
        .publish_implicit_bindings(&[&entry], &associations, |_| owner)
        .map_err(|e| OptimizeError::Output(e.to_string()))?;
    let Pipeline::Compute(pipeline) = &mut module.pipelines[index] else {
        return Err(invalid("compute pipeline"));
    };
    for (i, b) in pipeline.bindings.iter().enumerate() {
        if let Some((set, slot)) = b.slot() {
            if let Some(access) = entry.stage_descriptor_storage_accesses.get(&BindingRef::new(set, slot)) {
                pipeline.stages[0].uses.record(
                    i,
                    match access {
                        ResourceAccess::Read => Access::ReadOnly,
                        ResourceAccess::Write => Access::WriteOnly,
                        ResourceAccess::ReadWrite => Access::ReadWrite,
                    },
                );
            }
        }
    }
    reconcile_storage_binding_access(&mut pipeline.bindings, pipeline.stages.iter().map(|s| &s.uses));
    Ok(entry.into_shader())
}
