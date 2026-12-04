//! Extract host-visible entries and lower their bodies into destination-passing SSA.
use super::destinations::Representation;
use super::extract::{CallableFunction, Decode, extract_program, invalid};
use super::{HostPrepared, OptimizeError, Program};
use crate::ast::Span;
use crate::flow::ExecutionModel;
use crate::host::{
    Access, Binding, BufferLen, BufferUsage, ComputePipeline, ComputeStage, DispatchSize, Expr, FrameGraph,
    ModuleInterface, Pipeline, ResultKind, ResultShape, SourceResultBinding,
};
use crate::interface::results::result_layout_with_storage;
use crate::interface::{
    BindingExposure, EntryInput, EntryInputKind, EntryOutput, EntryOutputKind, StorageAccess,
};
use crate::op::{OpTag, PureViewSource};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::context::BackendGlobal;
use crate::ssa::stage::Elaborated;
use crate::ssa::types::{ConstantValue, EntryPoint, Function, InstKind, Terminator, ValueRef};
use crate::types::{self, TypeExt};
use crate::{BindingRef, CodegenTarget, FunctionId, LookupMap, ResourceAccess};
use egglog_engine::{CommandOutput, TermId};
use std::num::NonZeroU32;
use wyn_base::{IdSource, timing};

mod compute;
mod graphics;
mod values;

pub(super) use values::{Destination, lower_region};

enum ComputeBody {
    Empty,
    Unit(TermId),
    Scalar(TermId),
    Array {
        symbol: TermId,
        input: TermId,
        region: TermId,
    },
}

pub fn to_ssa(program: Program<HostPrepared>, target: CodegenTarget) -> Result<Elaborated, OptimizeError> {
    // One minimum-cost extraction over all ProgramEntry rows, sharing the term DAG.
    let mut ids = IdSource::new();
    if log::log_enabled!(target: "wyn_core::egglog::tables", log::Level::Debug) {
        if let CommandOutput::PrintAllFunctionsSize(rows) = program.graph.print_size(None)? {
            for (name, size) in rows {
                log::debug!(target: "wyn_core::egglog::tables", "{name} {size}");
            }
        }
    }
    let extracted = timing::time("egglog / extract entries", || extract_program(&program.graph))?;
    let _lower = timing::span("egglog / lower entries to SSA");
    let src = Decode {
        dag: &extracted.dag,
        spans: &extracted.spans,
        types: &program.types,
        graph: &program.graph,
        definitions: &extracted.definitions,
        callables: &Default::default(),
        reused_partials: &extracted.reused_partials,
        physical: &extracted.physical,
    };
    if extracted.entries.is_empty() {
        return Err(OptimizeError::Output("program has no entries".into()));
    }
    let mut function_ids = IdSource::new();
    let (mut functions, callables) = lower_callable_functions(
        &src,
        &extracted.linked_definitions,
        &extracted.outlined_definitions,
        &mut function_ids,
    )?;
    let src = Decode {
        callables: &callables,
        ..src
    };
    let mut bodies = Vec::with_capacity(extracted.entries.len());
    let mut graphics = Vec::new();
    let mut draw_lengths = LookupMap::default();
    let mut pipeline = ModuleInterface::default();
    let mut entries = Vec::new();
    let mut next_binding = 0;
    program.graph.function_entries("FirstScratchBinding", |r| {
        next_binding = program.graph.value_to_base::<i64>(r.output) as u32
    })?;
    for &entry in &extracted.entries {
        let ("EntryDef", [name, body]) = src.app(entry)? else {
            return Err(invalid("entry definition"));
        };
        let name = src.text(*name)?;
        if src.app(*body)?.0 == "BufferBody" {
            log::trace!("extracted array entry {}", src.dag.to_string(entry));
        }
        let result = match src.app(*body)? {
            ("EmptyBody", []) => ComputeBody::Empty,
            ("ReturnBody", [region]) => ComputeBody::Scalar(*region),
            ("UnitBody", [region]) => ComputeBody::Unit(*region),
            ("BufferBody", [symbol, input, region]) => ComputeBody::Array {
                symbol: *symbol,
                input: *input,
                region: *region,
            },
            ("KernelBody", [owner, inputs, outputs, expr]) => {
                log::trace!("extracted compute entry {}", src.dag.to_string(entry));
                graphics::publish(std::mem::take(&mut graphics), &mut pipeline, &mut entries)?;
                entries.extend(
                    compute::lower(
                        &src,
                        entry,
                        name,
                        src.text(*owner)?,
                        *inputs,
                        *outputs,
                        *expr,
                        &mut ids,
                        &mut pipeline,
                        &mut next_binding,
                        &mut draw_lengths,
                    )
                    .map_err(|e| OptimizeError::Output(format!("{name}: {e}")))?,
                );
                continue;
            }
            (stage @ ("VertexBody" | "FragmentBody"), [interface, expr]) => {
                if stage == "VertexBody" {
                    log::trace!("extracted vertex {}", src.dag.to_string(entry));
                }
                graphics.push(graphics::lower(
                    &src,
                    name,
                    stage,
                    *interface,
                    *expr,
                    ids.next_id(),
                )?);
                continue;
            }
            _ => return Err(invalid("entry body")),
        };
        bodies.push((name, result));
    }
    bodies.sort_unstable_by_key(|(name, _)| *name);

    for (name, result) in bodies {
        let mut builder = FuncBuilder::new(vec![], types::unit());
        let mut inputs = Vec::new();
        let launch = src.launch(name)?;
        log::trace!(
            "launch {name}: {} groups of {}, {:?}",
            launch.groups,
            launch.width,
            launch.traversal
        );
        let mut outputs = Vec::new();
        let mut bindings = Vec::new();
        let mut uses = crate::host::StageBindingUses::default();
        let mut accesses = crate::LookupMap::default();
        if let ComputeBody::Unit(region) = result {
            let (_, _, result) = src.region_parts(region)?;
            if !matches!(src.app(result)?, ("UnitLit", [])) {
                return Err(invalid("unit entry result"));
            }
            lower_region(
                &src,
                region,
                &mut builder,
                Default::default(),
                Destination::Discard,
                Some(launch.traversal),
            )?;
        }
        if matches!(result, ComputeBody::Scalar(_) | ComputeBody::Array { .. }) {
            let Representation::Buffer { mut binding, length } = src.entry_output(name)? else {
                return Err(invalid("compute output buffer"));
            };
            let borrowed = src.borrowed_entry_output(name, 0)?;
            let (output_ty, shape) = match result {
                ComputeBody::Array {
                    symbol,
                    input,
                    region,
                } => {
                    let ("ShaderParam", [input_name, ty, storage]) = src.app(input)? else {
                        return Err(invalid("array parameter"));
                    };
                    let ("StorageInput", [set, slot]) = src.app(*storage)? else {
                        return Err(invalid("array input binding"));
                    };
                    let input_binding = BindingRef::new(src.u32(*set)?, src.u32(*slot)?);
                    let input_name = src.text(*input_name)?;
                    let sym = src.symbol(symbol)?;
                    let (access, storage_access, resource_access) = if borrowed == Some(sym) {
                        binding = input_binding;
                        (
                            Access::ReadWrite,
                            StorageAccess::ReadWrite,
                            ResourceAccess::ReadWrite,
                        )
                    } else {
                        (Access::ReadOnly, StorageAccess::ReadOnly, ResourceAccess::Read)
                    };
                    let ty = src.ty(*ty)?;
                    let Some(size) = ty.array_size() else {
                        return Err(invalid("map input size"));
                    };
                    let view_ty = types::view_array_with_size(
                        &types::i32(),
                        size.clone(),
                        types::buffer_tag(input_binding),
                    );
                    builder = FuncBuilder::new(vec![view_ty.clone()], types::unit());
                    inputs.push(EntryInput {
                        name: input_name.into(),
                        ty: view_ty,
                        host: (),
                        kind: EntryInputKind::Storage {
                            exposure: BindingExposure::Host(input_binding),
                            access: storage_access,
                        },
                    });
                    let source = buffer_view(&mut builder, input_binding, length)?;
                    let params = [(sym, source)].into_iter().collect();
                    let out = buffer_view(&mut builder, binding, length)?;
                    lower_region(
                        &src,
                        region,
                        &mut builder,
                        params,
                        Destination::Buffer(out),
                        Some(launch.traversal),
                    )?;
                    bindings.push(buffer(
                        input_name.into(),
                        input_binding,
                        length,
                        access.clone(),
                        BufferUsage::Input,
                    ));
                    uses.record(0, access);
                    accesses.insert(input_binding, resource_access);
                    (
                        types::sized_array(length as usize, types::i32()),
                        ResultShape::Rectangular(vec![Expr::Integer(i64::from(length))]),
                    )
                }
                ComputeBody::Scalar(region) if length == 1 => {
                    functions.push(scalar_result(
                        name,
                        &src,
                        region,
                        function_ids.next_id(),
                        binding,
                        &mut builder,
                    )?);
                    (types::i32(), ResultShape::default())
                }
                _ => return Err(invalid("compute result layout")),
            };
            if src.draws_use_output_length(name, 0)? {
                draw_lengths.insert(
                    binding,
                    (pipeline.pipelines.len(), Expr::Integer(i64::from(length))),
                );
            }
            if borrowed.is_none() {
                outputs.push(EntryOutput {
                    ty: output_ty.clone(),
                    host: (),
                    kind: EntryOutputKind::Storage {
                        exposure: BindingExposure::Host(binding),
                    },
                });
                uses.record(bindings.len(), Access::WriteOnly);
                bindings.push(buffer(
                    format!("{name}_output"),
                    binding,
                    length,
                    Access::WriteOnly,
                    BufferUsage::Output,
                ));
                accesses.insert(binding, ResourceAccess::Write);
            }
            pipeline.source_results.push(SourceResultBinding {
                entry: name.to_owned(),
                name: name.to_owned(),
                kind: ResultKind::Value,
                layout: result_layout_with_storage(&output_ty, &output_ty),
                shape,
                result: 0,
                pipeline_index: pipeline.pipelines.len(),
                set: binding.set,
                binding: binding.binding,
            });
        }
        builder.terminate(Terminator::Return(None))?;
        let body = builder.finish()?;
        let local_size = (launch.width, 1, 1);
        let shader_name = if matches!(result, ComputeBody::Array { .. }) {
            format!("{name}_compute")
        } else {
            name.to_owned()
        };
        pipeline.pipelines.push(Pipeline::Compute(ComputePipeline {
            stages: vec![ComputeStage {
                entry_point: shader_name.clone(),
                owner: name.to_owned(),
                workgroup_size: local_size,
                dispatch_size: DispatchSize::Fixed {
                    x: launch.groups,
                    y: 1,
                    z: 1,
                    explicit: false,
                },
                dependencies: vec![],
                uses,
            }],
            bindings,
            default_total_threads: launch.groups.checked_mul(launch.width).and_then(NonZeroU32::new),
        }));
        entries.push(EntryPoint {
            id: ids.next_id(),
            name: shader_name,
            body,
            execution_model: ExecutionModel::Compute { local_size },
            parameter_inputs: (0..inputs.len()).map(|i| vec![i]).collect(),
            inputs,
            outputs,
            storage_bindings: vec![],
            stage_descriptor_storage_accesses: accesses.clone(),
            pipeline_storage_accesses: accesses,
            span: Span::generated(),
        });
    }
    graphics::publish(graphics, &mut pipeline, &mut entries)?;
    graphics::publish_draw_lengths(&mut pipeline, &draw_lengths);
    connect_stage_buffers(&mut pipeline)?;

    drop(_lower);
    if std::env::var_os("WYN_EGGLOG_PROFILE").is_some() {
        super::loop_benchmark::measure_extraction(&program)?;
    }
    if std::env::var_os("WYN_EGGLOG_SSA_READOUT").is_some() {
        super::loop_benchmark::measure_ssa(&src);
    }
    Ok(Elaborated::from_parts(
        functions,
        entries,
        BackendGlobal { pipeline, target },
    ))
}

fn lower_callable_functions(
    src: &Decode<'_>,
    externs: &[TermId],
    outlined: &LookupMap<TermId, String>,
    ids: &mut IdSource<FunctionId>,
) -> Result<(Vec<Function>, LookupMap<TermId, CallableFunction>), OptimizeError> {
    let mut declarations = Vec::with_capacity(externs.len() + outlined.len());
    let mut callables = LookupMap::default();
    let mut symbols = externs
        .iter()
        .chain(outlined.keys())
        .map(|&sym| Ok((src.symbol(sym)?.0, sym)))
        .collect::<Result<Vec<_>, OptimizeError>>()?;
    symbols.sort_unstable();
    for (_, sym) in symbols {
        let Some(&definition) = src.definitions.get(&sym) else {
            return Err(invalid("callable function definition"));
        };
        let head = src.app(src.pure_result(definition)?)?;
        let (ty, name, linkage_name) = match (outlined.get(&sym), head) {
            (Some(name), ("Lambda", [ty, _, _])) => (*ty, name.clone(), None),
            (None, ("Extern", [ty, name])) => {
                let name = src.text(*name)?.to_owned();
                (*ty, name.clone(), Some(name))
            }
            _ => return Err(invalid("callable function declaration")),
        };
        let (params, result) = types::extract_function_signature(&src.ty(ty)?);
        callables.insert(
            sym,
            CallableFunction {
                id: ids.next_id(),
                external_abi: linkage_name.is_some(),
                params,
                result,
            },
        );
        declarations.push((sym, definition, name, linkage_name));
    }

    let src = Decode {
        callables: &callables,
        ..*src
    };
    let mut functions = Vec::with_capacity(declarations.len());
    for (sym, definition, name, linkage_name) in declarations {
        let Some(callable) = callables.get(&sym) else {
            return Err(invalid("callable function signature"));
        };
        let mut builder = FuncBuilder::new(callable.params.clone(), callable.result.clone());
        if callable.external_abi {
            builder.terminate(Terminator::Unreachable)?;
        } else {
            let (binders, region) = src.function_body(definition)?;
            if callable.params.len() != binders.len() {
                return Err(invalid("outlined function parameter arity"));
            }
            let locals = binders
                .into_iter()
                .enumerate()
                .map(|(index, (param, _))| (param, builder.get_param(index).into()))
                .collect();
            let Some(value) = lower_region(&src, region, &mut builder, locals, Destination::Virtual, None)?
            else {
                return Err(invalid("outlined function result"));
            };
            builder.terminate(Terminator::Return(Some(value)))?;
        }
        functions.push(Function {
            id: callable.id,
            name,
            body: builder.finish()?,
            span: Span::generated(),
            linkage_name,
        });
    }
    Ok((functions, callables))
}

// A pinned input that reads an earlier result of the same source entry refers to the
// producer's allocation. Preserve that identity for both descriptors and indirect draws.
fn connect_stage_buffers(pipeline: &mut ModuleInterface) -> Result<(), OptimizeError> {
    let mut producers = LookupMap::default();
    for stage in &mut pipeline.pipelines {
        let (owner, bindings) = match stage {
            Pipeline::Compute(p) => (p.stages[0].owner.as_str(), &mut p.bindings),
            Pipeline::Graphics(p) => (p.stages[0].owner.as_str(), &mut p.bindings),
        };
        for binding in bindings {
            if let Binding::StorageBuffer {
                set,
                binding,
                name,
                resource,
                usage,
                ..
            } = binding
            {
                let key = (owner.to_owned(), BindingRef::new(*set, *binding));
                match usage {
                    BufferUsage::Output => {
                        let producer = resource.clone().unwrap_or_else(|| name.clone());
                        producers.insert(key, producer);
                    }
                    BufferUsage::Input => {
                        if let Some(producer) = producers.get(&key) {
                            *resource = Some(producer.clone());
                            *usage = BufferUsage::Intermediate;
                        }
                    }
                    _ => (),
                }
            }
        }
    }
    let mut frame_graph =
        FrameGraph::from_selected_pipelines(&pipeline.pipelines, &[]).map_err(OptimizeError::Output)?;
    // Concrete aliases are known here, including reads between writes to a render target.
    let mut writers = LookupMap::<(&str, usize), usize>::default();
    let mut readers = LookupMap::<(&str, usize), Vec<usize>>::default();
    for index in 0..frame_graph.passes.len() {
        let pass = &frame_graph.passes[index];
        let owner = match &pipeline.pipelines[pass.pipeline_index] {
            Pipeline::Compute(compute) => compute.stages[pass.stage_index].owner.as_str(),
            Pipeline::Graphics(graphics) => {
                graphics.stages.first().ok_or_else(|| invalid("draw stage"))?.owner.as_str()
            }
        };
        let mut before = Vec::new();
        for access in &pass.reads {
            let key = (owner, access.resource);
            if let Some(&writer) = writers.get(&key) {
                before.push(writer);
            }
            readers.entry(key).or_default().push(index);
        }
        for access in &pass.writes {
            let key = (owner, access.resource);
            if let Some(writer) = writers.insert(key, index).filter(|&writer| writer != index) {
                before.push(writer);
            }
            before.extend(
                readers.remove(&key).unwrap_or_default().into_iter().filter(|&reader| reader != index),
            );
        }
        let dependencies = &mut frame_graph.passes[index].depends_on;
        dependencies.extend(before);
        dependencies.sort_unstable();
        dependencies.dedup();
    }
    pipeline.frame_graph = frame_graph;
    Ok(())
}

// The value function evaluates the extracted region. Its compute entry writes the host destination.
fn scalar_result(
    name: &str,
    src: &Decode<'_>,
    region: TermId,
    id: FunctionId,
    binding: BindingRef,
    entry: &mut FuncBuilder,
) -> Result<Function, OptimizeError> {
    let mut function = FuncBuilder::new(vec![], types::i32());
    let Some(value) = lower_region(
        src,
        region,
        &mut function,
        Default::default(),
        Destination::Virtual,
        None,
    )?
    else {
        return Err(invalid("i32 result"));
    };
    function.terminate(Terminator::Return(Some(value)))?;
    let result = entry.push_inst(
        InstKind::Op {
            tag: OpTag::Call(id),
            operands: vec![],
        },
        types::i32(),
    )?;
    let view = buffer_view(entry, binding, 1)?;
    let slot = entry.new_place(types::i32());
    entry.push_void_inst(InstKind::ViewIndex {
        view,
        index: ValueRef::Const(ConstantValue::I32(0)),
        result: slot,
    })?;
    entry.push_void_inst(InstKind::Store {
        place: slot,
        value: result.into(),
    })?;
    Ok(Function {
        id,
        name: format!("{name}_result"),
        body: function.finish()?,
        span: Span::generated(),
        linkage_name: None,
    })
}

fn buffer(name: String, binding: BindingRef, length: u32, access: Access, usage: BufferUsage) -> Binding {
    Binding::StorageBuffer {
        set: binding.set,
        binding: binding.binding,
        access,
        usage,
        name,
        resource: None,
        length: Some(BufferLen::Fixed {
            bytes: u64::from(length) * 4,
        }),
        members: vec![],
    }
}

fn buffer_view(
    builder: &mut FuncBuilder,
    binding: BindingRef,
    length: u32,
) -> Result<ValueRef, OptimizeError> {
    let view = builder.push_inst(
        InstKind::Op {
            tag: OpTag::StorageView(PureViewSource::Storage(binding)),
            operands: vec![
                ValueRef::Const(ConstantValue::U32(0)),
                ValueRef::Const(ConstantValue::U32(length)),
            ],
        },
        types::view_array_of(&types::i32(), types::buffer_tag(binding)),
    )?;
    Ok(view.into())
}
