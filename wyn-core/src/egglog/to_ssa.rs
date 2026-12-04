//! Extract host-visible entries and lower their bodies into destination-passing SSA.
use super::destinations::Representation;
use super::extract::{extract_program, invalid, Decode};
use super::values::{lower_region, Destination};
use super::{graphics, HostPrepared, OptimizeError, Program};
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
use crate::{BindingRef, CodegenTarget, FunctionId, ResourceAccess};
use egglog_engine::{CommandOutput, TermId};
use std::num::NonZeroU32;
use wyn_base::{timing, IdSource};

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
        types: &program.types,
        graph: &program.graph,
        definitions: &extracted.definitions,
    };
    if extracted.entries.is_empty() {
        return Err(OptimizeError::Output("program has no entries".into()));
    }
    let mut bodies = Vec::with_capacity(extracted.entries.len());
    let mut graphics = Vec::new();
    for &entry in &extracted.entries {
        let ("EntryDef", [name, body]) = src.app(entry)? else {
            return Err(invalid("entry definition"));
        };
        let name = src.text(*name)?;
        if src.app(*body)?.0 == "BufferBody" {
            log::trace!("extracted array entry {}", src.dag.to_string(entry));
        }
        let result = match src.app(*body)? {
            ("EmptyBody", []) | ("StubBody", [_]) => ComputeBody::Empty,
            ("ReturnBody", [region]) => ComputeBody::Scalar(*region),
            ("UnitBody", [region]) => ComputeBody::Unit(*region),
            ("BufferBody", [symbol, input, region]) => ComputeBody::Array {
                symbol: *symbol,
                input: *input,
                region: *region,
            },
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
    let mut pipeline = ModuleInterface::default();
    let mut entries = Vec::with_capacity(bodies.len());
    let mut functions = Vec::new();
    let mut function_ids = IdSource::new();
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
            let Representation::Buffer { binding, length } = src.entry_output(name)? else {
                return Err(invalid("compute output buffer"));
            };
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
                            access: StorageAccess::ReadOnly,
                        },
                    });
                    let source = buffer_view(&mut builder, input_binding, length)?;
                    let params = [(src.symbol(symbol)?, source)].into_iter().collect();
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
                        Access::ReadOnly,
                        BufferUsage::Input,
                    ));
                    uses.record(0, Access::ReadOnly);
                    accesses.insert(input_binding, ResourceAccess::Read);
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
        pipeline.pipelines.push(Pipeline::Compute(ComputePipeline {
            stages: vec![ComputeStage {
                entry_point: name.to_owned(),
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
            name: name.to_owned(),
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
    pipeline.frame_graph =
        FrameGraph::from_selected_pipelines(&pipeline.pipelines, &[]).map_err(OptimizeError::Output)?;
    drop(_lower);
    if std::env::var_os("WYN_EGGLOG_PROFILE").is_some() && std::env::var_os("WYN_EGGLOG_STAGE").is_some() {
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
