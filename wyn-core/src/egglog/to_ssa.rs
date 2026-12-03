//! Extract host-visible entries and lower their bodies into destination-passing SSA.
use super::extract::{invalid, Decode};
use super::values::lower_region;
use super::{graphics, HostPrepared, OptimizeError, Program};
use crate::ast::Span;
use crate::flow::ExecutionModel;
use crate::host::{
    Access, Binding, BufferLen, BufferUsage, ComputePipeline, ComputeStage, DispatchSize, FrameGraph,
    ModuleInterface, Pipeline, ResultKind, ResultLayout, ResultScalar, SourceResultBinding,
};
use crate::interface::lowering::AUTO_STORAGE_SET;
use crate::interface::{BindingExposure, EntryOutput, EntryOutputKind};
use crate::op::{OpTag, PureViewSource};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::context::BackendGlobal;
use crate::ssa::stage::Elaborated;
use crate::ssa::types::{ConstantValue, EntryPoint, Function, InstKind, Terminator, ValueRef};
use crate::{types, BindingRef, CodegenTarget, FunctionId, ResourceAccess};
use egglog_engine::{CommandOutput, TermId};
use std::num::NonZeroU32;
use wyn_base::{timing, IdSource};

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
    let (rows, _, dag) = timing::time("egglog / extract entries", || {
        program.graph.function_to_dag("ProgramEntry", usize::MAX, false)
    })?;
    drop(program.graph);
    let src = Decode(&dag, &program.types);
    if rows.is_empty() {
        return Err(OptimizeError::Output("program has no entries".into()));
    }
    let mut bodies = Vec::with_capacity(rows.len());
    let mut graphics = Vec::new();
    for row in rows {
        let ("ProgramEntry", [entry]) = src.app(row)? else {
            return Err(invalid("entry"));
        };
        let ("EntryDef", [name, body]) = src.app(*entry)? else {
            return Err(invalid("entry definition"));
        };
        let name = src.text(*name)?;
        let result = match src.app(*body)? {
            ("EmptyBody", []) | ("StubBody", [_]) => None,
            ("ReturnBody", [region]) => Some((*region, true)),
            ("UnitBody", [region]) => Some((*region, false)),
            (stage @ ("VertexBody" | "FragmentStub"), [interface, expr]) => {
                if stage == "VertexBody" {
                    log::trace!("extracted vertex {}", dag.to_string(row));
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
    let mut binding_ids = IdSource::new();
    for (name, result) in bodies {
        let mut builder = FuncBuilder::new(vec![], types::unit());
        let mut outputs = Vec::new();
        let mut bindings = Vec::new();
        let mut uses = crate::host::StageBindingUses::default();
        let mut accesses = crate::LookupMap::default();
        if let Some((region, false)) = result {
            if lower_region(&src, region, &mut builder, Default::default())?.is_some() {
                return Err(invalid("unit entry result"));
            }
        }
        if let Some((region, true)) = result {
            let binding = BindingRef::new(AUTO_STORAGE_SET, binding_ids.next_id());
            functions.push(scalar_result(
                name,
                &src,
                region,
                function_ids.next_id(),
                binding,
                &mut builder,
            )?);
            outputs.push(EntryOutput {
                ty: types::i32(),
                host: (),
                kind: EntryOutputKind::Storage {
                    exposure: BindingExposure::Host(binding),
                },
            });
            bindings.push(Binding::StorageBuffer {
                set: binding.set,
                binding: binding.binding,
                access: Access::WriteOnly,
                usage: BufferUsage::Output,
                name: format!("{name}_output"),
                resource: None,
                length: Some(BufferLen::Fixed { bytes: 4 }),
                members: vec![],
            });
            uses.record(0, Access::WriteOnly);
            accesses.insert(binding, ResourceAccess::Write);
            pipeline.source_results.push(SourceResultBinding {
                entry: name.to_owned(),
                name: name.to_owned(),
                kind: ResultKind::Value,
                layout: ResultLayout::Scalar(ResultScalar::I32),
                shape: Default::default(),
                result: 0,
                pipeline_index: pipeline.pipelines.len(),
                set: binding.set,
                binding: binding.binding,
            });
        }
        builder.terminate(Terminator::Return(None))?;
        let body = builder.finish()?;
        let local_size = (1, 1, 1);
        pipeline.pipelines.push(Pipeline::Compute(ComputePipeline {
            stages: vec![ComputeStage {
                entry_point: name.to_owned(),
                owner: name.to_owned(),
                workgroup_size: local_size,
                dispatch_size: DispatchSize::Fixed {
                    x: 1,
                    y: 1,
                    z: 1,
                    explicit: false,
                },
                dependencies: vec![],
                uses,
            }],
            bindings,
            default_total_threads: NonZeroU32::new(1),
        }));
        entries.push(EntryPoint {
            id: ids.next_id(),
            name: name.to_owned(),
            body,
            execution_model: ExecutionModel::Compute { local_size },
            inputs: vec![],
            parameter_inputs: vec![],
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
    let literal = |n| ValueRef::Const(ConstantValue::I32(n));
    let mut function = FuncBuilder::new(vec![], types::i32());
    let Some(value) = lower_region(src, region, &mut function, Default::default())? else {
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
    let view = entry.push_inst(
        InstKind::Op {
            tag: OpTag::StorageView(PureViewSource::Storage(binding)),
            operands: vec![literal(0), literal(1)],
        },
        types::view_array_of(&types::i32(), types::buffer_tag(binding)),
    )?;
    let slot = entry.new_place(types::i32());
    entry.push_void_inst(InstKind::ViewIndex {
        view: view.into(),
        index: literal(0),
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
