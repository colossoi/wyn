//! Extract host-visible entries and lower their bodies into destination-passing SSA.
use super::{HostPrepared, OptimizeError, Program};
use crate::ast::Span;
use crate::flow::ExecutionModel;
use crate::host::{
    Access, Binding, BufferLen, BufferUsage, ComputePipeline, ComputeStage, DispatchSize, FrameGraph,
    ModuleInterface, Pipeline, ResultKind, ResultLayout, ResultScalar, SourceResultBinding,
};
use crate::interface::lowering::AUTO_STORAGE_SET;
use crate::interface::{BindingExposure, EntryOutput, EntryOutputKind};
use crate::op::{OpTag, PureViewSource};
use crate::ssa::builder::{BuilderError, FuncBuilder};
use crate::ssa::context::BackendGlobal;
use crate::ssa::stage::Elaborated;
use crate::ssa::types::{ConstantValue, EntryPoint, Function, InstKind, Terminator, ValueRef};
use crate::{types, BindingRef, CodegenTarget, FunctionId, ResourceAccess};
use egglog_engine::{ast::Literal, Term, TermDag, TermId};
use std::num::NonZeroU32;
use wyn_base::IdSource;

pub fn to_ssa(program: Program<HostPrepared>, target: CodegenTarget) -> Result<Elaborated, OptimizeError> {
    // One minimum-cost extraction over all ProgramEntry rows, sharing the term DAG.
    let (rows, _, dag) = program.graph.function_to_dag("ProgramEntry", usize::MAX, false)?;
    if rows.is_empty() {
        return Err(OptimizeError::Output("program has no entries".into()));
    }
    let mut bodies = Vec::with_capacity(rows.len());
    for row in rows {
        let [entry] = children(&dag, row, "ProgramEntry")?;
        let [name, body] = children(&dag, entry, "EntryDef")?;
        let Term::Lit(Literal::String(name)) = dag.get(name) else {
            return Err(OptimizeError::Output("expected entry name".into()));
        };
        log::trace!("extracted {}", dag.to_string(entry));
        let result = match dag.get(body) {
            Term::App(op, args) if op == "EmptyBody" && args.is_empty() => None,
            // Temporary benchmark output until this interface has destination-passing SSA lowering.
            Term::App(op, args) if op == "StubBody" && args.len() == 1 => None,
            _ => {
                let [expr] = children(&dag, body, "ReturnBody")?;
                let [number] = children(&dag, expr, "Int")?;
                let Term::Lit(Literal::Int(value)) = dag.get(number) else {
                    return Err(OptimizeError::Output("expected integer literal".into()));
                };
                Some(i32::try_from(*value).map_err(|_| OptimizeError::Unsupported("result outside i32"))?)
            }
        };
        bodies.push((name, result));
    }
    bodies.sort_unstable_by_key(|(name, _)| *name);
    let mut pipeline = ModuleInterface::default();
    let mut entries = Vec::with_capacity(bodies.len());
    let mut functions = Vec::new();
    let mut ids = IdSource::new();
    let mut function_ids = IdSource::new();
    let mut binding_ids = IdSource::new();
    for (name, result) in bodies {
        let mut builder = FuncBuilder::new(vec![], types::unit());
        let mut outputs = Vec::new();
        let mut bindings = Vec::new();
        let mut uses = crate::host::StageBindingUses::default();
        let mut accesses = crate::LookupMap::default();
        if let Some(value) = result {
            let binding = BindingRef::new(AUTO_STORAGE_SET, binding_ids.next_id());
            functions.push(
                scalar_result(name, value, function_ids.next_id(), binding, &mut builder)
                    .map_err(builder_error)?,
            );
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
                entry: name.clone(),
                name: name.clone(),
                kind: ResultKind::Value,
                layout: ResultLayout::Scalar(ResultScalar::I32),
                shape: Default::default(),
                result: 0,
                pipeline_index: pipeline.pipelines.len(),
                set: binding.set,
                binding: binding.binding,
            });
        }
        builder.terminate(Terminator::Return(None)).map_err(builder_error)?;
        let body = builder.finish().map_err(builder_error)?;
        let local_size = (1, 1, 1);
        pipeline.pipelines.push(Pipeline::Compute(ComputePipeline {
            stages: vec![ComputeStage {
                entry_point: name.clone(),
                owner: name.clone(),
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
            name: name.clone(),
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
    pipeline.frame_graph =
        FrameGraph::from_selected_pipelines(&pipeline.pipelines, &[]).map_err(OptimizeError::Output)?;
    Ok(Elaborated::from_parts(
        functions,
        entries,
        BackendGlobal { pipeline, target },
    ))
}

fn children<const N: usize>(
    dag: &TermDag,
    id: TermId,
    op: &'static str,
) -> Result<[TermId; N], OptimizeError> {
    if let Term::App(name, args) = dag.get(id) {
        if name == op {
            if let Ok(children) = args.as_slice().try_into() {
                return Ok(children);
            }
        }
    }
    Err(OptimizeError::Output(format!(
        "expected {op} in extracted term, got {}",
        dag.to_string(id)
    )))
}

fn builder_error(error: BuilderError) -> OptimizeError {
    OptimizeError::Output(error.to_string())
}

// The value function returns the extracted literal. Its compute entry writes the host destination.
fn scalar_result(
    name: &str,
    value: i32,
    id: FunctionId,
    binding: BindingRef,
    entry: &mut FuncBuilder,
) -> Result<Function, BuilderError> {
    let literal = |n| ValueRef::Const(ConstantValue::I32(n));
    let mut function = FuncBuilder::new(vec![], types::i32());
    function.terminate(Terminator::Return(Some(literal(value))))?;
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
