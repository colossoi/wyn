//! Emit direct draws from their extracted stage interfaces and vertex expressions.
use super::inputs::{bind_inputs, input};
use super::values::ScalarScope;
use crate::ast::Span;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::{GraphicsDraws, OptimizeError};
use crate::flow::ExecutionModel;
use crate::host::{DrawBufferRef, GraphicsInvocation};
use crate::interface::publish::{output_buffer_name, EntryOutput, EntryPoint, ModulePublisher, OutputHost};
use crate::interface::{DrawBufferOperand, EntryOutputDestination, EntryOutputKind};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::Terminator;
use crate::types;
use crate::EntryId;
use egglog_engine::{Core, Read, TermId};
use spirv::BuiltIn;

pub(super) struct GraphicsStage {
    entry: EntryPoint,
    owner: String,
    operation: u32,
    invocation: GraphicsInvocation,
}

pub(super) fn lower(
    src: &Decode<'_>,
    draws: &GraphicsDraws,
    name: &str,
    kind: &str,
    interface: TermId,
    expr: TermId,
    id: EntryId,
) -> Result<GraphicsStage, OptimizeError> {
    let ("StageDef", [owner, ordinal, draw, inputs, outputs]) = src.app(interface)? else {
        return Err(invalid("stage interface"));
    };
    let stage = draws.invocations.get(src.usize(*draw)?).ok_or_else(|| invalid("draw invocation"))?;
    let invocation = GraphicsInvocation {
        topology: stage.topology,
        raster_state: stage.raster_state,
        fragment_state: stage.fragment_state,
        draw: stage.draw.try_map_buffers(|operand| match operand {
            DrawBufferOperand::Input(input) => Ok(input.clone()),
            DrawBufferOperand::Result { entry, slot } => {
                let name = draws.producers.get(entry).ok_or_else(|| invalid("draw producer"))?;
                draw_output(src, name, *slot)
            }
        })?,
    };
    let (params, body) = src.function_body(expr)?;
    let inputs = src
        .vector(*inputs)?
        .iter()
        .map(|id| input(src, *id).map(|(input, _)| input))
        .collect::<Result<Vec<_>, _>>()?;
    if params.len() != inputs.len() {
        return Err(invalid("stage parameter arity"));
    }
    let mut builder = FuncBuilder::new(inputs.iter().map(|i| i.ty.clone()).collect(), types::unit());
    let (model, suffix) = match kind {
        "VertexBody" => (ExecutionModel::Vertex, "vertex"),
        "FragmentBody" => (ExecutionModel::Fragment, "fragment"),
        _ => return Err(invalid("graphics stage")),
    };
    let mut color = 0;
    let outputs = src
        .vector(*outputs)?
        .iter()
        .map(|field| {
            let (ty, destination, target) = match src.app(*field)? {
                ("BuiltinOutput", [ty, builtin]) => (
                    *ty,
                    EntryOutputDestination::BuiltIn(
                        BuiltIn::from_u32(src.u32(*builtin)?).ok_or_else(|| invalid("output builtin"))?,
                    ),
                    None,
                ),
                ("LocationOutput", [ty, location]) => {
                    (*ty, EntryOutputDestination::Location(src.u32(*location)?), None)
                }
                ("ColorTarget", [ty, target]) => {
                    let location = color;
                    color += 1;
                    (
                        *ty,
                        EntryOutputDestination::Location(location),
                        Some(src.text(*target)?.to_owned()),
                    )
                }
                _ => return Err(invalid("stage output")),
            };
            Ok(EntryOutput {
                ty: src.ty(ty)?,
                kind: EntryOutputKind::Value { destination },
                host: OutputHost {
                    target,
                    ..Default::default()
                },
            })
        })
        .collect::<Result<Vec<_>, OptimizeError>>()?;
    let (locals, accesses) = bind_inputs(src, &mut builder, &inputs, &params, body)?;
    let value = ScalarScope::new(locals).region(src, body, &mut builder)?;
    for (index, output) in outputs.iter().enumerate() {
        let field = if outputs.len() == 1 {
            value
        } else {
            builder.project_field(value, index as u32, &output.ty)?
        };
        builder.write_output(index, output.ty.clone(), field)?;
    }
    builder.terminate(Terminator::Return(None))?;
    let entry = EntryPoint {
        id,
        name: format!("{name}_{suffix}"),
        execution_model: model,
        body: builder.finish()?,
        parameter_inputs: (0..inputs.len()).map(|i| vec![i]).collect(),
        inputs,
        outputs,
        storage_bindings: vec![],
        stage_descriptor_storage_accesses: accesses,
        pipeline_storage_accesses: Default::default(),
        span: Span::generated(),
    };
    Ok(GraphicsStage {
        entry,
        owner: src.text(*owner)?.to_owned(),
        operation: src.u32(*ordinal)?,
        invocation,
    })
}

fn draw_output(src: &Decode<'_>, entry: &str, slot: usize) -> Result<DrawBufferRef, OptimizeError> {
    let (set, binding, has_later) = src.graph.read(|db| -> Result<_, OptimizeError> {
        let Some(resource) = db.lookup("ComputeOutputBuffer", (entry, slot as i64))? else {
            return Err(OptimizeError::Output(format!(
                "draw producer {entry} has no buffer for output {slot}"
            )));
        };
        let mut pair = None;
        db.enodes_for_eclass("Resource", resource, |node| {
            pair = Some((
                db.value_to_base::<i64>(node.children[0]),
                db.value_to_base::<i64>(node.children[1]),
            ));
        })?;
        let Some((set, binding)) = pair else {
            return Err(invalid("draw descriptor"));
        };
        Ok((
            u32::try_from(set).map_err(|_| invalid("draw descriptor set"))?,
            u32::try_from(binding).map_err(|_| invalid("draw descriptor binding"))?,
            db.lookup("ComputeOutputBuffer", (entry, 1_i64))?.is_some(),
        ))
    })?;
    let name = output_buffer_name(&format!("{entry}_compute"), slot, has_later);
    Ok(DrawBufferRef {
        name: name.clone(),
        resource: Some(name),
        set,
        binding,
        elements: None,
    })
}

pub(super) fn publish(
    mut stages: Vec<GraphicsStage>,
    module: &mut ModulePublisher,
) -> Result<(), OptimizeError> {
    stages.sort_by(|a, b| {
        (
            &a.owner,
            a.operation,
            matches!(a.entry.execution_model, ExecutionModel::Fragment),
        )
            .cmp(&(
                &b.owner,
                b.operation,
                matches!(b.entry.execution_model, ExecutionModel::Fragment),
            ))
    });
    let mut stages = stages.into_iter();
    while let Some(vs) = stages.next() {
        let Some(fs) = stages.next() else {
            return Err(invalid("paired graphics stages"));
        };
        if !matches!(vs.entry.execution_model, ExecutionModel::Vertex)
            || !matches!(fs.entry.execution_model, ExecutionModel::Fragment)
            || vs.operation != fs.operation
            || vs.owner != fs.owner
            || vs.invocation != fs.invocation
        {
            return Err(invalid("matching direct draw"));
        }
        module.add_draw(vs.owner, vs.operation, vs.invocation, vs.entry, fs.entry)?;
    }
    Ok(())
}
