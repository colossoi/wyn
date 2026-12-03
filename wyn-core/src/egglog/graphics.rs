//! Emit the selected direct draw from its extracted stage interfaces and vertex expression.
use super::from_tlc::TlcTerm;
use super::to_tlc::{invalid, Decode};
use super::OptimizeError;
use crate::ast::Span;
use crate::flow::ExecutionModel;
use crate::host::{
    Access, Binding, BufferLen, DrawCall, GraphicsInvocation, GraphicsPipeline, GraphicsStage as HostStage,
    ModuleInterface, Pipeline, ShaderStage,
};
use crate::interface::publish::{
    EntryInput, EntryOutput, EntryPoint, InputHost, ModuleInterfacePublish, OutputHost,
};
use crate::interface::{
    BindingExposure, EntryInputKind, EntryOutputDestination, EntryOutputKind, IoDecoration, StorageAccess,
};
use crate::op::OpTag;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::{storage_value_type, type_byte_size};
use crate::ssa::types::{ConstantValue, EntryPoint as ShaderEntry, InstKind, Terminator, ValueRef};
use crate::tlc::inline::normalize_values;
use crate::tlc::{extract_lambda_params_ref, TermIdSource, TermKind, VarRef, WalkDecision};
use crate::types::{self, canonical_storage_buffer_ty, TypeExt};
use crate::{BindingRef, EntryId, LookupMap, LookupSet, ResourceAccess, SymbolId};
use egglog_engine::TermId;
use spirv::BuiltIn;

pub(super) struct GraphicsStage {
    entry: EntryPoint,
    owner: String,
    operation: u32,
    draw: DrawCall,
}

pub(super) fn lower(
    src: &Decode<'_>,
    name: &str,
    kind: &str,
    interface: TermId,
    expr: TermId,
    id: EntryId,
) -> Result<GraphicsStage, OptimizeError> {
    let ("StageDef", [owner, ordinal, draw, inputs, output]) = src.app(interface)? else {
        return Err(invalid("stage interface"));
    };
    let ("DirectDraw", [vertices, instances, first_vertex, first_instance]) = src.app(*draw)? else {
        return Err(invalid("direct draw"));
    };
    let draw = DrawCall::Direct {
        vertex_count: src.u32(*vertices)?,
        instance_count: src.u32(*instances)?,
        first_vertex: src.u32(*first_vertex)?,
        first_instance: src.u32(*first_instance)?,
    };
    let mut term_ids = TermIdSource::new();
    let term = src.term(expr, &mut term_ids)?;
    let term = if kind == "VertexBody" { normalize_values(term, &mut term_ids).0 } else { term };
    let (body, params) = extract_lambda_params_ref(&term);
    let inputs = src.vector(*inputs)?.iter().map(|id| input(src, *id)).collect::<Result<Vec<_>, _>>()?;
    if params.len() != inputs.len() {
        return Err(invalid("stage parameter arity"));
    }
    let mut builder = FuncBuilder::new(inputs.iter().map(|i| i.ty.clone()).collect(), types::unit());
    let (model, suffix, output_ty, destination, target, value) = match (kind, src.app(*output)?) {
        ("VertexBody", ("Position", [ty])) => {
            let mut locals = params
                .iter()
                .enumerate()
                .map(|(i, (sym, _))| (*sym, builder.get_param(i).into()))
                .collect();
            let value = vertex_value(body, &mut builder, &mut locals)?;
            (
                ExecutionModel::Vertex,
                "vertex",
                src.ty(*ty)?,
                EntryOutputDestination::BuiltIn(BuiltIn::Position),
                None,
                value,
            )
        }
        ("FragmentStub", ("ColorTarget", [ty, target])) => {
            // Temporary fragment placeholder. Publish its actual color attachment and descriptor layout.
            let ty = src.ty(*ty)?;
            if *ty != types::vec(4, types::f32()) {
                return Err(OptimizeError::Unsupported("fragment placeholder color type"));
            }
            let black = InstKind::Op {
                tag: OpTag::Vector,
                operands: vec![ValueRef::Const(ConstantValue::from_f32(0.0)); 4],
            };
            let value = builder.push_inst(black, ty.clone())?.into();
            (
                ExecutionModel::Fragment,
                "fragment",
                ty,
                EntryOutputDestination::Location(0),
                Some(src.text(*target)?.to_owned()),
                value,
            )
        }
        _ => return Err(invalid("stage output")),
    };
    if output_ty != &body.ty {
        return Err(invalid("stage output type"));
    }
    let slot = builder.new_place(output_ty.clone());
    builder.push_void_inst(InstKind::OutputSlot {
        index: 0,
        result: slot,
    })?;
    builder.push_void_inst(InstKind::Store { place: slot, value })?;
    builder.terminate(Terminator::Return(None))?;
    let mut referenced = LookupSet::default();
    body.walk(&mut |term: &TlcTerm| {
        if let TermKind::Var(VarRef::Symbol(sym)) = term.kind {
            referenced.insert(sym);
        }
        WalkDecision::Recurse
    });
    let accesses = inputs
        .iter()
        .zip(&params)
        .filter_map(|(input, (symbol, _))| {
            let slot = input.descriptor_binding()?;
            (input.storage_binding().is_none() || referenced.contains(symbol))
                .then_some((slot, ResourceAccess::Read))
        })
        .collect();
    let entry = EntryPoint {
        id,
        name: format!("{name}_{suffix}"),
        execution_model: model,
        body: builder.finish()?,
        parameter_inputs: (0..inputs.len()).map(|i| vec![i]).collect(),
        inputs,
        outputs: vec![EntryOutput {
            ty: output_ty.clone(),
            host: OutputHost {
                target,
                ..Default::default()
            },
            kind: EntryOutputKind::Value { destination },
        }],
        storage_bindings: vec![],
        stage_descriptor_storage_accesses: accesses,
        pipeline_storage_accesses: Default::default(),
        span: Span::generated(),
    };
    Ok(GraphicsStage {
        entry,
        owner: src.text(*owner)?.to_owned(),
        operation: src.u32(*ordinal)?,
        draw,
    })
}

fn input(src: &Decode<'_>, id: TermId) -> Result<EntryInput, OptimizeError> {
    let ("ShaderParam", [name, ty, kind]) = src.app(id)? else {
        return Err(invalid("shader parameter"));
    };
    let logical = src.ty(*ty)?;
    let mut ty = storage_value_type(&canonical_storage_buffer_ty(logical));
    let mut host = InputHost::default();
    let kind = match src.app(*kind)? {
        ("BuiltinInput", [n]) => {
            let Some(builtin) = BuiltIn::from_u32(src.u32(*n)?) else {
                return Err(invalid("SPIR-V builtin"));
            };
            EntryInputKind::Value {
                decoration: Some(IoDecoration::BuiltIn(builtin)),
            }
        }
        (kind, [set, slot]) => {
            let binding = BindingRef::new(src.u32(*set)?, src.u32(*slot)?);
            match kind {
                "StorageInput" => {
                    let Some(elem) = ty.elem_type() else {
                        return Err(invalid("storage array element"));
                    };
                    let Some(size) = ty.array_size() else {
                        return Err(invalid("storage array size"));
                    };
                    host.length = type_byte_size(&storage_value_type(logical))
                        .map(|bytes| BufferLen::Fixed { bytes: bytes.into() });
                    ty = types::view_array_with_size(elem, size.clone(), types::buffer_tag(binding));
                    EntryInputKind::Storage {
                        exposure: BindingExposure::Host(binding),
                        access: StorageAccess::ReadWrite,
                    }
                }
                "UniformInput" => EntryInputKind::Uniform { binding },
                "TextureInput" => EntryInputKind::Texture { binding },
                "SamplerInput" => EntryInputKind::Sampler { binding },
                _ => return Err(invalid("shader descriptor")),
            }
        }
        _ => return Err(invalid("shader input")),
    };
    Ok(EntryInput {
        name: src.text(*name)?.to_owned(),
        ty,
        host,
        kind,
    })
}

/// Lower the pure operations used by the fullscreen vertex callback. Both arms of an eager select
/// must be literals, so moving their evaluation cannot introduce a side effect or a trap.
fn vertex_value(
    term: &TlcTerm,
    builder: &mut FuncBuilder,
    locals: &mut LookupMap<SymbolId, ValueRef>,
) -> Result<ValueRef, OptimizeError> {
    let inst = match &term.kind {
        TermKind::Var(VarRef::Symbol(sym)) => {
            let Some(value) = locals.get(sym) else {
                return Err(invalid("bound vertex variable"));
            };
            return Ok(*value);
        }
        TermKind::Let { name, rhs, body, .. } => {
            let value = vertex_value(rhs, builder, locals)?;
            locals.insert(*name, value);
            return vertex_value(body, builder, locals);
        }
        TermKind::IntLit(n) if term.ty == types::i32() => {
            return Ok(ValueRef::Const(ConstantValue::I32(
                n.parse().map_err(|_| invalid("i32 literal"))?,
            )))
        }
        TermKind::FloatLit(n) => return Ok(ValueRef::Const(ConstantValue::from_f32(*n))),
        TermKind::App { func, args } => {
            let tag = match &func.kind {
                TermKind::BinOp(op) => OpTag::BinOp(op.op),
                TermKind::Var(VarRef::Builtin { id, overload_idx }) => OpTag::Intrinsic {
                    id: *id,
                    overload_idx: *overload_idx,
                },
                _ => return Err(OptimizeError::Unsupported("vertex callee")),
            };
            let operands =
                args.iter().map(|arg| vertex_value(arg, builder, locals)).collect::<Result<_, _>>()?;
            InstKind::Op { tag, operands }
        }
        TermKind::If {
            cond,
            then_branch,
            else_branch,
        } if matches!(then_branch.kind, TermKind::FloatLit(_))
            && matches!(else_branch.kind, TermKind::FloatLit(_)) =>
        {
            InstKind::select(
                vertex_value(else_branch, builder, locals)?,
                vertex_value(then_branch, builder, locals)?,
                vertex_value(cond, builder, locals)?,
            )
        }
        TermKind::VecLit(fields) => {
            let operands =
                fields.iter().map(|f| vertex_value(f, builder, locals)).collect::<Result<_, _>>()?;
            InstKind::Op {
                tag: OpTag::Vector,
                operands,
            }
        }
        _ => return Err(OptimizeError::Unsupported("vertex expression")),
    };
    Ok(builder.push_inst(inst, term.ty.clone())?.into())
}

pub(super) fn publish(
    mut stages: Vec<GraphicsStage>,
    module: &mut ModuleInterface,
    entries: &mut Vec<ShaderEntry>,
) -> Result<(), OptimizeError> {
    if stages.is_empty() {
        return Ok(());
    }
    stages.sort_by_key(|s| matches!(s.entry.execution_model, ExecutionModel::Fragment));
    let [vs, fs] = stages.as_mut_slice() else {
        return Err(invalid("paired graphics stages"));
    };
    if !matches!(vs.entry.execution_model, ExecutionModel::Vertex)
        || !matches!(fs.entry.execution_model, ExecutionModel::Fragment)
        || vs.operation != fs.operation
        || vs.owner != fs.owner
        || vs.draw != fs.draw
    {
        return Err(invalid("matching direct draw"));
    }
    let mut accesses = vs.entry.stage_descriptor_storage_accesses.clone();
    accesses.extend(fs.entry.stage_descriptor_storage_accesses.iter().map(|(&k, &v)| (k, v)));
    vs.entry.pipeline_storage_accesses = accesses.clone();
    fs.entry.pipeline_storage_accesses = accesses;
    let mut graphics = GraphicsPipeline {
        source_operation: Some(vs.operation),
        invocation: GraphicsInvocation {
            draw: vs.draw.clone(),
            ..GraphicsInvocation::default()
        },
        stages: vec![],
        bindings: vec![],
        vertex_inputs: vec![],
        fragment_outputs: vec![],
    };
    for (stage, kind) in [(&*vs, ShaderStage::Vertex), (&*fs, ShaderStage::Fragment)] {
        graphics.stages.push(HostStage {
            entry_point: stage.entry.name.clone(),
            owner: stage.owner.clone(),
            stage: kind,
            uses: Default::default(),
        });
    }
    let mut associations = vec![vec![]; module.pipelines.len()];
    associations.push(vec![vs.entry.id, fs.entry.id]);
    let idx = module.pipelines.len();
    module.pipelines.push(Pipeline::Graphics(graphics));
    let publications = [&vs.entry, &fs.entry];
    module
        .publish_implicit_bindings(&publications, &associations, |_| &vs.owner)
        .map_err(|error| OptimizeError::Output(error.to_string()))?;
    module.publish_graphics_io(&publications, &associations);
    let Pipeline::Graphics(graphics) = &mut module.pipelines[idx] else {
        return Err(invalid("graphics pipeline"));
    };
    for (stage, entry) in graphics.stages.iter_mut().zip(publications) {
        for (i, binding) in graphics.bindings.iter().enumerate() {
            if let Some((set, slot)) = binding.slot() {
                if entry.stage_descriptor_storage_accesses.contains_key(&BindingRef::new(set, slot))
                    || !matches!(binding, Binding::StorageBuffer { .. })
                {
                    stage.uses.record(i, Access::ReadOnly);
                }
            }
        }
    }
    entries.extend(stages.into_iter().map(|stage| stage.entry.into_shader()));
    Ok(())
}
