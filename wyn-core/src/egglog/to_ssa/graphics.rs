//! Emit direct draws from their extracted stage interfaces and vertex expressions.
use super::values::{Destination, lower_region, storage_cast};
use crate::ast::Span;
use crate::builtins::catalog;
use crate::egglog::OptimizeError;
use crate::egglog::collections::collection_element;
use crate::egglog::destinations::Representation;
use crate::egglog::extract::{Decode, invalid};
use crate::flow::ExecutionModel;
use crate::host::{
    Access, Binding, BlendMode, BufferLen, DepthTest, DrawBufferRef, DrawCall, DrawCount, Expr,
    FragmentState, GraphicsInvocation, GraphicsPipeline, GraphicsStage as HostStage, IndexFormat,
    ModuleInterface, Pipeline, PrimitiveTopology, ShaderStage,
};
use crate::interface::publish::{
    EntryInput, EntryOutput, EntryPoint, InputHost, ModuleInterfacePublish, OutputHost,
    reconcile_storage_binding_access,
};
use crate::interface::{
    BindingExposure, EntryInputKind, EntryOutputDestination, EntryOutputKind, IoDecoration,
    PushConstantSlot, StorageAccess,
};
use crate::op::{OpTag, PureViewSource};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::{storage_value_type, type_byte_size};
use crate::ssa::types::{ConstantValue, EntryPoint as ShaderEntry, InstKind, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName, canonical_storage_buffer_ty};
use crate::{BindingRef, EntryId, LookupMap, LookupSet, ResourceAccess, SymbolId};
use egglog_engine::{Core, Read, Term, TermId, ast::Literal};
use spirv::BuiltIn;

pub(super) struct GraphicsStage {
    entry: EntryPoint,
    owner: String,
    operation: u32,
    invocation: GraphicsInvocation,
}

pub(super) fn lower(
    src: &Decode<'_>,
    name: &str,
    kind: &str,
    interface: TermId,
    expr: TermId,
    id: EntryId,
) -> Result<GraphicsStage, OptimizeError> {
    let ("StageDef", [owner, ordinal, invocation, inputs, outputs]) = src.app(interface)? else {
        return Err(invalid("stage interface"));
    };
    let ("Invocation", [draw, topology, fragment]) = src.app(*invocation)? else {
        return Err(invalid("draw invocation"));
    };
    let draw = match src.app(*draw)? {
        ("DirectDraw", [vertices, instances, vertex, instance]) => DrawCall::Direct {
            vertex_count: src.u32(*vertices)?,
            instance_count: src.u32(*instances)?,
            first_vertex: src.u32(*vertex)?,
            first_instance: src.u32(*instance)?,
        },
        ("IndirectDraw", [commands, offset, count]) => DrawCall::Indirect {
            commands: draw_buffer(src, *commands)?,
            offset: u64::try_from(src.number(*offset)?).map_err(|_| invalid("indirect byte offset"))?,
            draw_count: draw_count(src, *count)?,
        },
        (
            "IndexedDraw",
            [
                indices,
                count,
                instances,
                first_index,
                vertex_offset,
                first_instance,
            ],
        ) => {
            let (indices, index_format) = draw_indices(src, *indices)?;
            DrawCall::Indexed {
                indices,
                index_format,
                index_count: draw_count(src, *count)?,
                instance_count: src.u32(*instances)?,
                first_index: src.u32(*first_index)?,
                vertex_offset: i32::try_from(src.number(*vertex_offset)?)
                    .map_err(|_| invalid("base vertex"))?,
                first_instance: src.u32(*first_instance)?,
            }
        }
        ("IndexedIndirectDraw", [indices, commands, offset, count]) => {
            let (indices, index_format) = draw_indices(src, *indices)?;
            DrawCall::IndexedIndirect {
                indices,
                index_format,
                commands: draw_buffer(src, *commands)?,
                offset: u64::try_from(src.number(*offset)?).map_err(|_| invalid("indirect byte offset"))?,
                draw_count: draw_count(src, *count)?,
            }
        }
        _ => return Err(invalid("graphics draw")),
    };
    let topology = match src.app(*topology)? {
        ("Triangles", []) => PrimitiveTopology::TriangleList,
        ("TriangleStrip", []) => PrimitiveTopology::TriangleStrip,
        ("Lines", []) => PrimitiveTopology::LineList,
        ("LineStrip", []) => PrimitiveTopology::LineStrip,
        ("Points", []) => PrimitiveTopology::PointList,
        _ => return Err(invalid("draw topology")),
    };
    let ("DrawFragment", [depth, write, blend, color]) = src.app(*fragment)? else {
        return Err(invalid("fragment state"));
    };
    let depth_test = match src.app(*depth)? {
        ("DepthDisabled", []) => DepthTest::Disabled,
        ("DepthNever", []) => DepthTest::Never,
        ("DepthLess", []) => DepthTest::Less,
        ("DepthLessEqual", []) => DepthTest::LessEqual,
        ("DepthEqual", []) => DepthTest::Equal,
        ("DepthGreaterEqual", []) => DepthTest::GreaterEqual,
        ("DepthGreater", []) => DepthTest::Greater,
        ("DepthAlways", []) => DepthTest::Always,
        _ => return Err(invalid("depth test")),
    };
    let blend = match src.app(*blend)? {
        ("BlendReplace", []) => BlendMode::Replace,
        ("BlendSourceOver", []) => BlendMode::SourceOver,
        ("BlendAdd", []) => BlendMode::Add,
        _ => return Err(invalid("blend mode")),
    };
    let (Term::Lit(Literal::Bool(write)), Term::Lit(Literal::Bool(color))) =
        (src.dag.get(*write), src.dag.get(*color))
    else {
        return Err(invalid("fragment write flags"));
    };
    let invocation = GraphicsInvocation {
        draw,
        topology,
        fragment_state: FragmentState {
            depth_test,
            depth_write: *write,
            blend,
            color_write: *color,
        },
        ..Default::default()
    };
    let (params, body) = src.function_body(expr)?;
    let inputs = src.vector(*inputs)?.iter().map(|id| input(src, *id)).collect::<Result<Vec<_>, _>>()?;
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
    let value = lower_region(src, body, &mut builder, locals, Destination::Virtual, None)?
        .ok_or_else(|| invalid("graphics return value"))?;
    for (index, output) in outputs.iter().enumerate() {
        if src.entry_output_at(name, index as i64)? != Representation::OutputParameter(index as i64) {
            return Err(invalid("stage output destination"));
        }
        let field = if outputs.len() == 1 {
            value
        } else {
            builder
                .push_inst(
                    InstKind::Op {
                        tag: OpTag::Project { index: index as u32 },
                        operands: vec![value],
                    },
                    output.ty.clone(),
                )?
                .into()
        };
        let slot = builder.new_place(output.ty.clone());
        builder.push_void_inst(InstKind::OutputSlot { index, result: slot })?;
        builder.push_void_inst(InstKind::Store {
            place: slot,
            value: field,
        })?;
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

pub(super) fn compute_output_name(entry: &str, slot: usize, multiple_outputs: bool) -> String {
    if multiple_outputs {
        format!("{entry}_compute_output_{slot}")
    } else {
        format!("{entry}_compute_output")
    }
}

fn draw_buffer(src: &Decode<'_>, id: TermId) -> Result<DrawBufferRef, OptimizeError> {
    let (name, resource, set, binding) = match src.app(id)? {
        ("InputDrawBuffer", [name, set, binding]) => (
            src.text(*name)?.to_owned(),
            None,
            src.u32(*set)?,
            src.u32(*binding)?,
        ),
        ("NamedDrawBuffer", [name, resource, set, binding]) => (
            src.text(*name)?.to_owned(),
            Some(src.text(*resource)?.to_owned()),
            src.u32(*set)?,
            src.u32(*binding)?,
        ),
        ("ResultDrawBuffer", [entry, slot_term]) => {
            let entry = src.text(*entry)?;
            let slot = src.number(*slot_term)?;
            let (set, binding, has_later) = src.graph.read(|db| -> Result<_, OptimizeError> {
                let Some(resource) = db.lookup("ComputeOutputBuffer", (entry, slot))? else {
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
            let name = compute_output_name(entry, src.usize(*slot_term)?, has_later);
            (name.clone(), Some(name), set, binding)
        }
        _ => return Err(invalid("draw buffer")),
    };
    Ok(DrawBufferRef {
        name,
        resource,
        set,
        binding,
        elements: None,
    })
}

fn draw_indices(src: &Decode<'_>, id: TermId) -> Result<(DrawBufferRef, IndexFormat), OptimizeError> {
    let ("DrawIndices", [buffer, width]) = src.app(id)? else {
        return Err(invalid("draw index buffer"));
    };
    let format = match src.number(*width)? {
        16 => IndexFormat::Uint16,
        32 => IndexFormat::Uint32,
        _ => return Err(invalid("draw index width")),
    };
    Ok((draw_buffer(src, *buffer)?, format))
}

fn draw_count(src: &Decode<'_>, id: TermId) -> Result<DrawCount, OptimizeError> {
    match src.app(id)? {
        ("DrawLengthFixed", [count]) => Ok(DrawCount::Fixed(src.u32(*count)?)),
        ("DrawLengthBuffer", []) => Ok(DrawCount::BufferLength),
        _ => Err(invalid("draw length")),
    }
}

pub(super) fn bind_inputs(
    src: &Decode<'_>,
    builder: &mut FuncBuilder,
    inputs: &[EntryInput],
    params: &[(SymbolId, Type)],
    body: TermId,
) -> Result<
    (
        LookupMap<SymbolId, ValueRef>,
        LookupMap<BindingRef, ResourceAccess>,
    ),
    OptimizeError,
> {
    if inputs.len() != params.len() {
        return Err(invalid("entry parameter arity"));
    }
    let mut referenced = LookupSet::default();
    let mut seen = LookupSet::default();
    let mut work = vec![body];
    while let Some(id) = work.pop() {
        if seen.insert(id) {
            if let Term::App(head, children) = src.dag.get(id) {
                if let ("Param", [sym, _]) = (head.as_str(), children.as_slice()) {
                    referenced.insert(src.symbol(*sym)?);
                } else {
                    work.extend(children.iter().copied());
                }
            }
        }
    }
    let mut locals = LookupMap::default();
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let literal = |n| ValueRef::Const(ConstantValue::U32(n));
    for (i, ((sym, logical), input)) in params.iter().zip(inputs).enumerate() {
        if !referenced.contains(sym) {
            continue;
        }
        let value = if let Some(binding) = input.storage_binding() {
            let length = match input.ty.array_size() {
                Some(Type::Constructed(TypeName::Size(n), _)) => {
                    literal(u32::try_from(*n).map_err(|_| invalid("buffer extent"))?)
                }
                _ => builder
                    .push_inst(
                        InstKind::Op {
                            tag: OpTag::Intrinsic {
                                id: catalog().known().storage_len,
                                overload_idx: 0,
                            },
                            operands: vec![literal(binding.set), literal(binding.binding)],
                        },
                        uint.clone(),
                    )?
                    .into(),
            };
            let view = builder
                .push_inst(
                    InstKind::Op {
                        tag: OpTag::StorageView(PureViewSource::Storage(binding)),
                        operands: vec![literal(0), length],
                    },
                    input.ty.clone(),
                )?
                .into();
            if types::strip_existentials(logical).is_array() {
                view
            } else {
                super::values::ArrayPlace::Value(view).read(builder, literal(0), logical)?
            }
        } else {
            let value = builder.get_param(i).into();
            if input.ty.is_array() { value } else { storage_cast(builder, value, logical)? }
        };
        locals.insert(*sym, value);
    }
    let accesses = inputs
        .iter()
        .zip(params)
        .filter_map(|(input, (symbol, _))| {
            let slot = input.descriptor_binding()?;
            (input.storage_binding().is_none() || referenced.contains(symbol))
                .then_some((slot, ResourceAccess::Read))
        })
        .collect();
    Ok((locals, accesses))
}

pub(super) fn input(src: &Decode<'_>, id: TermId) -> Result<EntryInput, OptimizeError> {
    let ("ShaderParam", [name, ty, kind]) = src.app(id)? else {
        return Err(invalid("shader parameter"));
    };
    let logical = src.ty(*ty)?;
    let mut ty = storage_value_type(&canonical_storage_buffer_ty(&logical));
    let mut host = InputHost::default();
    let mut decoration = *kind;
    loop {
        match src.app(decoration)? {
            ("NamedInput", [inner, name]) => {
                host.resource = Some(src.text(*name)?.to_owned());
                decoration = *inner;
            }
            ("BackedInput", [inner, set, slot]) => {
                host.backing = Some(BindingRef::new(src.u32(*set)?, src.u32(*slot)?));
                decoration = *inner;
            }
            _ => break,
        }
    }
    let kind = match src.app(decoration)? {
        ("PushConstantInput", [offset, size]) => EntryInputKind::PushConstant {
            slot: PushConstantSlot {
                offset: src.u32(*offset)?,
                size: src.u32(*size)?,
            },
        },
        ("LocationInput", [n]) => EntryInputKind::Value {
            decoration: Some(IoDecoration::Location(src.u32(*n)?)),
        },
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
                    host.length = type_byte_size(&ty).map(|bytes| BufferLen::Fixed { bytes: bytes.into() });
                    let (element, count) = if ty.is_array() {
                        let Some(elem) = collection_element(&ty) else {
                            return Err(invalid("storage array element"));
                        };
                        let Some(size) = ty.array_size() else {
                            return Err(invalid("storage array size"));
                        };
                        (elem, size.clone())
                    } else {
                        (ty.clone(), Type::Constructed(TypeName::Size(1), vec![]))
                    };
                    ty = types::view_array_with_size(&element, count, types::buffer_tag(binding));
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

pub(super) fn publish(
    mut stages: Vec<GraphicsStage>,
    module: &mut ModuleInterface,
    entries: &mut Vec<ShaderEntry>,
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
        publish_draw(vs, fs, module, entries)?;
    }
    Ok(())
}

pub(super) fn publish_draw_lengths(
    module: &mut ModuleInterface,
    lengths: &LookupMap<BindingRef, (usize, Expr)>,
) {
    if lengths.is_empty() {
        return;
    }
    for pipeline in &mut module.pipelines {
        let Pipeline::Graphics(graphics) = pipeline else {
            continue;
        };
        let buffer = match &mut graphics.invocation.draw {
            DrawCall::Indexed {
                indices,
                index_count: DrawCount::BufferLength,
                ..
            } => indices,
            DrawCall::Indirect {
                commands,
                draw_count: DrawCount::BufferLength,
                ..
            }
            | DrawCall::IndexedIndirect {
                commands,
                draw_count: DrawCount::BufferLength,
                ..
            } => commands,
            _ => continue,
        };
        if let Some(length) = lengths.get(&BindingRef::new(buffer.set, buffer.binding)) {
            buffer.elements = Some(length.clone());
        }
    }
}

fn publish_draw(
    mut vs: GraphicsStage,
    mut fs: GraphicsStage,
    module: &mut ModuleInterface,
    entries: &mut Vec<ShaderEntry>,
) -> Result<(), OptimizeError> {
    if !matches!(vs.entry.execution_model, ExecutionModel::Vertex)
        || !matches!(fs.entry.execution_model, ExecutionModel::Fragment)
        || vs.operation != fs.operation
        || vs.owner != fs.owner
        || vs.invocation != fs.invocation
    {
        return Err(invalid("matching direct draw"));
    }
    let mut accesses = vs.entry.stage_descriptor_storage_accesses.clone();
    accesses.extend(fs.entry.stage_descriptor_storage_accesses.iter().map(|(&k, &v)| (k, v)));
    vs.entry.pipeline_storage_accesses = accesses.clone();
    fs.entry.pipeline_storage_accesses = accesses;
    let mut graphics = GraphicsPipeline {
        source_operation: Some(vs.operation),
        invocation: vs.invocation.clone(),
        stages: vec![],
        bindings: vec![],
        vertex_inputs: vec![],
        fragment_outputs: vec![],
    };
    for (stage, kind) in [(&vs, ShaderStage::Vertex), (&fs, ShaderStage::Fragment)] {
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
    reconcile_storage_binding_access(&mut graphics.bindings, graphics.stages.iter().map(|s| &s.uses));
    entries.extend([vs.entry.into_shader(), fs.entry.into_shader()]);
    Ok(())
}
