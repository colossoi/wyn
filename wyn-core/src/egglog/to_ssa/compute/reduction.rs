//! Lower the two dispatches selected for a storage-backed reduction.
use super::extent_expr;
use super::memory::{Arrays, view};
use super::super::graphics::bind_inputs;
use super::super::values::{
    ArrayPlace, callback_body, chunk_bounds, combine_reduction, guard_if, invocation_value,
    lower_pure_value, lower_reduction_chunk, project_field, read_reduction_element, reduce_workgroup,
    store, workgroup_geometry,
};
use crate::{BindingRef, EntryId, LookupMap, ResourceAccess, SymbolId};
use crate::ast::Span;
use crate::builtins::catalog;
use crate::egglog::OptimizeError;
use crate::egglog::extract::{Decode, invalid};
use crate::flow::ExecutionModel;
use crate::host::{DispatchSize, Expr, ModuleInterface, ScalarExpr, ScalarSource, ScalarTask, ScalarType};
use crate::interface::publish::EntryPoint;
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, PlaceId, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use egglog_engine::TermId;

pub(in crate::egglog) struct ReductionMap {
    pub params: Vec<(SymbolId, Type)>,
    pub body: TermId,
    pub captures: Vec<ValueRef>,
}

pub(super) struct ChunkPhase {
    pub entry: EntryPoint,
    pub dispatch: DispatchSize,
    pub partials: Vec<BindingRef>,
    pub source_binding: BindingRef,
}

pub(super) fn chunks(
    src: &Decode<'_>,
    name: &str,
    region: TermId,
    params: &[(SymbolId, Type)],
    combine: &mut FuncBuilder,
    locals: &LookupMap<SymbolId, ValueRef>,
    arrays: &mut Arrays,
    module: &mut ModuleInterface,
    id: EntryId,
    width: u32,
) -> Result<ChunkPhase, OptimizeError> {
    let schedule = src.schedule(region)?;
    let map_id = src.fused_reduction_map(name)?;
    let mut map = None;
    let mut reductions = Vec::with_capacity(schedule.events.len());
    for event in schedule.events {
        if arrays.prefix_results.contains_key(&event.id) {
            continue;
        }
        let args = src.vector(event.args)?;
        if map_id == Some(src.event_number(event.id)?) {
            let [domain, captures @ ..] = args else {
                return Err(invalid("fused reduction map arguments"));
            };
            let callback = match src.app(event.op)? {
                ("Map", [callbacks]) => {
                    let [callback] = src.vector(*callbacks)? else {
                        return Err(invalid("fused reduction map callback"));
                    };
                    *callback
                }
                ("CapturedMap", [callback]) => *callback,
                _ => return Err(invalid("fused reduction map")),
            };
            map = Some((event.id, *domain, callback, captures));
            continue;
        }
        let (("Reduce", [_]), [_, input], [result]) = (src.app(event.op)?, args, src.vector(event.types)?)
        else {
            return Err(invalid("chunk reduction operands"));
        };
        reductions.push((event, *input, src.ty(*result)?));
    }
    let (_, input, _) = reductions.first().ok_or_else(|| invalid("chunk reduction region"))?;
    if reductions.iter().any(|(_, other, _)| other != input) {
        return Err(invalid("common chunk reduction input"));
    }
    let input = if let Some((producer, domain, _, _)) = map {
        if !matches!(src.app(*input)?, ("Result", [site, _]) if *site == producer) {
            return Err(invalid("fused reduction producer result"));
        }
        domain
    } else {
        *input
    };
    let ("Param", [symbol, _]) = src.app(input)? else {
        return Err(invalid("storage-backed reduction"));
    };
    let symbol = src.symbol(*symbol)?;
    let input = *locals.get(&symbol).ok_or_else(|| invalid("reduction input parameter"))?;
    let physical = combine.func().value_ref_type(input);
    let source_binding =
        types::array_view_buffer(&physical).ok_or_else(|| invalid("reduction input binding"))?;
    let count = arrays.input_length(symbol)?.ok_or_else(|| invalid("staged reduction extent"))?;
    let stage_name = format!("{name}_chunks");
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let one = ValueRef::Const(ConstantValue::U32(1));
    let zero = ValueRef::Const(ConstantValue::U32(0));
    let group_count = collective_grid_count(src, name, arrays.grid, &count, width)?;
    let partials = reductions
        .iter()
        .map(|(_, _, element)| arrays.scratch_binding(element, group_count.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut builder = FuncBuilder::new(
        arrays.inputs.iter().map(|i| i.ty.clone()).collect(),
        types::unit(),
    );
    let (locals, mut accesses) = bind_inputs(src, &mut builder, &arrays.inputs, params, region)?;
    let length = if let ScalarExpr::U32(length) = &count {
        ValueRef::Const(ConstantValue::U32(*length))
    } else {
        let metadata = arrays.scratch_binding(&uint, ScalarExpr::U32(1))?;
        module.scalar_tasks.push(ScalarTask {
            stage: stage_name.clone(),
            destination: ScalarSource::Binding {
                set: metadata.set,
                binding: metadata.binding,
            },
            offset: 0,
            ty: ScalarType::U32,
            value: count.clone(),
            replaces_dispatch: false,
        });
        accesses.insert(metadata, ResourceAccess::Read);
        let extent = view(&mut builder, metadata, &uint, one)?;
        ArrayPlace::Value(extent).read(&mut builder, zero, &uint)?
    };
    let input_element = physical.elem_type().ok_or_else(|| invalid("reduction element"))?;
    if let Some((_, _, callback, captures)) = map {
        let (params, body) = callback_body(src, callback)?;
        if params.len() != captures.len() + 1 {
            return Err(invalid("fused reduction map capture arity"));
        }
        let captures = captures
            .iter()
            .map(|&capture| lower_pure_value(src, &mut builder, locals.clone(), capture))
            .collect::<Result<Vec<_>, _>>()?;
        arrays.reduction_map = Some(ReductionMap {
            params,
            body,
            captures,
        });
    }
    let input = view(&mut builder, source_binding, input_element, length)?;
    for (event, _, _) in &reductions {
        arrays.partial_reduction_inputs.insert(event.id, input);
    }
    let (group_id, groups) = workgroup_geometry(&mut builder, arrays.grid)?;
    let values = match reductions.as_slice() {
        [(event, _, _)] => vec![lower_reduction_chunk(
            src,
            *event,
            &mut builder,
            locals.clone(),
            arrays,
            width,
        )?],
        [(a, _, first), (b, _, second)] => {
            let mut callbacks = Vec::with_capacity(2);
            for event in [a, b] {
                let ("Reduce", [callback]) = src.app(event.op)? else {
                    return Err(invalid("paired reduction"));
                };
                let [neutral, _] = src.vector(event.args)? else {
                    return Err(invalid("paired reduction seed"));
                };
                let neutral = lower_pure_value(src, &mut builder, locals.clone(), *neutral)?;
                let (params, body) = callback_body(src, *callback)?;
                callbacks.push((params, body, neutral));
            }
            let [(a_params, a_body, a_neutral), (b_params, b_body, b_neutral)] = callbacks.as_slice()
            else {
                return Err(invalid("paired reduction combiner"));
            };
            let combined = Type::Constructed(TypeName::Tuple(2), vec![first.clone(), second.clone()]);
            let pair = |builder: &mut FuncBuilder, a, b| -> Result<ValueRef, OptimizeError> {
                Ok(builder
                    .push_inst(
                        InstKind::Op {
                            tag: OpTag::Tuple,
                            operands: vec![a, b],
                        },
                        combined.clone(),
                    )?
                    .into())
            };
            let neutral = pair(&mut builder, *a_neutral, *b_neutral)?;
            let (start, count) = chunk_bounds(&mut builder, length, group_id, groups)?;
            let value = reduce_workgroup(
                &mut builder,
                width,
                neutral,
                start,
                count,
                &combined,
                |builder, i| {
                    let value = read_reduction_element(
                        src,
                        builder,
                        ArrayPlace::Value(input),
                        i,
                        input_element,
                        arrays.reduction_map.as_ref(),
                    )?;
                    pair(builder, value, value)
                },
                |builder, left, right| {
                    let a_left = project_field(builder, left, 0, first)?;
                    let a_right = project_field(builder, right, 0, first)?;
                    let b_left = project_field(builder, left, 1, second)?;
                    let b_right = project_field(builder, right, 1, second)?;
                    let a = combine_reduction(src, builder, a_params, *a_body, &[], a_left, a_right)?;
                    let b = combine_reduction(src, builder, b_params, *b_body, &[], b_left, b_right)?;
                    pair(builder, a, b)
                },
            )?;
            vec![
                project_field(&mut builder, value, 0, first)?,
                project_field(&mut builder, value, 1, second)?,
            ]
        }
        _ => return Err(invalid("one or two staged reductions")),
    };
    for (((_, _, element), &partial), value) in reductions.iter().zip(&partials).zip(values) {
        let partial_view = view(&mut builder, partial, element, groups)?;
        let place = ArrayPlace::Value(partial_view).at(&mut builder, group_id, element)?;
        write_from_leader(&mut builder, place, value)?;
        accesses.insert(partial, ResourceAccess::Write);
    }
    builder.terminate(Terminator::Return(None))?;
    let entry = EntryPoint {
        id,
        name: stage_name,
        execution_model: ExecutionModel::Compute {
            local_size: (width, 1, 1),
        },
        body: builder.finish()?,
        parameter_inputs: (0..arrays.inputs.len()).map(|i| vec![i]).collect(),
        inputs: arrays.inputs.clone(),
        outputs: vec![],
        storage_bindings: arrays.scratch.clone(),
        stage_descriptor_storage_accesses: accesses.clone(),
        pipeline_storage_accesses: accesses,
        span: Span::generated(),
    };
    for ((event, _, element), &partial) in reductions.iter().zip(&partials) {
        let count = physical_length(combine, partial)?;
        arrays.partial_reduction_inputs.insert(event.id, view(combine, partial, element, count)?);
    }
    arrays.reduction_map = None;
    arrays.skipped_reduction_map = map.map(|(producer, ..)| producer);
    let dispatch = grid_dispatch(arrays.grid, count, group_count);
    Ok(ChunkPhase {
        entry,
        dispatch,
        partials,
        source_binding,
    })
}

pub(super) fn write_from_leader(
    builder: &mut FuncBuilder,
    place: PlaceId,
    value: ValueRef,
) -> Result<(), OptimizeError> {
    let leader = leader(builder)?;
    guard_if(builder, leader, |builder| store(builder, place, value))
}

pub(super) fn leader(builder: &mut FuncBuilder) -> Result<ValueRef, OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let lane = invocation_value(builder, catalog().known().local_id, &uint)?;
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(BinaryOperator::Equal),
                operands: vec![lane, ValueRef::Const(ConstantValue::U32(0))],
            },
            types::bool_type(),
        )?
        .into())
}

pub(super) fn grid_count(grid: Option<(u32, u32, u32)>, count: &ScalarExpr, width: u32) -> ScalarExpr {
    grid.map_or_else(
        || chunk_count(count, width, 1, 65_535),
        |(x, y, z)| ScalarExpr::U32(x * y * z),
    )
}

pub(super) fn collective_grid_count(
    src: &Decode<'_>,
    name: &str,
    grid: Option<(u32, u32, u32)>,
    count: &ScalarExpr,
    width: u32,
) -> Result<ScalarExpr, OptimizeError> {
    if grid.is_some() {
        return Ok(grid_count(grid, count, width));
    }
    Ok(chunk_count(count, width, 1, src.staged_workgroup_limit(name)?))
}

pub(super) fn grid_dispatch(
    grid: Option<(u32, u32, u32)>,
    count: ScalarExpr,
    group_count: ScalarExpr,
) -> DispatchSize {
    if let Some((x, y, z)) = grid {
        DispatchSize::Fixed {
            x,
            y,
            z,
            explicit: true,
        }
    } else {
        DispatchSize::Computed {
            elements: extent_expr(count),
            groups: [extent_expr(group_count), Expr::Integer(1), Expr::Integer(1)],
        }
    }
}

pub(super) fn chunk_count(count: &ScalarExpr, width: u32, minimum: u32, limit: u32) -> ScalarExpr {
    if let ScalarExpr::U32(count) = count {
        return ScalarExpr::U32(count.div_ceil(width).clamp(minimum, limit));
    }
    let apply = |op: &str, args| ScalarExpr::Apply {
        op: op.into(),
        ty: ScalarType::U32,
        args,
    };
    let width = ScalarExpr::U32(width);
    let div = apply("div", vec![count.clone(), width.clone()]);
    let rem = apply("rem", vec![count.clone(), width]);
    let extra = ScalarExpr::If {
        condition: Box::new(apply("ne", vec![rem, ScalarExpr::U32(0)])),
        yes: Box::new(ScalarExpr::U32(1)),
        no: Box::new(ScalarExpr::U32(0)),
    };
    let rounded = apply("add", vec![div, extra]);
    let nonempty = apply("max", vec![rounded, ScalarExpr::U32(minimum)]);
    apply("min", vec![nonempty, ScalarExpr::U32(limit)])
}

pub(super) fn physical_length(
    builder: &mut FuncBuilder,
    binding: BindingRef,
) -> Result<ValueRef, OptimizeError> {
    let length = builder.push_inst(
        InstKind::Op {
            tag: OpTag::Intrinsic {
                id: catalog().known().storage_len,
                overload_idx: 0,
            },
            operands: vec![
                ValueRef::Const(ConstantValue::U32(binding.set)),
                ValueRef::Const(ConstantValue::U32(binding.binding)),
            ],
        },
        Type::Constructed(TypeName::UInt(32), vec![]),
    )?;
    builder.record_buffer_access(binding, ResourceAccess::Read);
    Ok(length.into())
}
