//! Lower the two dispatches selected for a storage-backed reduction.
use super::super::graphics::bind_inputs;
use super::super::values::{
    callback_body, chunk_bounds, combine_reduction, guard_if, invocation_value, lower_pure_value,
    project_field, read_reduction_element, reduce_workgroup, store, workgroup_geometry, ArrayPlace,
};
use super::dispatch::{member_ids, DomainLength};
use super::extent_expr;
use super::memory::{view, Arrays};
use super::region::finish;
use crate::builtins::catalog;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::host::{DispatchSize, Expr, ModuleInterface, ScalarExpr, ScalarType};
use crate::interface::publish::EntryPoint;
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, PlaceId, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{BindingRef, EntryId, ResourceAccess, SymbolId};
use egglog_engine::TermId;

pub(in crate::egglog) struct ReductionMap {
    pub params: Vec<(SymbolId, Type)>,
    pub body: TermId,
    pub captures: Vec<ValueRef>,
}

pub(super) struct ChunkPhase {
    pub entry: EntryPoint,
    pub dispatch: DispatchSize,
    pub partials: Vec<PartialReduction>,
    pub source_binding: BindingRef,
}

struct Reducer {
    event: TermId,
    source: TermId,
    element: Type,
    params: Vec<(SymbolId, Type)>,
    body: TermId,
    seed: TermId,
}

pub(super) struct PartialReduction {
    event: TermId,
    pub binding: BindingRef,
    element: Type,
}

pub(super) fn bind_partials(
    builder: &mut FuncBuilder,
    arrays: &mut Arrays,
    partials: &[PartialReduction],
) -> Result<(), OptimizeError> {
    for partial in partials {
        let count = physical_length(builder, partial.binding)?;
        let input = view(builder, partial.binding, &partial.element, count)?;
        arrays.partial_reduction_inputs.insert(partial.event, input);
    }
    Ok(())
}

pub(super) fn chunks(
    src: &Decode<'_>,
    name: &str,
    region: TermId,
    params: &[(SymbolId, Type)],
    arrays: &mut Arrays,
    module: &mut ModuleInterface,
    id: EntryId,
    width: u32,
    events: TermId,
    stage_name: String,
) -> Result<ChunkPhase, OptimizeError> {
    let schedule = src.schedule(region)?;
    let selected = member_ids(src, events)?;
    let mut map = None;
    let mut reductions = Vec::with_capacity(schedule.events.len());
    for &event in &schedule.events {
        if !selected.contains(&event.id) {
            continue;
        }
        let args = src.vector(event.args)?;
        if src.event_has_plan(event.id, "StagedFoldMap")? {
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
        let (("Reduce", [callback]), [seed, input], [result]) =
            (src.app(event.op)?, args, src.vector(event.types)?)
        else {
            return Err(invalid("chunk reduction operands"));
        };
        let (params, body) = callback_body(src, *callback)?;
        if params.len() != 2 {
            return Err(invalid("chunk reduction combiner arity"));
        }
        reductions.push(Reducer {
            event: event.id,
            source: *input,
            element: src.ty(*result)?,
            params,
            body,
            seed: *seed,
        });
    }
    let first = reductions.first().ok_or_else(|| invalid("chunk reduction region"))?;
    let input = first.source;
    if reductions.iter().any(|reducer| reducer.source != input) {
        return Err(invalid("common chunk reduction input"));
    }
    let input = if let Some((producer, domain, _, _)) = map {
        if !matches!(src.app(input)?, ("Result", [site, _]) if *site == producer) {
            return Err(invalid("fused reduction producer result"));
        }
        domain
    } else {
        input
    };
    let (source_binding, input_element) =
        arrays.array_input(src, input, &[])?.ok_or_else(|| invalid("storage-backed reduction"))?;
    let count = arrays
        .decode_extent(src, src.planned_length(input))?
        .ok_or_else(|| invalid("staged reduction extent"))?;
    let group_count = collective_grid_count(src, name, arrays.grid, &count, width)?;
    let partials = reductions
        .iter()
        .map(|r| {
            Ok(PartialReduction {
                event: r.event,
                binding: arrays.scratch_binding(&r.element, group_count.clone())?,
                element: r.element.clone(),
            })
        })
        .collect::<Result<Vec<_>, OptimizeError>>()?;
    let mut builder = FuncBuilder::new(
        arrays.inputs.iter().map(|i| i.ty.clone()).collect(),
        types::unit(),
    );
    builder.track_buffer_accesses();
    let (locals, mut accesses) = bind_inputs(src, &mut builder, &arrays.inputs, params, region)?;
    let length =
        DomainLength::new(arrays, module, stage_name.clone(), count.clone())?.read(&mut builder)?;
    let input_element = &input_element;
    let reduction_map = if let Some((_, _, callback, captures)) = map {
        let (params, body) = callback_body(src, callback)?;
        if params.len() != captures.len() + 1 {
            return Err(invalid("fused reduction map capture arity"));
        }
        let captures = captures
            .iter()
            .map(|&capture| lower_pure_value(src, &mut builder, locals.clone(), capture))
            .collect::<Result<Vec<_>, _>>()?;
        Some(ReductionMap {
            params,
            body,
            captures,
        })
    } else {
        None
    };
    let input = view(&mut builder, source_binding, input_element, length)?;
    let (group_id, groups) = workgroup_geometry(&mut builder, arrays.grid)?;
    let seeds = reductions
        .iter()
        .map(|r| lower_pure_value(src, &mut builder, locals.clone(), r.seed))
        .collect::<Result<Vec<_>, _>>()?;
    let state_type = if reductions.len() == 1 {
        first.element.clone()
    } else {
        types::tuple(reductions.iter().map(|r| r.element.clone()).collect())
    };
    let pack = |builder: &mut FuncBuilder, values: Vec<ValueRef>| -> Result<ValueRef, OptimizeError> {
        if let [value] = values.as_slice() {
            return Ok(*value);
        }
        Ok(builder
            .push_inst(
                InstKind::Op {
                    tag: OpTag::Tuple,
                    operands: values,
                },
                state_type.clone(),
            )?
            .into())
    };
    let field = |builder: &mut FuncBuilder, state, i, ty: &Type| {
        if reductions.len() == 1 {
            Ok(state)
        } else {
            project_field(builder, state, i as u32, ty)
        }
    };
    let neutral = pack(&mut builder, seeds)?;
    let (start, chunk_length) = chunk_bounds(&mut builder, length, group_id, groups)?;
    let value = reduce_workgroup(
        &mut builder,
        width,
        neutral,
        start,
        chunk_length,
        &state_type,
        |builder, i| {
            let value = read_reduction_element(
                src,
                builder,
                ArrayPlace::Value(input),
                i,
                &first.params[1].1,
                reduction_map.as_ref(),
            )?;
            pack(builder, vec![value; reductions.len()])
        },
        |builder, left, right| {
            let mut fields = Vec::with_capacity(reductions.len());
            for (i, reducer) in reductions.iter().enumerate() {
                let a = field(builder, left, i, &reducer.element)?;
                let b = field(builder, right, i, &reducer.element)?;
                fields.push(combine_reduction(
                    src,
                    builder,
                    &reducer.params,
                    reducer.body,
                    &[],
                    a,
                    b,
                )?);
            }
            pack(builder, fields)
        },
    )?;
    for (i, partial) in partials.iter().enumerate() {
        let element = &partial.element;
        let result = field(&mut builder, value, i, element)?;
        let partial_view = view(&mut builder, partial.binding, element, groups)?;
        let place = ArrayPlace::Value(partial_view).at(&mut builder, group_id, element)?;
        write_from_leader(&mut builder, place, result)?;
        accesses.insert(partial.binding, ResourceAccess::Write);
    }
    let entry = finish(stage_name, id, width, builder, accesses, arrays)?;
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
