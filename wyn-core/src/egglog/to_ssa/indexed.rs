//! Emit the graph's indexed reduction and range scatter plans.
use super::masked::{apply, lane};
use super::scan_binary;
use super::{
    callback_body, clamp_range_length, grid_stride, in_bounds, index_range, integer_cast, invalid,
    invocation_value, lower_region, project_field, scan_tiles, store, view, ArrayPlace, Destination,
    Output, ReductionMap, Values,
};
use crate::builtins::catalog;
use crate::egglog::region::Event;
use crate::egglog::OptimizeError;
use crate::flow::ControlHeader;
use crate::op::BinaryOperator;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{AtomicOp, ConstantValue, InstKind, PlaceId, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use egglog_engine::TermId;

impl Values<'_, '_> {
    pub(super) fn bind_index_mapper(&mut self, event: &Event) -> Result<(), OptimizeError> {
        let ("Map", [callbacks]) = self.src.app(event.op)? else {
            return Err(invalid("planned index map"));
        };
        let [callback] = self.src.vector(*callbacks)? else {
            return Err(invalid("planned index callback"));
        };
        let (params, body) = callback_body(self.src, *callback)?;
        let Some(arrays) = self.arrays.as_deref_mut() else {
            return Err(invalid("indexed map outside compute"));
        };
        arrays.reduction_map = Some(ReductionMap {
            params,
            body,
            captures: Vec::new(),
        });
        Ok(())
    }

    pub(super) fn range_scatter(
        &mut self,
        destination: TermId,
        range: TermId,
        capacity: u32,
        width: u32,
        ty: Type,
    ) -> Result<Output, OptimizeError> {
        let src = self.src;
        let ("RangeValue", [_, args]) = src.app(range)? else {
            return Err(invalid("planned scatter range"));
        };
        let [_, count] = src.vector(*args)? else {
            return Err(invalid("planned scatter count"));
        };
        let count = self.value(*count)?;
        let dest = self.value(destination)?;
        let Some(mapper) = self.arrays.as_ref().and_then(|arrays| arrays.reduction_map.as_ref()) else {
            return Err(invalid("scatter value mapper"));
        };
        let [(parameter, _)] = mapper.params.as_slice() else {
            return Err(invalid("scatter map parameter"));
        };
        let element =
            types::strip_existentials(&ty).elem_type().ok_or_else(|| invalid("scatter element"))?;
        let length = clamp_range_length(self.builder, count)?;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let length = integer_cast(self.builder, length, &uint)?;
        grid_stride(self.builder, length, None, width, |builder, lane| {
            in_bounds(builder, lane, literal(capacity), |builder| {
                let index = integer_cast(builder, lane, &types::i32())?;
                let locals = [(*parameter, index)].into_iter().collect();
                let value = lower_region(src, mapper.body, builder, locals, Destination::Virtual, None)?
                    .ok_or_else(|| invalid("scatter mapped value"))?;
                let place = ArrayPlace::Value(dest).at(builder, lane, element)?;
                store(builder, place, value)
            })
        })?;
        Ok(Output::Value(dest))
    }

    pub(super) fn indexed_lanes(&mut self, plan: TermId, width: u32) -> Result<(), OptimizeError> {
        let src = self.src;
        let ("IndexedLanes", [source, prefix, writers, publications]) = src.app(plan)? else {
            return Err(invalid("indexed traversal"));
        };
        let (input, length, dimensions) = match src.app(*source)? {
            ("ElementDomain", [source]) => {
                let input = self.array_place(*source)?;
                (Some(input), input.length(self.builder)?, Vec::new())
            }
            ("CoordinateDomain", [axes, cells]) => {
                let shape =
                    src.vector(*axes)?.iter().map(|&n| src.u32(n)).collect::<Result<Vec<_>, _>>()?;
                (None, literal(src.u32(*cells)?), shape)
            }
            _ => return Err(invalid("indexed iteration domain")),
        };
        let word = types::i32();
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let lane_id = invocation_value(self.builder, catalog().known().local_id, &uint)?;
        let stride = literal(width);
        let mut writers_out = Vec::new();
        let mut tallies = Vec::new();
        for &writer in src.set(*writers)? {
            if matches!(src.app(writer)?, ("TallyBuckets", _)) {
                tallies.push(self.tally(writer, lane_id, stride)?);
                continue;
            }
            let ("UpdateBins", [init, buckets, mapper, combine, operation, id, post]) = src.app(writer)?
            else {
                return Err(invalid("indexed writer"));
            };
            let operation = match src.app(*operation)? {
                ("IndexedAdd", []) => AtomicOp::Add,
                ("IndexedAnd", []) => AtomicOp::And,
                ("IndexedOr", []) => AtomicOp::Or,
                ("IndexedXor", []) => AtomicOp::Xor,
                ("IndexedMax" | "IndexedRetry", []) => AtomicOp::CompareExchange,
                _ => return Err(invalid("indexed combiner")),
            };
            let size = literal(src.u32(*buckets)?);
            let binding = *self
                .arrays
                .as_ref()
                .and_then(|a| a.outputs.get(id))
                .ok_or_else(|| invalid("indexed output binding"))?;
            let initial = self.array_place(*init)?;
            let value = view(self.builder, binding, &word, size)?;
            let target = ArrayPlace::Value(value);
            index_range(self.builder, size, lane_id, stride, |b, i| {
                let item = initial.read(b, i, &word)?;
                let place = target.at(b, i, &word)?;
                store(b, place, item)
            })?;
            writers_out.push((target, size, *mapper, *combine, operation, *post));
            self.results.insert((*id, 0), Output::Value(value));
        }
        self.builder.push_void_inst(InstKind::StorageBarrier)?;
        let mut prefix_outputs = Vec::new();
        for &event in src.set(*publications)? {
            let ("Eval", [id, ..]) = src.app(event)? else {
                return Err(invalid("indexed prefix export"));
            };
            let binding = *self
                .arrays
                .as_ref()
                .and_then(|a| a.outputs.get(id))
                .ok_or_else(|| invalid("prefix output binding"))?;
            let value = view(self.builder, binding, &word, length)?;
            self.results.insert((*id, 0), Output::Value(value));
            prefix_outputs.push(ArrayPlace::Value(value));
        }
        let update = |b: &mut FuncBuilder, i, value| {
            if !tallies.is_empty() {
                let mut flat = i;
                let mut coordinates = Vec::with_capacity(dimensions.len());
                for &width in dimensions.iter().rev() {
                    let divisor = literal(width.max(1));
                    coordinates.push(scan_binary(b, BinaryOperator::Remainder, flat, divisor, &uint)?);
                    flat = scan_binary(b, BinaryOperator::Divide, flat, divisor, &uint)?;
                }
                coordinates.reverse();
                for tally in &tallies {
                    tally.update(src, b, &coordinates)?;
                }
            }
            for prefix in &prefix_outputs {
                let place = prefix.at(b, i, &word)?;
                store(b, place, value)?;
            }
            for &(target, size, mapper, combine, operation, _) in &writers_out {
                let index = apply(src, b, mapper, &[value])?;
                let index = integer_cast(b, index, &uint)?;
                in_bounds(b, index, size, |b| {
                    let place = target.at(b, index, &word)?;
                    if operation == AtomicOp::CompareExchange {
                        retry_atomic(b, place, &word, |b, prev| apply(src, b, combine, &[prev, value]))?;
                    } else {
                        b.push_inst(
                            InstKind::Atomic {
                                place,
                                op: operation,
                                values: vec![value],
                            },
                            word.clone(),
                        )?;
                    }
                    Ok(())
                })?;
            }
            Ok(())
        };
        match src.app(*prefix)? {
            ("CountOnly", []) => {
                index_range(self.builder, length, lane_id, stride, |b, i| {
                    let value = match input {
                        Some(array) => array.read(b, i, &word)?,
                        None => i,
                    };
                    update(b, i, value)
                })?;
            }
            ("CountAndPrefix", [f, seed, mapped]) => {
                let neutral = self.value(*seed)?;
                let input = input.ok_or_else(|| invalid("indexed prefix source"))?;
                scan_tiles(
                    self.builder,
                    width,
                    literal(0),
                    length,
                    |b, i| {
                        let item = input.read(b, i, &word)?;
                        lane(src, b, *mapped, item)
                    },
                    update,
                    neutral,
                    &word,
                    |b, a, c| apply(src, b, *f, &[a, c]),
                )?;
            }
            _ => return Err(invalid("indexed prefix")),
        }
        self.builder.push_void_inst(InstKind::StorageBarrier)?;
        for tally in tallies {
            tally.finish(self)?;
        }
        for (target, size, _, _, _, post) in writers_out {
            if !matches!(src.app(post)?, ("LaneItem", [])) {
                index_range(self.builder, size, lane_id, stride, |b, i| {
                    let value = target.read(b, i, &word)?;
                    let value = lane(src, b, post, value)?;
                    let place = target.at(b, i, &word)?;
                    store(b, place, value)
                })?;
            }
        }
        Ok(())
    }
}

fn retry_atomic(
    builder: &mut FuncBuilder,
    place: PlaceId,
    element: &Type,
    replace: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<ValueRef, OptimizeError>,
) -> Result<(), OptimizeError> {
    let initial = builder
        .push_inst(
            InstKind::Atomic {
                place,
                op: AtomicOp::Load,
                values: vec![],
            },
            element.clone(),
        )?
        .into();
    let header = builder.create_block();
    let retry = builder.create_block();
    let done = builder.create_block();
    let previous = builder.add_block_param(header, element.clone()).into();
    builder.terminate(Terminator::Branch {
        target: header,
        args: vec![initial],
    })?;
    builder.switch_to_block(header)?;
    builder.set_control_header(
        header,
        ControlHeader::Loop {
            merge: done,
            continue_block: retry,
        },
    );
    let replacement = replace(builder, previous)?;
    let boolean = types::bool_type();
    let ty = types::tuple(vec![element.clone(), boolean.clone()]);
    let exchanged = builder
        .push_inst(
            InstKind::Atomic {
                place,
                op: AtomicOp::CompareExchange,
                values: vec![previous, replacement],
            },
            ty,
        )?
        .into();
    let observed = project_field(builder, exchanged, 0, element)?;
    let success = project_field(builder, exchanged, 1, &boolean)?;
    builder.terminate(Terminator::CondBranch {
        cond: success,
        then_target: done,
        then_args: vec![],
        else_target: retry,
        else_args: vec![],
    })?;
    builder.switch_to_block(retry)?;
    builder.terminate(Terminator::Branch {
        target: header,
        args: vec![observed],
    })?;
    builder.switch_to_block(done)?;
    Ok(())
}

fn literal(n: u32) -> ValueRef {
    ValueRef::Const(ConstantValue::U32(n))
}
