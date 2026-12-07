//! Indexed reads over stored arrays and planner-selected virtual producers.
use super::{
    callback_body, combine_reduction, integer_cast, lower_pure_value, lower_region, scan_binary,
    serial_range, store, ArrayPlace, Destination, Event, EventResults, Output, Values,
};
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::flow::ControlHeader;
use crate::op::BinaryOperator;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, PlaceId, Terminator, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{LookupMap, SymbolId};
use egglog_engine::TermId;
use std::rc::Rc;

#[derive(Clone)]
pub(super) enum IndexedArray {
    Stored(ArrayPlace),
    Slice {
        base: Rc<Self>,
        offset: ValueRef,
        length: ValueRef,
    },
    Map {
        input: Rc<Self>,
        mapper: TermId,
        captures: Vec<ValueRef>,
    },
    Rows {
        rows: Rc<[Self]>,
        index: ValueRef,
    },
}

impl IndexedArray {
    pub(super) fn slice(
        builder: &mut FuncBuilder,
        base: Self,
        start: ValueRef,
        end: ValueRef,
    ) -> Result<Self, OptimizeError> {
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let offset = integer_cast(builder, start, &uint)?;
        let end = integer_cast(builder, end, &uint)?;
        let length = scan_binary(builder, BinaryOperator::Subtract, end, offset, &uint)?;
        Ok(Self::Slice {
            base: Rc::new(base),
            offset,
            length,
        })
    }

    pub(super) fn lookup<'a>(
        src: &Decode<'_>,
        results: &'a EventResults,
        input: TermId,
    ) -> Result<Option<&'a Self>, OptimizeError> {
        let ("Result", [event, slot]) = src.app(input)? else {
            return Ok(None);
        };
        Ok(match results.get(&(*event, src.usize(*slot)?)) {
            Some(Output::VirtualArray(array)) => Some(array),
            _ => None,
        })
    }

    pub(super) fn length(&self, builder: &mut FuncBuilder) -> Result<ValueRef, OptimizeError> {
        match self {
            Self::Stored(base) => base.length(builder),
            Self::Slice { length, .. } => Ok(*length),
            Self::Map { input, .. } => input.length(builder),
            Self::Rows { rows, .. } => rows.first().ok_or_else(|| invalid("virtual rows"))?.length(builder),
        }
    }

    pub(super) fn element_at(
        &self,
        src: &Decode<'_>,
        builder: &mut FuncBuilder,
        index: ValueRef,
        element_type: &Type,
    ) -> Result<ValueRef, OptimizeError> {
        match self {
            Self::Stored(base) => base.read(builder, index, element_type),
            Self::Slice { base, offset, .. } => {
                let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                let index = scan_binary(builder, BinaryOperator::Add, *offset, index, &uint)?;
                base.element_at(src, builder, index, element_type)
            }
            Self::Map {
                input,
                mapper,
                captures,
            } => {
                let (params, body) = callback_body(src, *mapper)?;
                let [(_, element), capture_params @ ..] = params.as_slice() else {
                    return Err(invalid("streamed mapper arity"));
                };
                if capture_params.len() != captures.len() {
                    return Err(invalid("streamed mapper capture arity"));
                }
                let value = input.element_at(src, builder, index, element)?;
                let locals = params
                    .iter()
                    .map(|(symbol, _)| *symbol)
                    .zip(std::iter::once(value).chain(captures.iter().copied()))
                    .collect();
                let Some(mapped) = lower_region(src, body, builder, locals, Destination::Virtual, None)?
                else {
                    return Err(invalid("streamed map result"));
                };
                Ok(mapped)
            }
            Self::Rows { rows, index: row } => {
                selected_element(src, builder, rows, *row, index, element_type, 0)
            }
        }
    }

    /// Emit one ordered traversal. All consumers of the current item share its read.
    pub(super) fn fold(
        &self,
        src: &Decode<'_>,
        builder: &mut FuncBuilder,
        length: ValueRef,
        item_type: &Type,
        state_type: &Type,
        seed: ValueRef,
        step: impl FnOnce(&mut FuncBuilder, ValueRef, ValueRef, ValueRef) -> Result<ValueRef, OptimizeError>,
    ) -> Result<PlaceId, OptimizeError> {
        let state = builder.new_place(state_type.clone());
        builder.push_void_inst(InstKind::Alloca { result: state })?;
        store(builder, state, seed)?;
        serial_range(builder, length, |b, index| {
            let previous = b.push_inst(InstKind::Load { place: state }, state_type.clone())?.into();
            let item = self.element_at(src, b, index, item_type)?;
            let next = step(b, index, previous, item)?;
            store(b, state, next)
        })?;
        Ok(state)
    }

    pub(super) fn from_expr(
        src: &Decode<'_>,
        builder: &mut FuncBuilder,
        locals: &LookupMap<SymbolId, ValueRef>,
        region: TermId,
        input: TermId,
    ) -> Result<Self, OptimizeError> {
        let ("Result", [id, _]) = src.app(input)? else {
            return Ok(Self::Stored(ArrayPlace::Value(lower_pure_value(
                src,
                builder,
                locals.clone(),
                input,
            )?)));
        };
        let schedule = src.schedule(region)?;
        let map = schedule
            .events
            .iter()
            .find(|event| event.id == *id)
            .ok_or_else(|| invalid("virtual map producer"))?;
        let (base, mapper, captures) = src.map_operands(map.op, map.args)?.single_input_callback()?;
        let base = lower_pure_value(src, builder, locals.clone(), base)?;
        let captures = captures
            .iter()
            .map(|capture| lower_pure_value(src, builder, locals.clone(), *capture))
            .collect::<Result<_, _>>()?;
        Ok(Self::Map {
            input: Rc::new(Self::Stored(ArrayPlace::Value(base))),
            mapper,
            captures,
        })
    }
}

fn selected_element(
    src: &Decode<'_>,
    builder: &mut FuncBuilder,
    rows: &[IndexedArray],
    row: ValueRef,
    column: ValueRef,
    ty: &Type,
    position: i32,
) -> Result<ValueRef, OptimizeError> {
    let Some((first, rest)) = rows.split_first() else {
        return Err(invalid("nonempty virtual row alternatives"));
    };
    if rest.is_empty() {
        return first.element_at(src, builder, column, ty);
    }
    let cond = scan_binary(
        builder,
        BinaryOperator::Equal,
        row,
        ValueRef::Const(ConstantValue::I32(position)),
        &types::bool_type(),
    )?;
    let header = builder.current_block().ok_or_else(|| invalid("virtual row selection header"))?;
    let selected = builder.create_block();
    let remaining = builder.create_block();
    let merge = builder.create_block();
    let value = builder.add_block_param(merge, ty.clone());
    builder.set_control_header(header, ControlHeader::Selection { merge });
    builder.terminate(Terminator::CondBranch {
        cond,
        then_target: selected,
        then_args: vec![],
        else_target: remaining,
        else_args: vec![],
    })?;
    builder.switch_to_block(selected)?;
    let cell = first.element_at(src, builder, column, ty)?;
    builder.terminate(Terminator::Branch {
        target: merge,
        args: vec![cell],
    })?;
    builder.switch_to_block(remaining)?;
    let cell = selected_element(src, builder, rest, row, column, ty, position + 1)?;
    builder.terminate(Terminator::Branch {
        target: merge,
        args: vec![cell],
    })?;
    builder.switch_to_block(merge)?;
    Ok(value.into())
}

pub(super) struct Accumulator {
    params: Vec<(SymbolId, Type)>,
    body: TermId,
    place: PlaceId,
}

impl Accumulator {
    pub(super) fn load(&self, builder: &mut FuncBuilder) -> Result<ValueRef, OptimizeError> {
        Ok(builder.push_inst(InstKind::Load { place: self.place }, self.params[0].1.clone())?.into())
    }

    pub(super) fn advance(
        &self,
        src: &Decode<'_>,
        builder: &mut FuncBuilder,
        item: ValueRef,
    ) -> Result<(), OptimizeError> {
        let left = self.load(builder)?;
        let next = combine_reduction(src, builder, &self.params, self.body, &[], left, item)?;
        store(builder, self.place, next)
    }
}

impl Values<'_, '_> {
    pub(super) fn indexed_array(&mut self, term: TermId) -> Result<IndexedArray, OptimizeError> {
        if let Some(array) = IndexedArray::lookup(self.src, &self.results, term)? {
            return Ok(array.clone());
        }
        Ok(IndexedArray::Stored(self.array_place(term)?))
    }

    pub(super) fn fold_peers(
        &mut self,
        event: TermId,
        members: &[Event],
    ) -> Result<Vec<(Event, Accumulator)>, OptimizeError> {
        let mut peers = Vec::new();
        if let Some(group) = self.src.stream_fold_group(event)? {
            for &member in members {
                if member.id != event && group.contains(&self.src.event_number(member.id)?) {
                    peers.push((member, self.stream_accumulator(member)?));
                }
            }
            if peers.len() + 1 != group.len() {
                return Err(invalid("streamed reduction group members"));
            }
        }
        Ok(peers)
    }

    fn stream_accumulator(&mut self, event: Event) -> Result<Accumulator, OptimizeError> {
        let (("Reduce", [callback]), [neutral, _]) =
            (self.src.app(event.op)?, self.src.vector(event.args)?)
        else {
            return Err(invalid("streamed reduction operands"));
        };
        let (params, body) = callback_body(self.src, *callback)?;
        let [(_, ty), _] = params.as_slice() else {
            return Err(invalid("streamed reduction arity"));
        };
        let neutral = self.value(*neutral)?;
        let place = self.builder.new_place(ty.clone());
        self.builder.push_void_inst(InstKind::Alloca { result: place })?;
        store(self.builder, place, neutral)?;
        Ok(Accumulator { params, body, place })
    }
}
