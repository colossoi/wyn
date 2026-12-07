//! Lower the selected virtual array and its consumers without materializing elements.
use super::{
    callback_body, combine_reduction, integer_cast, lower_pure_value, lower_region, scan_binary,
    serial_range, store, ArrayPlace, Destination, Event, EventResults, Output, Values,
};
use crate::egglog::collections::collection_element;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::flow::ControlHeader;
use crate::op::BinaryOperator;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, PlaceId, Terminator, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{LookupMap, SymbolId};
use egglog_engine::TermId;

#[derive(Clone)]
pub(super) enum VirtualArray {
    Array(ArrayPlace),
    Slice {
        base: ArrayPlace,
        offset: ValueRef,
        length: ValueRef,
        array_type: TermId,
    },
    Map {
        input: VirtualMapInput,
        mapper: TermId,
        captures: Vec<ValueRef>,
    },
    Rows {
        rows: TermId,
        index: ValueRef,
        row_type: TermId,
    },
}

#[derive(Clone, Copy)]
pub(super) enum VirtualMapInput {
    Array(ArrayPlace),
    Virtual(TermId),
}

impl VirtualArray {
    pub(super) fn slice(
        builder: &mut FuncBuilder,
        base: ValueRef,
        start: ValueRef,
        end: ValueRef,
        array_type: TermId,
    ) -> Result<Self, OptimizeError> {
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let offset = integer_cast(builder, start, &uint)?;
        let end = integer_cast(builder, end, &uint)?;
        let length = scan_binary(builder, BinaryOperator::Subtract, end, offset, &uint)?;
        Ok(Self::Slice {
            base: ArrayPlace::Value(base),
            offset,
            length,
            array_type,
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

    fn source<'a>(
        src: &Decode<'_>,
        results: &'a EventResults,
        input: TermId,
    ) -> Result<&'a Self, OptimizeError> {
        let Some(array) = Self::lookup(src, results, input)? else {
            return Err(invalid("virtual array producer"));
        };
        Ok(array)
    }

    pub(super) fn length(
        &self,
        src: &Decode<'_>,
        results: &EventResults,
        builder: &mut FuncBuilder,
    ) -> Result<ValueRef, OptimizeError> {
        match self {
            Self::Array(base) => base.length(builder),
            Self::Slice { length, .. } => Ok(*length),
            Self::Map {
                input: VirtualMapInput::Array(base),
                ..
            } => base.length(builder),
            Self::Map {
                input: VirtualMapInput::Virtual(input),
                ..
            } => Self::source(src, results, *input)?.length(src, results, builder),
            Self::Rows { rows, .. } => {
                let first = *src.vector(*rows)?.first().ok_or_else(|| invalid("virtual rows"))?;
                Self::source(src, results, first)?.length(src, results, builder)
            }
        }
    }

    pub(super) fn element_at(
        &self,
        src: &Decode<'_>,
        results: &EventResults,
        builder: &mut FuncBuilder,
        index: ValueRef,
        element_type: &Type,
    ) -> Result<ValueRef, OptimizeError> {
        match self {
            Self::Array(base) => base.read(builder, index, element_type),
            Self::Slice {
                base,
                offset,
                array_type,
                ..
            } => {
                let array_type = src.ty(*array_type)?;
                let Some(element) = collection_element(types::strip_existentials(&array_type)) else {
                    return Err(invalid("virtual slice element type"));
                };
                let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                let index = scan_binary(builder, BinaryOperator::Add, *offset, index, &uint)?;
                base.read(builder, index, &element)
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
                let value = match input {
                    VirtualMapInput::Array(base) => base.read(builder, index, element)?,
                    VirtualMapInput::Virtual(input) => Self::source(src, results, *input)?
                        .element_at(src, results, builder, index, element)?,
                };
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
            Self::Rows {
                rows,
                index: row,
                row_type,
            } => {
                let ty = src.ty(*row_type)?;
                let element = collection_element(&ty).ok_or_else(|| invalid("virtual row element"))?;
                selected_element(
                    src,
                    results,
                    builder,
                    src.vector(*rows)?,
                    *row,
                    index,
                    &element,
                    0,
                )
            }
        }
    }

    pub(super) fn from_expr(
        src: &Decode<'_>,
        builder: &mut FuncBuilder,
        locals: &LookupMap<SymbolId, ValueRef>,
        region: TermId,
        input: TermId,
    ) -> Result<Self, OptimizeError> {
        let ("Result", [id, _]) = src.app(input)? else {
            return Ok(Self::Array(ArrayPlace::Value(lower_pure_value(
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
        let mapper = match src.app(map.op)? {
            ("CapturedMap", [mapper]) => *mapper,
            ("Map", [callbacks]) => {
                let [mapper] = src.vector(*callbacks)? else {
                    return Err(invalid("virtual map callback"));
                };
                *mapper
            }
            _ => return Err(invalid("planned virtual map")),
        };
        let [base, captures @ ..] = src.vector(map.args)? else {
            return Err(invalid("virtual map operands"));
        };
        let base = lower_pure_value(src, builder, locals.clone(), *base)?;
        let captures = captures
            .iter()
            .map(|capture| lower_pure_value(src, builder, locals.clone(), *capture))
            .collect::<Result<_, _>>()?;
        Ok(Self::Map {
            input: VirtualMapInput::Array(ArrayPlace::Value(base)),
            mapper,
            captures,
        })
    }
}

fn selected_element(
    src: &Decode<'_>,
    results: &EventResults,
    builder: &mut FuncBuilder,
    rows: &[TermId],
    row: ValueRef,
    column: ValueRef,
    ty: &Type,
    position: i32,
) -> Result<ValueRef, OptimizeError> {
    let Some((&first, rest)) = rows.split_first() else {
        return Err(invalid("nonempty virtual row alternatives"));
    };
    let first = VirtualArray::source(src, results, first)?;
    if rest.is_empty() {
        return first.element_at(src, results, builder, column, ty);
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
    let cell = first.element_at(src, results, builder, column, ty)?;
    builder.terminate(Terminator::Branch {
        target: merge,
        args: vec![cell],
    })?;
    builder.switch_to_block(remaining)?;
    let cell = selected_element(src, results, builder, rest, row, column, ty, position + 1)?;
    builder.terminate(Terminator::Branch {
        target: merge,
        args: vec![cell],
    })?;
    builder.switch_to_block(merge)?;
    Ok(value.into())
}

struct Accumulator {
    params: Vec<(SymbolId, Type)>,
    body: TermId,
    place: PlaceId,
}

impl Accumulator {
    fn load(&self, builder: &mut FuncBuilder) -> Result<ValueRef, OptimizeError> {
        Ok(builder.push_inst(InstKind::Load { place: self.place }, self.params[0].1.clone())?.into())
    }
}

impl Values<'_, '_> {
    pub(super) fn virtual_map(
        &mut self,
        input: TermId,
        mapper: TermId,
    ) -> Result<VirtualArray, OptimizeError> {
        let input = if VirtualArray::lookup(self.src, &self.results, input)?.is_some() {
            VirtualMapInput::Virtual(input)
        } else {
            VirtualMapInput::Array(self.array_place(input)?)
        };
        Ok(VirtualArray::Map {
            input,
            mapper,
            captures: vec![],
        })
    }

    pub(super) fn fold_stream(
        &mut self,
        event: Event,
        array: VirtualArray,
        members: &[Event],
        to: Destination,
    ) -> Result<Output, OptimizeError> {
        let src = self.src;
        let mut accumulators = vec![(event, self.stream_accumulator(event)?)];
        if let Some(group) = src.stream_fold_group(event.id)? {
            for &member in members {
                if member.id != event.id && group.contains(&src.event_number(member.id)?) {
                    accumulators.push((member, self.stream_accumulator(member)?));
                }
            }
            if accumulators.len() != group.len() {
                return Err(invalid("streamed reduction group members"));
            }
        }

        let results = &self.results;
        let length = array.length(src, results, self.builder)?;
        serial_range(self.builder, length, |builder, index| {
            let item = array.element_at(src, results, builder, index, &accumulators[0].1.params[1].1)?;
            for (_, acc) in &accumulators {
                let left = acc.load(builder)?;
                let next = combine_reduction(src, builder, &acc.params, acc.body, &[], left, item)?;
                store(builder, acc.place, next)?;
            }
            Ok(())
        })?;
        let Some(((_, first), rest)) = accumulators.split_first() else {
            return Err(invalid("nonempty streamed reduction group"));
        };
        let first = Output::Value(first.load(self.builder)?).deliver(to, self.builder)?;
        for (member, acc) in rest {
            let target = self.event_destination(*member)?;
            let output = Output::Value(acc.load(self.builder)?).deliver(target, self.builder)?;
            if self.results.insert((member.id, 0), output).is_some() {
                return Err(invalid("distinct streamed reduction"));
            }
        }
        Ok(first)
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
