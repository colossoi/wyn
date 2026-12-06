//! Emit the scheduled members of a region and read its return value.
use super::compute::memory::{view, Arrays, ExtentBindings, LoopUpload};
use super::compute::reduction::ReductionMap;
use super::compute::scan::Phase as ScanPhase;
use crate::ast::Span;
use crate::builtins::{catalog, BuiltinId, BuiltinLowering, Purity};
use crate::egglog::collections::collection_element;
use crate::egglog::destinations::{
    Activation, CarryStorage, CollectionStorage, Representation, SharedBacking, StoragePlacement, Traversal,
};
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::region::Event;
use crate::egglog::OptimizeError;
use crate::flow::ControlHeader;
use crate::op::{BinaryOperator, OpTag, PureViewSource, UnaryOperator};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::storage_value_type;
use crate::ssa::types::{ConstantValue, InstKind, PlaceId, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{LookupMap, SymbolId};
use egglog_engine::{ast::Literal, Term, TermId};

#[path = "bucket.rs"]
mod bucket;
#[path = "indexed.rs"]
mod indexed;
#[path = "rectangular.rs"]
mod rectangular;
#[path = "stream.rs"]
mod stream;
#[path = "subgroups.rs"]
mod subgroups;
#[path = "workgroup_rows.rs"]
mod workgroup_rows;
use stream::VirtualArray;

/// Actual output of one invocation in this SSA function.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::egglog) enum Destination {
    Virtual,
    Place(PlaceId),
    Buffer(ValueRef),
    Discard,
}

#[derive(Clone)]
enum Output {
    Value(ValueRef),
    VirtualArray(VirtualArray),
    PrivateArray(PlaceId, ValueRef),
    Scratch(ArrayPlace),
    IndexedAddress(PlaceId, TermId),
    Delivered(Destination),
}

type EventResults = LookupMap<(TermId, usize), Output>;

impl Output {
    fn value(&self, builder: &mut FuncBuilder) -> Result<ValueRef, OptimizeError> {
        match *self {
            Self::Value(value) | Self::Scratch(ArrayPlace::Value(value)) => Ok(value),
            Self::PrivateArray(place, length) | Self::Scratch(ArrayPlace::Local(place, length)) => {
                let value = builder
                    .push_inst(InstKind::Load { place }, builder.place_elem_ty(place).clone())?
                    .into();
                builder.record_length(value, length);
                Ok(value)
            }
            Self::VirtualArray(_) | Self::IndexedAddress(..) | Self::Delivered(_) => {
                Err(invalid("virtual result"))
            }
        }
    }

    fn deliver(self, to: Destination, builder: &mut FuncBuilder) -> Result<Self, OptimizeError> {
        match (self, to) {
            (output @ Self::VirtualArray(_), Destination::Virtual) => Ok(output),
            (_, Destination::Discard) => Ok(Self::Delivered(to)),
            (
                output @ (Self::Value(_) | Self::PrivateArray(..) | Self::Scratch(_) | Self::IndexedAddress(..)),
                Destination::Virtual,
            ) => Ok(output),
            (output @ (Self::Value(_) | Self::PrivateArray(..) | Self::Scratch(_)), Destination::Place(place)) => {
                let value = output.value(builder)?;
                store(builder, place, value)?;
                Ok(Self::Delivered(to))
            }
            (output @ (Self::Value(_) | Self::PrivateArray(..) | Self::Scratch(_)), Destination::Buffer(buffer)) => {
                let value = output.value(builder)?;
                let ty = builder.func().value_ref_type(value);
                let element = collection_element(&ty)
                    .filter(|_| ty.is_array())
                    .ok_or(OptimizeError::Unsupported("scalar delivered to array buffer"))?;
                let length = array_length(builder, value)?;
                copy_array(builder, value, buffer, &element, length)?;
                Ok(Self::Delivered(to))
            }
            (output @ Self::Delivered(previous), _) if previous == to => Ok(output),
            _ => Err(invalid("matching forwarded destination")),
        }
    }
}

pub(in crate::egglog) fn lower_region(
    src: &Decode<'_>,
    body: TermId,
    builder: &mut FuncBuilder,
    params: LookupMap<SymbolId, ValueRef>,
    actual: Destination,
    traversal: Option<Traversal>,
) -> Result<Option<ValueRef>, OptimizeError> {
    emit_region(
        src,
        body,
        builder,
        params,
        actual,
        traversal,
        None,
        src.storage_for(Activation::Invocation)?,
        LookupMap::default(),
        ExtentBindings::default(),
    )
}

pub(super) fn lower_region_with_arrays(
    src: &Decode<'_>,
    body: TermId,
    builder: &mut FuncBuilder,
    params: LookupMap<SymbolId, ValueRef>,
    actual: Destination,
    traversal: Option<Traversal>,
    arrays: &mut Arrays,
) -> Result<Option<ValueRef>, OptimizeError> {
    emit_region(
        src,
        body,
        builder,
        params,
        actual,
        traversal,
        Some(arrays),
        src.storage_for(Activation::Dispatch)?,
        LookupMap::default(),
        ExtentBindings::default(),
    )
}

fn emit_region(
    src: &Decode<'_>,
    body: TermId,
    builder: &mut FuncBuilder,
    params: LookupMap<SymbolId, ValueRef>,
    actual: Destination,
    traversal: Option<Traversal>,
    arrays: Option<&mut Arrays>,
    placement: StoragePlacement,
    values: LookupMap<TermId, ValueRef>,
    extents: ExtentBindings,
) -> Result<Option<ValueRef>, OptimizeError> {
    let output = Values {
        calls: &mut Vec::new(),
        arrays,
        placement,
        extents,
        traversal,
        actual,
        src,
        builder,
        params,
        values,
        results: LookupMap::default(),
        reusable: LookupMap::default(),
    }
    .region(body, actual)?;
    match output {
        Some(output @ (Output::Value(_) | Output::PrivateArray(..) | Output::Scratch(_))) => {
            Ok(Some(output.value(builder)?))
        }
        Some(Output::IndexedAddress(..) | Output::VirtualArray(_)) => {
            Err(invalid("local result escaped its region"))
        }
        Some(Output::Delivered(_)) => Ok(None),
        None if matches!(actual, Destination::Place(_) | Destination::Buffer(_)) => {
            Err(invalid("value for output place"))
        }
        None => Ok(None),
    }
}

pub(super) fn lower_pure_value(
    src: &Decode<'_>,
    builder: &mut FuncBuilder,
    params: LookupMap<SymbolId, ValueRef>,
    term: TermId,
) -> Result<ValueRef, OptimizeError> {
    Values {
        calls: &mut vec![],
        arrays: None,
        placement: StoragePlacement::Private,
        extents: ExtentBindings::default(),
        src,
        traversal: None,
        actual: Destination::Virtual,
        builder,
        params,
        values: LookupMap::default(),
        results: LookupMap::default(),
        reusable: LookupMap::default(),
    }
    .value(term)
}

pub(super) fn lower_reduction_chunk(
    src: &Decode<'_>,
    event: Event,
    builder: &mut FuncBuilder,
    params: LookupMap<SymbolId, ValueRef>,
    arrays: &mut Arrays,
    width: u32,
) -> Result<ValueRef, OptimizeError> {
    let mut values = Values {
        calls: &mut vec![],
        arrays: Some(arrays),
        placement: src.storage_for(Activation::Dispatch)?,
        extents: ExtentBindings::default(),
        src,
        traversal: Some(Traversal::FoldChunk(width)),
        actual: Destination::Virtual,
        builder,
        params,
        values: LookupMap::default(),
        results: LookupMap::default(),
        reusable: LookupMap::default(),
    };
    let output = values
        .event(event, Destination::Virtual, &[])?
        .ok_or_else(|| invalid("partial reduction result"))?;
    output.value(builder)
}

pub(super) fn lower_dispatch_members(
    src: &Decode<'_>,
    builder: &mut FuncBuilder,
    params: LookupMap<SymbolId, ValueRef>,
    arrays: &mut Arrays,
    members: &[Event],
    exports: &[TermId],
    traversal: Traversal,
) -> Result<Vec<ValueRef>, OptimizeError> {
    let mut values = Values {
        calls: &mut Vec::new(),
        arrays: Some(arrays),
        placement: src.storage_for(Activation::Dispatch)?,
        extents: ExtentBindings::default(),
        traversal: Some(traversal),
        actual: Destination::Virtual,
        src,
        builder,
        params,
        values: LookupMap::default(),
        results: EventResults::default(),
        reusable: LookupMap::default(),
    };
    for &event in members {
        if let Some(output) = values.event(event, Destination::Virtual, members)? {
            values.results.insert((event.id, 0), output);
        }
    }
    exports
        .iter()
        .map(|&event| {
            let Some(output) = values.results.get(&(event, 0)) else {
                return Err(invalid("dispatch export"));
            };
            output.value(values.builder)
        })
        .collect()
}

enum LoopTest {
    Range {
        binder: TermId,
        bound: ValueRef,
        input: Option<ValueRef>,
    },
    While(TermId),
}

/// Pure expressions have a dominance-scoped cache. Event results belong to one activation.
struct Values<'a, 'dag> {
    calls: &'a mut Vec<TermId>,
    arrays: Option<&'a mut Arrays>,
    placement: StoragePlacement,
    extents: ExtentBindings,
    src: &'a Decode<'dag>,
    traversal: Option<Traversal>,
    actual: Destination,
    builder: &'a mut FuncBuilder,
    params: LookupMap<SymbolId, ValueRef>,
    values: LookupMap<TermId, ValueRef>,
    results: EventResults,
    reusable: LookupMap<i64, ValueRef>,
}

impl Values<'_, '_> {
    fn region(&mut self, id: TermId, to: Destination) -> Result<Option<Output>, OptimizeError> {
        let schedule = self.src.schedule(id)?;
        if schedule.captures.iter().any(|key| !self.results.contains_key(key)) {
            return Err(invalid("event result in enclosing activation"));
        }
        for event in &schedule.events {
            // A fused traversal delivers each member's result at the first fold.
            if self.results.contains_key(&(event.id, 0)) {
                continue;
            }
            let fused_map = match self.traversal {
                Some(Traversal::AtomicIndexed(plan)) => Some(plan.map),
                Some(Traversal::RangeScatter { map, .. }) => Some(map),
                _ => None,
            };
            if let Some(map) = fused_map {
                if self.src.event_number(event.id)? == map {
                    self.bind_index_mapper(event)?;
                    continue;
                }
            }
            if let Some(&LoopUpload::Result(value)) =
                self.arrays.as_ref().and_then(|arrays| arrays.loop_uploads.get(&event.id))
            {
                self.results.insert((event.id, 0), Output::Value(value));
                continue;
            }
            if let Some(mapped) = self.arrays.as_ref().and_then(|arrays| arrays.scan_map.as_ref()) {
                if mapped.event == event.id {
                    if let Some(output) = mapped.output {
                        self.results.insert((event.id, 0), Output::Value(output));
                        continue;
                    }
                    return Ok(None);
                }
            }
            if self.arrays.as_ref().is_some_and(|arrays| arrays.skipped_reduction_map == Some(event.id)) {
                continue;
            }
            let target = self.event_destination(*event)?;
            let number = if self.src.reused_partials.is_empty() {
                None
            } else {
                Some(self.src.event_number(event.id)?)
            };
            let reusable = number
                .and_then(|id| self.src.reused_partials.get(&id))
                .and_then(|source| self.reusable.get(source))
                .copied();
            let value = if let Some(value) = reusable {
                Some(Output::Value(value).deliver(target, self.builder)?)
            } else {
                self.event(*event, target, &schedule.events)?
            };
            if let (Some(id), Some(Output::Value(value))) = (number, &value) {
                self.reusable.insert(id, *value);
            }
            if let Some(value) = value {
                if self.results.insert((event.id, 0), value).is_some() {
                    return Err(invalid("distinct event site"));
                }
            }
        }
        let result = match self.src.app(schedule.result)? {
            ("UnitLit", []) => None,
            ("Result", [site, slot]) => {
                let Some(output) = self.results.get(&(*site, self.src.usize(*slot)?)) else {
                    return Err(invalid("scheduled region result"));
                };
                Some(output.clone().deliver(to, self.builder)?)
            }
            _ if to == Destination::Discard => Some(Output::Delivered(to)),
            _ => Some(Output::Value(self.value(schedule.result)?).deliver(to, self.builder)?),
        };
        for event in schedule.events {
            self.results.remove(&(event.id, 0));
        }
        Ok(result)
    }

    fn event_destination(&self, event: Event) -> Result<Destination, OptimizeError> {
        if let Some((writer, view)) = self.arrays.as_ref().and_then(|arrays| arrays.dispatch_output) {
            if event.id == writer {
                return Ok(Destination::Buffer(view));
            }
        }
        match self.src.vector(event.types)? {
            [] => Ok(Destination::Discard),
            [_] => match self.src.output_dest(event.id, 0)? {
                Representation::Virtual => Ok(Destination::Virtual),
                Representation::OutputParameter(0) => Ok(self.actual),
                Representation::Discard => Ok(Destination::Discard),
                _ => Err(OptimizeError::Unsupported(
                    "event destination outside the current ABI",
                )),
            },
            _ => Err(OptimizeError::Unsupported("multi-result event")),
        }
    }

    fn storage_index_address(
        &self,
        site: TermId,
        slot: TermId,
    ) -> Result<(PlaceId, TermId), OptimizeError> {
        match self.results.get(&(site, self.src.usize(slot)?)) {
            Some(&Output::IndexedAddress(place, ty)) => Ok((place, ty)),
            _ => Err(invalid("planned storage index address")),
        }
    }

    fn storage_index(
        &mut self,
        base: TermId,
        index: TermId,
        result_type: TermId,
        load: bool,
        span: Option<Span>,
    ) -> Result<Output, OptimizeError> {
        let index = self.value(index)?;
        let (ty, parent) = match self.src.app(base)? {
            ("Param", [_, ty]) => (*ty, None),
            ("Result", [site, slot]) => {
                let (place, ty) = self.storage_index_address(*site, *slot)?;
                (ty, Some(place))
            }
            ("TupleProj", [row, tuple, field]) => {
                let ("Result", [site, slot]) = self.src.app(*tuple)? else {
                    return Err(invalid("planned storage index tuple"));
                };
                let (place, _) = self.storage_index_address(*site, *slot)?;
                let result = self.builder.new_place(storage_value_type(&self.src.ty(*row)?));
                let index = ValueRef::Const(ConstantValue::U32(self.src.u32(*field)?));
                self.builder
                    .push_void_inst_with_span(InstKind::PlaceIndex { place, index, result }, span)?;
                (*row, Some(result))
            }
            _ => return Err(invalid("planned storage index base")),
        };
        let ty = self.src.ty(ty)?;
        let Some(element) = collection_element(types::strip_existentials(&ty)) else {
            return Err(invalid("planned storage index element"));
        };
        let element = storage_value_type(&element);
        let result = self.builder.new_place(element.clone());
        let address = if let Some(place) = parent {
            InstKind::PlaceIndex { place, index, result }
        } else {
            InstKind::ViewIndex {
                view: self.value(base)?,
                index,
                result,
            }
        };
        self.builder.push_void_inst_with_span(address, span)?;
        if load {
            let value = self.builder.push_evaluation(InstKind::Load { place: result }, element, span)?;
            Ok(Output::Value(value.into()))
        } else {
            Ok(Output::IndexedAddress(result, result_type))
        }
    }

    fn storage_column_index(
        &mut self,
        mut base: TermId,
        index: TermId,
        array: &Type,
        target: TermId,
        span: Option<Span>,
    ) -> Result<Output, OptimizeError> {
        let mut fields = Vec::new();
        while let ("TupleProj", [_, parent, field]) = self.src.app(base)? {
            fields.push(self.src.u32(*field)?);
            base = *parent;
        }
        let Some(row) = collection_element(types::strip_existentials(array)) else {
            return Err(invalid("planned storage column row type"));
        };
        let mut physical = storage_value_type(&row);
        let mut place = self.builder.new_place(physical.clone());
        let view = self.value(base)?;
        let index = self.value(index)?;
        self.builder.push_void_inst_with_span(
            InstKind::ViewIndex {
                view,
                index,
                result: place,
            },
            span,
        )?;
        for field in fields.into_iter().rev() {
            let Type::Constructed(TypeName::Tuple(_), types) = &physical else {
                return Err(invalid("planned storage column tuple"));
            };
            let Some(field_ty) = types.get(field as usize) else {
                return Err(invalid("planned storage column field"));
            };
            physical = field_ty.clone();
            let result = self.builder.new_place(physical.clone());
            let index = ValueRef::Const(ConstantValue::U32(field));
            self.builder.push_void_inst_with_span(InstKind::PlaceIndex { place, index, result }, span)?;
            place = result;
        }
        let value = self.builder.push_evaluation(InstKind::Load { place }, physical, span)?;
        let value = storage_cast(self.builder, value.into(), &self.src.ty(target)?)?;
        Ok(Output::Value(value))
    }

    fn array_place(&mut self, term: TermId) -> Result<ArrayPlace, OptimizeError> {
        if let ("Result", [site, slot]) = self.src.app(term)? {
            if let Some(result) = self.results.get(&(*site, self.src.usize(*slot)?)) {
                match result {
                    Output::PrivateArray(place, length) => return Ok(ArrayPlace::Local(*place, *length)),
                    Output::Scratch(place) => return Ok(*place),
                    _ => {}
                }
            }
        }
        Ok(ArrayPlace::Value(self.value(term)?))
    }

    fn event(
        &mut self,
        event: Event,
        to: Destination,
        members: &[Event],
    ) -> Result<Option<Output>, OptimizeError> {
        if let Some(&value) = self.arrays.as_ref().and_then(|arrays| arrays.prefix_results.get(&event.id)) {
            return value.map(|value| Output::Value(value).deliver(to, self.builder)).transpose();
        }
        let src = self.src;
        let span = src.spans.get(&event.id).copied();
        let args = src.vector(event.args)?;
        let types = src.vector(event.types)?;
        match (src.app(event.op)?, args) {
            (("Map", [callbacks]), [input]) => {
                if src.event_has_plan(event.id, "ElideScratchMap")? {
                    return Ok(None);
                }
                if src.event_has_plan(event.id, "VirtualMap")? {
                    let [mapper] = src.vector(*callbacks)? else {
                        return Err(invalid("streamed map mapper"));
                    };
                    let array = self.virtual_map(*input, *mapper)?;
                    return Ok(Some(Output::VirtualArray(array).deliver(to, self.builder)?));
                }
                let [ty] = types else {
                    return Err(invalid("map output type"));
                };
                let callbacks = src.vector(*callbacks)?;
                if matches!(self.traversal, Some(Traversal::WorkgroupFilter(_))) {
                    if let Some(producer) = src.fused_filter_map_source(event.id)? {
                        let mut candidates = members.iter();
                        let filter = loop {
                            let member = candidates.next().ok_or_else(|| invalid("fused filter event"))?;
                            if src.event_number(member.id)? == producer {
                                break member;
                            }
                        };
                        let (("Filter", [predicate]), [source], [mapper]) =
                            (src.app(filter.op)?, src.vector(filter.args)?, callbacks)
                        else {
                            return Err(invalid("fused filter map operands"));
                        };
                        return Ok(Some(self.map(
                            event.id,
                            &[*predicate, *mapper],
                            &[*source],
                            &[],
                            *ty,
                            to,
                            true,
                        )?));
                    }
                }
                Ok(Some(self.map(event.id, callbacks, &[*input], &[], *ty, to, false)?))
            }
            (("CapturedMap", [callback]), [input, captures @ ..]) => {
                let [ty] = types else {
                    return Err(invalid("map result"));
                };
                Ok(Some(self.map(
                    event.id,
                    &[*callback],
                    &[*input],
                    captures,
                    *ty,
                    to,
                    false,
                )?))
            }
            (("Filter", [pred]), [input, captures @ ..]) => {
                if matches!(self.traversal, Some(Traversal::WorkgroupFilter(_)))
                    && src.event_has_plan(event.id, "FusedFilterInput")?
                {
                    return Ok(None);
                }
                let [ty] = types else {
                    return Err(invalid("filter result"));
                };
                Ok(Some(self.map(
                    event.id,
                    &[*pred],
                    &[*input],
                    captures,
                    *ty,
                    to,
                    true,
                )?))
            }
            (("MultiInputMap", [callback, count]), operands) => {
                let [ty] = types else {
                    return Err(invalid("multi-input map result"));
                };
                let Some((inputs, captures)) = operands.split_at_checked(src.usize(*count)?) else {
                    return Err(invalid("multi-input map operands"));
                };
                Ok(Some(self.map(
                    event.id,
                    &[*callback],
                    inputs,
                    captures,
                    *ty,
                    to,
                    false,
                )?))
            }
            ((head @ ("Reduce" | "Scan"), [callback]), [neutral, input, captures @ ..]) => {
                if let ("Reduce", Some(array)) = (head, VirtualArray::lookup(src, &self.results, *input)?) {
                    return Ok(Some(self.fold_stream(event, array.clone(), members, to)?));
                }
                let [ty] = types else {
                    return Err(invalid("collective result type"));
                };
                Ok(Some(self.fold_array(
                    event.id,
                    *callback,
                    *neutral,
                    *input,
                    captures,
                    src.ty(*ty)?,
                    head == "Scan",
                    to,
                )?))
            }
            (("ReduceByIndex", [callback]), [dst, neutral, indices, items, captures @ ..]) => {
                let [ty] = types else {
                    return Err(invalid("indexed reduction result type"));
                };
                if let Some(Traversal::AtomicIndexed(plan)) = self.traversal {
                    return self.atomic_indexed(event.id, *callback, *dst, *items, plan).map(Some);
                }
                Ok(Some(self.reduce_by_index(
                    event.id,
                    *callback,
                    *dst,
                    *neutral,
                    *indices,
                    *items,
                    captures,
                    src.ty(*ty)?,
                    to,
                )?))
            }
            (("BucketScatter", [callback, axes, rank]), [dst, inputs @ ..]) => Ok(Some(
                self.bucket_scatter(event.id, *callback, *dst, inputs, *axes, src.usize(*rank)?, to)?,
            )),
            (("Scatter", [callback, input_count]), [dst, inputs @ ..]) => {
                let [ty] = types else {
                    return Err(invalid("scatter result type"));
                };
                if let Some(Traversal::RangeScatter { capacity, width, .. }) = self.traversal {
                    let [range, _] = inputs else {
                        return Err(invalid("planned scatter inputs"));
                    };
                    let output = self.range_scatter(*dst, *range, capacity, width, src.ty(*ty)?)?;
                    return output.deliver(to, self.builder).map(Some);
                }
                let count = src.usize(*input_count)?;
                let Some((inputs, captures)) = inputs.split_at_checked(count) else {
                    return Err(invalid("scatter operands"));
                };
                Ok(Some(self.scatter(
                    event.id,
                    *callback,
                    *dst,
                    inputs,
                    captures,
                    src.ty(*ty)?,
                    to,
                )?))
            }
            (("Choose", [yes, no]), [cond]) => {
                let cond = self.value(*cond)?;
                if let Some((symbol, on_true)) = src.prefix_choice(event.id)? {
                    let input =
                        *self.params.get(&symbol).ok_or_else(|| invalid("conditional prefix parameter"))?;
                    let ty = self.builder.func().value_ref_type(input);
                    let binding = types::array_view_buffer(&ty)
                        .ok_or_else(|| invalid("conditional prefix binding"))?;
                    let element = ty.elem_type().ok_or_else(|| invalid("conditional prefix element"))?;
                    let length = array_length(self.builder, input)?;
                    let zero = ValueRef::Const(ConstantValue::U32(0));
                    let (no, yes) = if on_true { (zero, length) } else { (length, zero) };
                    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                    let length = self.builder.push_inst(InstKind::select(no, yes, cond), uint)?.into();
                    let result = view(self.builder, binding, element, length)?;
                    return Ok(Some(Output::Value(result).deliver(to, self.builder)?));
                }
                let Some(header) = self.builder.current_block() else {
                    return Err(invalid("conditional header"));
                };
                let a = self.builder.create_block();
                let b = self.builder.create_block();
                let merge = self.builder.create_block();
                let mut shared = None;
                let mut variable_backing = None;
                let mut target = to;
                if let ([ty], Destination::Virtual) = (types, to) {
                    if let Some(plan) = src.conditional_backing(event.id, self.placement)? {
                        let ty = src.ty(*ty)?;
                        let array = types::strip_existentials(&ty);
                        let element =
                            collection_element(array).ok_or_else(|| invalid("conditional element"))?;
                        let length = match plan {
                            SharedBacking::Fixed(size) => ValueRef::Const(ConstantValue::U32(size)),
                            SharedBacking::Selected([yes, no]) => {
                                ValueRef::Const(ConstantValue::U32(yes.max(no)))
                            }
                            SharedBacking::Runtime(sym, minimum) => {
                                let input = *self
                                    .params
                                    .get(&sym)
                                    .ok_or_else(|| invalid("conditional array input"))?;
                                let length = array_length(self.builder, input)?;
                                if minimum == 0 {
                                    length
                                } else {
                                    maximum_length(
                                        self.builder,
                                        length,
                                        ValueRef::Const(ConstantValue::U32(minimum)),
                                    )?
                                }
                            }
                        };
                        let (place, result) =
                            self.collection_destination(event.id, array, &element, length, to)?;
                        match (plan, place) {
                            (SharedBacking::Fixed(_), place) => {
                                target = match place {
                                    ArrayPlace::Value(value) => Destination::Buffer(value),
                                    ArrayPlace::Local(place, _) => Destination::Place(place),
                                };
                                shared = Some(result);
                            }
                            (SharedBacking::Selected([a, b]), ArrayPlace::Value(backing)) => {
                                let yes = ValueRef::Const(ConstantValue::U32(a));
                                let no = ValueRef::Const(ConstantValue::U32(b));
                                let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                                let length =
                                    self.builder.push_inst(InstKind::select(no, yes, cond), uint)?.into();
                                let binding =
                                    types::array_view_buffer(&self.builder.func().value_ref_type(backing))
                                        .ok_or_else(|| invalid("conditional array binding"))?;
                                target = Destination::Buffer(backing);
                                shared =
                                    Some(Output::Value(view(self.builder, binding, &element, length)?));
                            }
                            (SharedBacking::Runtime(..), ArrayPlace::Value(backing)) => {
                                variable_backing = Some((backing, element));
                            }
                            _ => return Err(invalid("conditional array backing")),
                        }
                    }
                }
                let has_result = match types {
                    [] => false,
                    [_] => true,
                    _ => return Err(OptimizeError::Unsupported("multi-result conditional")),
                };
                let virtual_result = has_result && target == Destination::Virtual;
                let mut merge_type = None;
                self.builder.set_control_header(header, ControlHeader::Selection { merge });
                self.builder.terminate(Terminator::CondBranch {
                    cond,
                    then_target: a,
                    then_args: vec![],
                    else_target: b,
                    else_args: vec![],
                })?;
                // Values emitted in one arm do not dominate its sibling or the merge.
                let dominating = std::mem::take(&mut self.values);
                let dominating_reuses = self.reusable.clone();
                for (block, arm, on_true) in [(a, *yes, true), (b, *no, false)] {
                    self.builder.switch_to_block(block)?;
                    let copy_to_buffer = matches!(target, Destination::Buffer(_))
                        && !src.branch_writes_buffer(event.id, on_true)?;
                    let arm_target = if copy_to_buffer { Destination::Virtual } else { target };
                    let actual = std::mem::replace(&mut self.actual, arm_target);
                    let value = self.region(arm, arm_target);
                    self.actual = actual;
                    let value = value?;
                    if value.is_some() != has_result {
                        return Err(invalid("arm result arity"));
                    }
                    let args = if let Some((backing, element)) = &variable_backing {
                        let actual =
                            value.ok_or_else(|| invalid("conditional array arm"))?.value(self.builder)?;
                        let len = array_length(self.builder, actual)?;
                        copy_array(self.builder, actual, *backing, element, len)?;
                        vec![len]
                    } else if copy_to_buffer {
                        value
                            .ok_or_else(|| invalid("conditional array arm"))?
                            .deliver(target, self.builder)?;
                        vec![]
                    } else if virtual_result {
                        let actual =
                            value.ok_or_else(|| invalid("conditional arm value"))?.value(self.builder)?;
                        let ty = self.builder.func().value_ref_type(actual);
                        if let Some(expected) = &merge_type {
                            if !same_local_representation(&ty, expected) {
                                return Err(OptimizeError::Output(format!(
                                    "conditional arms have incompatible storage {expected} and {ty}"
                                )));
                            }
                        } else {
                            merge_type = Some(ty);
                        }
                        vec![actual]
                    } else {
                        vec![]
                    };
                    self.builder.terminate(Terminator::Branch { target: merge, args })?;
                    self.values.clear();
                    self.reusable = dominating_reuses.clone();
                }
                self.values = dominating;
                self.builder.switch_to_block(merge)?;
                let result = if let Some((backing, element)) = variable_backing {
                    let len =
                        self.builder.add_block_param(merge, Type::Constructed(TypeName::UInt(32), vec![]));
                    let binding = types::array_view_buffer(&self.builder.func().value_ref_type(backing))
                        .ok_or_else(|| invalid("conditional array binding"))?;
                    Some(Output::Value(view(self.builder, binding, &element, len.into())?))
                } else if let Some(ty) = merge_type {
                    Some(Output::Value(self.builder.add_block_param(merge, ty).into()))
                } else if has_result {
                    Some(Output::Delivered(target))
                } else {
                    None
                };
                Ok(shared.or(result))
            }
            (("IndexAt", []), [base, index]) => {
                let [element] = types else {
                    return Err(invalid("indexed result type"));
                };
                if src.event_has_plan(event.id, "VirtualRows")? {
                    let ("ArrayLit", [_, rows]) = src.app(*base)? else {
                        return Err(invalid("virtual row alternatives"));
                    };
                    let array = VirtualArray::Rows {
                        rows: *rows,
                        index: self.value(*index)?,
                        row_type: *element,
                    };
                    return Ok(Some(Output::VirtualArray(array).deliver(to, self.builder)?));
                }
                if let Some(array) = VirtualArray::lookup(src, &self.results, *base)?.cloned() {
                    let index = self.value(*index)?;
                    let [ty] = types else {
                        return Err(invalid("virtual array element type"));
                    };
                    let value = array.element_at(src, &self.results, self.builder, index, &src.ty(*ty)?)?;
                    return Ok(Some(Output::Value(value).deliver(to, self.builder)?));
                }
                if let Some(load) = src.storage_index_load(event.id)? {
                    let output = self.storage_index(*base, *index, *element, load, span)?;
                    return Ok(Some(output.deliver(to, self.builder)?));
                }
                if let Some(array) = src.storage_column_array(event.id)? {
                    let output = self.storage_column_index(*base, *index, array, *element, span)?;
                    return Ok(Some(output.deliver(to, self.builder)?));
                }
                let base = self.array_place(*base)?;
                let index = self.value(*index)?;
                if let ArrayPlace::Value(value) = base {
                    if let Some(row) = self.flat_subview(event.id, value, index, None, span)? {
                        return Ok(Some(Output::Value(row).deliver(to, self.builder)?));
                    }
                }
                let source = base.ty(self.builder);
                let element = src.ty(*element)?;
                let element = if element.is_array() {
                    source.elem_type().filter(|ty| ty.is_array()).cloned().unwrap_or(element)
                } else {
                    element
                };
                if !matches!(
                    self.builder.func().value_ref_type(index),
                    Type::Constructed(TypeName::Int(32) | TypeName::UInt(32), _)
                ) || !source.elem_type().is_some_and(|physical| {
                    same_local_representation(physical, &element)
                        || same_local_representation(physical, &storage_value_type(&element))
                }) {
                    return Err(OptimizeError::Unsupported(
                        "non-scalar array index or shaped result",
                    ));
                }
                let base = match base {
                    ArrayPlace::Local(..) => {
                        let place = base.at(self.builder, index, &element)?;
                        let physical = self.builder.place_elem_ty(place).clone();
                        let value =
                            self.builder.push_evaluation(InstKind::Load { place }, physical, span)?;
                        let value = storage_cast(self.builder, value.into(), &element)?;
                        return Ok(Some(Output::Value(value).deliver(to, self.builder)?));
                    }
                    ArrayPlace::Value(value) => value,
                };
                let index = if source.array_variant().is_some_and(types::is_array_variant_virtual) {
                    integer_cast(self.builder, index, &element)?
                } else {
                    index
                };
                let value = if source.array_variant().is_some_and(types::is_array_variant_view) {
                    let place = ArrayPlace::Value(base).at(self.builder, index, &element)?;
                    let physical = self.builder.place_elem_ty(place).clone();
                    let value = self.builder.push_evaluation(InstKind::Load { place }, physical, span)?;
                    return Ok(Some(
                        Output::Value(storage_cast(self.builder, value.into(), &element)?)
                            .deliver(to, self.builder)?,
                    ));
                } else {
                    let tag = if source.is_vec() {
                        OpTag::DynamicExtract
                    } else if source.array_variant().is_some_and(|v| {
                        types::is_array_variant_composite(v)
                            || types::is_array_variant_virtual(v)
                            || types::is_array_variant_bounded(v)
                    }) {
                        OpTag::Index
                    } else {
                        return Err(OptimizeError::Unsupported(
                            "unresolved indexed array representation",
                        ));
                    };
                    self.builder.push_evaluation(
                        InstKind::Op {
                            tag,
                            operands: vec![base, index],
                        },
                        element,
                        span,
                    )?
                };
                Ok(Some(Output::Value(value.into()).deliver(to, self.builder)?))
            }
            (("ForRange", [acc, index, body]), [init, bound]) => {
                let init = self.value(*init)?;
                let bound = match self.arrays.as_ref().and_then(|arrays| arrays.loop_uploads.get(&event.id))
                {
                    Some(&LoopUpload::Count(value)) => value,
                    _ => self.value(*bound)?,
                };
                let test = LoopTest::Range {
                    binder: *index,
                    bound,
                    input: None,
                };
                let output = if let Some(predicate) = src.loop_predicate(event.id) {
                    let condition = self.value(predicate)?;
                    let Some(header) = self.builder.current_block() else {
                        return Err(invalid("guarded loop header"));
                    };
                    let active = self.builder.create_block();
                    let merge = self.builder.create_block();
                    let ty = self.builder.func().value_ref_type(init);
                    let result = self.builder.add_block_param(merge, ty);
                    self.builder.set_control_header(header, ControlHeader::Selection { merge });
                    self.builder.terminate(Terminator::CondBranch {
                        cond: condition,
                        then_target: active,
                        then_args: vec![],
                        else_target: merge,
                        else_args: vec![init],
                    })?;
                    self.builder.switch_to_block(active)?;
                    let dominating_values = self.values.clone();
                    let dominating_reuses = self.reusable.clone();
                    let value = self.accumulate(event.id, *acc, test, *body, init)?.value(self.builder)?;
                    self.builder.terminate(Terminator::Branch {
                        target: merge,
                        args: vec![value],
                    })?;
                    self.values = dominating_values;
                    self.reusable = dominating_reuses;
                    self.builder.switch_to_block(merge)?;
                    Output::Value(result.into())
                } else {
                    self.accumulate(event.id, *acc, test, *body, init)?
                };
                Ok(Some(output.deliver(to, self.builder)?))
            }
            (("ForEach", [acc, element, body]), [init, array]) => {
                let init = self.value(*init)?;
                let array = self.value(*array)?;
                let bound = array_length(self.builder, array)?;
                let output = self.accumulate(
                    event.id,
                    *acc,
                    LoopTest::Range {
                        binder: *element,
                        bound,
                        input: Some(array),
                    },
                    *body,
                    init,
                )?;
                Ok(Some(output.deliver(to, self.builder)?))
            }
            (("WhileLoop", [acc, condition, body]), [init]) => {
                let init = self.value(*init)?;
                let output = self.accumulate(event.id, *acc, LoopTest::While(*condition), *body, init)?;
                Ok(Some(output.deliver(to, self.builder)?))
            }
            (("ApplyBinary", [binary]), [a, b]) => {
                let ("Binary", [name]) = src.app(*binary)? else {
                    return Err(invalid("binary operator"));
                };
                let [ty] = types else {
                    return Err(invalid("binary result type"));
                };
                let op =
                    BinaryOperator::try_from(src.text(*name)?).map_err(|_| invalid("binary operator"))?;
                let operands = vec![self.value(*a)?, self.value(*b)?];
                let value = self.builder.push_evaluation(
                    InstKind::Op {
                        tag: OpTag::BinOp(op),
                        operands,
                    },
                    src.ty(*ty)?,
                    span,
                )?;
                Ok(Some(Output::Value(value.into()).deliver(to, self.builder)?))
            }
            (("Call", [callee]), _) if matches!(src.app(*callee)?, ("Var", _)) => {
                let ("Var", [sym, _]) = src.app(*callee)? else {
                    return Err(invalid("named function"));
                };
                if let Some(callable) = src.callables.get(sym) {
                    if callable.params.len() != args.len() {
                        return Err(invalid("emitted function call arity"));
                    }
                    let mut operands = Vec::with_capacity(args.len());
                    for (&arg, parameter) in args.iter().zip(&callable.params) {
                        let value = self.value(arg)?;
                        let value = if callable.external_abi {
                            storage_cast(self.builder, value, parameter)?
                        } else {
                            value
                        };
                        operands.push(value);
                    }
                    let value = self.builder.push_evaluation(
                        InstKind::Op {
                            tag: OpTag::Call(callable.id),
                            operands,
                        },
                        callable.result.clone(),
                        span,
                    )?;
                    return Ok(Some(Output::Value(value.into()).deliver(to, self.builder)?));
                }
                let Some(&definition) = src.definitions.get(sym) else {
                    return Err(invalid("imported function definition"));
                };
                let (params, body) = src.function_body(definition)?;
                if params.len() != args.len() {
                    return Err(OptimizeError::Unsupported("partial or over-applied helper"));
                }
                if self.calls.contains(sym) {
                    return Err(OptimizeError::Unsupported("recursive shader call"));
                }
                let mut extents = ExtentBindings::default();
                let mut locals = LookupMap::default();
                for ((symbol, ty), &arg) in params.into_iter().zip(args) {
                    let value = self.value(arg)?;
                    if let Some(arrays) = self.arrays.as_ref() {
                        if ty.is_array() || types::as_soa_tuple(&ty).is_some() {
                            for (extent, bindings) in [
                                (src.collection_capacity(arg), &mut extents.capacities),
                                (src.planned_length(arg), &mut extents.lengths),
                            ] {
                                if let Some(extent) = extent {
                                    if let Some(value) =
                                        arrays.extent_in_scope(src, extent, &self.extents)?
                                    {
                                        bindings.insert(symbol, value);
                                    }
                                }
                            }
                        } else if let Some(scalar) =
                            super::compute::scalar::planned_extent_value(src, arrays, &self.extents, arg)?
                        {
                            extents.scalar.insert(symbol, scalar);
                        }
                    }
                    locals.insert(symbol, value);
                }
                self.calls.push(*sym);
                let result = Values {
                    src,
                    builder: self.builder,
                    calls: self.calls,
                    arrays: self.arrays.as_deref_mut(),
                    placement: self.placement,
                    extents,
                    params: locals,
                    values: LookupMap::default(),
                    results: LookupMap::default(),
                    reusable: LookupMap::default(),
                    actual: to,
                    traversal: self.traversal,
                }
                .region(body, to);
                self.calls.pop();
                result
            }
            (("Call", [callee]), _) => {
                let ("Builtin", [_, id, overload]) = src.app(*callee)? else {
                    return Err(OptimizeError::Unsupported("event call target"));
                };
                let Some(def) = catalog().defs().get(src.usize(*id)?) else {
                    return Err(invalid("builtin"));
                };
                let overload_idx = src.usize(*overload)?;
                let Some(overload) = def.overloads().get(overload_idx) else {
                    return Err(invalid("builtin overload"));
                };
                let known = catalog().known();
                if def.id == known.texture_load && src.event_has_plan(event.id, "DiscardTextureRead")? {
                    return Ok(None);
                }
                if def.raw.purity != Purity::Effectful
                    && !matches!(
                        overload.lowering,
                        BuiltinLowering::PrimOp(_)
                            | BuiltinLowering::ExtInstSplat { .. }
                            | BuiltinLowering::LinkedSpirv(_)
                    )
                    && def.id != known.texture_load
                    && def.id != known.texture_sample
                    && def.id != known.array_with
                    && def.id != known.array_with_in_place
                    && def.id != known.length
                    && def.id != known.slice
                    && def.id != known.transpose
                    && def.id != known.flatten
                    && def.id != known.scratch_annotation
                    && def.id != known.scratch_alloc
                {
                    return Err(OptimizeError::Output(format!(
                        "unsupported scheduled intrinsic {}",
                        def.raw.surface_name
                    )));
                }
                if def.id == known.scratch_annotation || def.id == known.scratch_alloc {
                    let ([operand], [array]) = (args, types) else {
                        return Err(invalid("scratch operands"));
                    };
                    let array = src.ty(*array)?;
                    let array = types::strip_existentials(&array);
                    let element = array.elem_type().ok_or_else(|| invalid("scratch element"))?;
                    let length = if def.id == known.scratch_annotation {
                        let extent = src.event_length(event.id).map(|id| src.app(id)).transpose()?;
                        if let Some(("FixedExtent", [size])) = extent {
                            ValueRef::Const(ConstantValue::U32(src.u32(*size)?))
                        } else {
                            let array = self.value(*operand)?;
                            array_length(self.builder, array)?
                        }
                    } else {
                        let value = self.value(*operand)?;
                        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                        integer_cast(self.builder, value, &uint)?
                    };
                    let (place, result) =
                        self.collection_destination(event.id, array, element, length, to)?;
                    return Ok(Some(if matches!(result, Output::Delivered(_)) {
                        result
                    } else {
                        Output::Scratch(place)
                    }));
                }
                let operands: Vec<_> = args.iter().map(|id| self.value(*id)).collect::<Result<_, _>>()?;
                if def.id == known.slice && src.event_has_plan(event.id, "VirtualSlice")? {
                    let ([base, start, end], [array_type]) = (operands.as_slice(), types) else {
                        return Err(invalid("local slice operands"));
                    };
                    let slice = VirtualArray::slice(self.builder, *base, *start, *end, *array_type)?;
                    return Ok(Some(Output::VirtualArray(slice).deliver(to, self.builder)?));
                }
                if def.id == known.transpose || def.id == known.flatten {
                    let [array] = operands.as_slice() else {
                        return Err(invalid("array layout operand"));
                    };
                    let transpose = def.id == known.transpose;
                    if transpose && !src.event_has_plan(event.id, "TerminalLayout")? {
                        return Err(OptimizeError::Unsupported("nonterminal transpose consumers"));
                    }
                    return Ok(Some(
                        self.transform_layout(event.id, args[0], *array, transpose, to)?,
                    ));
                }
                if def.id == known.length {
                    let [value] = operands.as_slice() else {
                        return Err(invalid("length operand"));
                    };
                    let length = self.emit_length(*value, &types::i32())?;
                    return Ok(Some(Output::Value(length).deliver(to, self.builder)?));
                }
                if def.id == known.array_with || def.id == known.array_with_in_place {
                    let [array, index, value] = operands.as_slice() else {
                        return Err(invalid("array update operands"));
                    };
                    let ty = self.builder.func().value_ref_type(*array);
                    if ty.array_variant().is_some_and(types::is_array_variant_view) {
                        let element = ty.elem_type().ok_or_else(|| invalid("array update element"))?;
                        let (target, result) = if def.id == known.array_with_in_place {
                            (ArrayPlace::Value(*array), Output::Value(*array))
                        } else {
                            let length = array_length(self.builder, *array)?;
                            let (target, result) =
                                self.collection_destination(event.id, &ty, element, length, to)?;
                            serial_range(self.builder, length, |builder, i| {
                                let value = ArrayPlace::Value(*array).read(builder, i, element)?;
                                let place = target.at(builder, i, element)?;
                                store(builder, place, value)
                            })?;
                            (target, result)
                        };
                        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                        let index = integer_cast(self.builder, *index, &uint)?;
                        let place = target.at(self.builder, index, element)?;
                        store(self.builder, place, *value)?;
                        return Ok(Some(result.deliver(to, self.builder)?));
                    }
                    let inst = InstKind::Op {
                        tag: OpTag::Intrinsic {
                            id: def.id,
                            overload_idx,
                        },
                        operands,
                    };
                    let value = if src.event_has_plan(event.id, "DeferredArrayUpdate")? {
                        let Some(block) = self.builder.current_block() else {
                            return Err(invalid("array update block"));
                        };
                        self.builder.func_mut().append_floating_inst(block, inst, ty)
                    } else {
                        self.builder.push_evaluation(inst, ty, span)?
                    };
                    let value = value.into();
                    return Ok(Some(Output::Value(value).deliver(to, self.builder)?));
                }
                if def.id == known.slice {
                    if let ([array, start, end], [result_ty]) = (operands.as_slice(), types) {
                        if let Some(slice) =
                            self.flat_subview(event.id, *array, *start, Some(*end), span)?
                        {
                            return Ok(Some(Output::Value(slice).deliver(to, self.builder)?));
                        }
                        if src.event_has_plan(event.id, "MaterializedSlice")? {
                            let ty = if let Some(ty) = src.slice_output_type(event.id)? {
                                ty
                            } else {
                                src.ty(*result_ty)?
                            };
                            let ty = types::strip_existentials(&ty);
                            let element = collection_element(ty).ok_or_else(|| invalid("slice element"))?;
                            let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                            let start = integer_cast(self.builder, *start, &uint)?;
                            let end = integer_cast(self.builder, *end, &uint)?;
                            let len =
                                scan_binary(self.builder, BinaryOperator::Subtract, end, start, &uint)?;
                            let (target, result) =
                                self.collection_destination(event.id, ty, &element, len, to)?;
                            let source = ArrayPlace::Value(*array);
                            serial_range(self.builder, len, |builder, index| {
                                let offset =
                                    scan_binary(builder, BinaryOperator::Add, start, index, &uint)?;
                                let item = source.read(builder, offset, &element)?;
                                let place = target.at(builder, index, &element)?;
                                store(builder, place, item)
                            })?;
                            return Ok(Some(result.deliver(to, self.builder)?));
                        }
                        let ty = self.builder.func().value_ref_type(*array);
                        if ty.array_variant().is_some_and(types::is_array_variant_view) {
                            let binding =
                                types::array_view_buffer(&ty).ok_or_else(|| invalid("slice buffer"))?;
                            let element = ty.elem_type().ok_or_else(|| invalid("slice element"))?;
                            let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                            let start = integer_cast(self.builder, *start, &uint)?;
                            let end = integer_cast(self.builder, *end, &uint)?;
                            let count = self.builder.push_inst(
                                InstKind::Op {
                                    tag: OpTag::BinOp(BinaryOperator::Subtract),
                                    operands: vec![end, start],
                                },
                                uint,
                            )?;
                            let result = self.builder.push_evaluation(
                                InstKind::Op {
                                    tag: OpTag::StorageView(PureViewSource::Inherited),
                                    operands: vec![start, count.into(), *array],
                                },
                                types::view_array_with_size(
                                    element,
                                    Type::Constructed(TypeName::SizePlaceholder, vec![]),
                                    types::buffer_tag(binding),
                                ),
                                span,
                            )?;
                            return Ok(Some(Output::Value(result.into()).deliver(to, self.builder)?));
                        }
                        let result = self.builder.push_evaluation(
                            InstKind::Op {
                                tag: OpTag::Intrinsic {
                                    id: def.id,
                                    overload_idx,
                                },
                                operands,
                            },
                            src.ty(*result_ty)?,
                            span,
                        )?;
                        return Ok(Some(Output::Value(result.into()).deliver(to, self.builder)?));
                    }
                }
                let inst = InstKind::Op {
                    tag: OpTag::Intrinsic {
                        id: def.id,
                        overload_idx,
                    },
                    operands,
                };
                match types {
                    [] => {
                        self.builder.push_void_inst(inst)?;
                        Ok(None)
                    }
                    [ty] => {
                        let value = self.builder.push_evaluation(inst, src.ty(*ty)?, span)?.into();
                        Ok(Some(Output::Value(value).deliver(to, self.builder)?))
                    }
                    _ => Err(OptimizeError::Unsupported("multi-result intrinsic")),
                }
            }
            (("PendingOp", [name, _]), _) => Err(OptimizeError::Output(format!(
                "unsupported imported {}",
                src.text(*name)?
            ))),
            ((head, _), _) => Err(OptimizeError::Output(format!("unsupported SSA event {head}"))),
        }
    }

    fn accumulate(
        &mut self,
        event: TermId,
        binder: TermId,
        test: LoopTest,
        body: TermId,
        init: ValueRef,
    ) -> Result<Output, OptimizeError> {
        let (acc_sym, declared) = self.src.binder(binder)?;
        let physical = self.builder.func().value_ref_type(init);
        let storage = self.src.loop_storage(event, self.placement)?;
        let keeps_view = matches!(storage, CarryStorage::View);
        let by_view = matches!(storage, CarryStorage::View | CarryStorage::Owned);
        let array = if by_view {
            let arrays = self.arrays.as_deref_mut().ok_or_else(|| invalid("loop carry allocator"))?;
            let elem = collection_element(&physical).ok_or_else(|| invalid("loop carry array layout"))?;
            let len = array_length(self.builder, init)?;
            let extent =
                self.src.initial_capacity(event, -1).ok_or_else(|| invalid("loop carry capacity plan"))?;
            let capacity = arrays
                .extent_in_scope(self.src, extent, &self.extents)?
                .ok_or_else(|| invalid("loop carry capacity"))?;
            let owned = arrays.scratch_view(self.builder, &elem, len, capacity.clone())?;
            self.extents.capacities.insert(acc_sym, capacity);
            if !keeps_view {
                if let Some(extent) = self.src.initial_length(event, -1) {
                    if let Some(length) = arrays.extent_in_scope(self.src, extent, &self.extents)? {
                        self.extents.lengths.insert(acc_sym, length);
                    }
                }
            }
            copy_array(self.builder, init, owned, &elem, len)?;
            Some((owned, elem, len))
        } else {
            None
        };
        let mut array_field = None;
        let init = if let Some((owned, ..)) = &array {
            *owned
        } else if let CarryStorage::Field(index) = storage {
            let arrays = self.arrays.as_deref_mut().ok_or_else(|| invalid("loop field allocator"))?;
            let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) = &physical else {
                return Err(invalid("loop carry product layout"));
            };
            let ty = fields.get(index as usize).ok_or_else(|| invalid("loop carry field index"))?;
            let source = project_field(self.builder, init, index, ty)?;
            let element = collection_element(ty)
                .filter(|_| ty.is_array())
                .ok_or_else(|| invalid("loop carry field element"))?;
            let len = array_length(self.builder, source)?;
            let extent = self
                .src
                .initial_capacity(event, i64::from(index))
                .ok_or_else(|| invalid("loop field capacity plan"))?;
            let capacity = arrays
                .extent_in_scope(self.src, extent, &self.extents)?
                .ok_or_else(|| invalid("loop field capacity"))?;
            let owned = arrays.scratch_view(self.builder, &element, len, capacity.clone())?;
            self.extents.field_capacities.insert((acc_sym, index), capacity);
            if let Some(extent) = self.src.initial_length(event, i64::from(index)) {
                if let Some(length) = arrays.extent_in_scope(self.src, extent, &self.extents)? {
                    self.extents.field_lengths.insert((acc_sym, index), length);
                }
            }
            copy_array(self.builder, source, owned, &element, len)?;
            array_field = Some((index, owned, element, len));
            with_product_field(self.builder, init, index, owned)?
        } else {
            let planned_type = self.src.carry_type(event, declared)?;
            storage_cast(self.builder, init, &planned_type)?
        };
        let acc_ty = self.builder.func().value_ref_type(init);
        let header = self.builder.create_block();
        let condition = self.builder.create_block();
        let active = self.builder.create_block();
        let continuing = self.builder.create_block();
        let end = self.builder.create_block();
        let acc = self.builder.add_block_param(header, acc_ty.clone()).into();
        let output = self.builder.add_block_param(end, acc_ty.clone()).into();
        let mut initial = vec![init];
        let index = if let LoopTest::Range { binder, bound, input } = test {
            let (sym, binder_type) = self.src.binder(binder)?;
            let ty = if input.is_some() {
                Type::Constructed(TypeName::UInt(32), vec![])
            } else {
                binder_type.clone()
            };
            if self.builder.func().value_ref_type(bound) != ty {
                return Err(invalid("loop bound type"));
            }
            let (zero, one) = match ty {
                Type::Constructed(TypeName::Int(32), _) => (ConstantValue::I32(0), ConstantValue::I32(1)),
                Type::Constructed(TypeName::UInt(32), _) => (ConstantValue::U32(0), ConstantValue::U32(1)),
                _ => return Err(OptimizeError::Unsupported("loop index type")),
            };
            initial.push(ValueRef::Const(zero));
            let i = self.builder.add_block_param(header, ty.clone()).into();
            if input.is_none() {
                self.params.insert(sym, i);
            }
            Some((i, sym, ty, one, bound, input, binder_type))
        } else {
            None
        };
        self.builder.terminate(Terminator::Branch {
            target: header,
            args: initial,
        })?;
        self.builder.switch_to_block(header)?;
        self.builder.set_control_header(
            header,
            ControlHeader::Loop {
                merge: end,
                continue_block: continuing,
            },
        );
        self.builder.terminate(Terminator::Branch {
            target: condition,
            args: vec![],
        })?;
        self.builder.switch_to_block(condition)?;
        self.params.insert(acc_sym, acc);
        let dominating = std::mem::take(&mut self.values);
        let cond = match (&test, &index) {
            (LoopTest::Range { .. }, Some((i, _, _, _, bound, _, _))) => self
                .builder
                .push_inst(
                    InstKind::Op {
                        tag: OpTag::BinOp(BinaryOperator::Less),
                        operands: vec![*i, *bound],
                    },
                    types::bool_type(),
                )?
                .into(),
            (LoopTest::While(region), None) => {
                let Some(value) = self.region(*region, Destination::Virtual)? else {
                    return Err(invalid("while condition"));
                };
                value.value(self.builder)?
            }
            _ => return Err(invalid("loop induction variable")),
        };
        self.builder.terminate(Terminator::CondBranch {
            cond,
            then_target: active,
            then_args: vec![],
            else_target: end,
            else_args: vec![acc],
        })?;
        let dominating_reuses = self.reusable.clone();
        self.builder.switch_to_block(active)?;
        if let Some((i, sym, _, _, _, Some(input), element)) = &index {
            let value = ArrayPlace::Value(*input).read(self.builder, *i, element)?;
            self.params.insert(*sym, value);
        }
        let Some(next) = self.region(body, Destination::Virtual)? else {
            return Err(invalid("loop body value"));
        };
        let next_acc = next.value(self.builder)?;
        let next_acc = if let Some((owned, elem, len)) = &array {
            if keeps_view {
                let next_ty = self.builder.func().value_ref_type(next_acc);
                if types::array_view_buffer(&next_ty) != types::array_view_buffer(&acc_ty) {
                    return Err(invalid("shared loop view backing"));
                }
                next_acc
            } else {
                copy_array(self.builder, next_acc, *owned, elem, *len)?;
                *owned
            }
        } else if let Some((index, owned, element, len)) = &array_field {
            let Type::Constructed(_, fields) = self.builder.func().value_ref_type(next_acc) else {
                return Err(invalid("loop carry product"));
            };
            let ty = fields.get(*index as usize).ok_or_else(|| invalid("loop carry field index"))?;
            let source = project_field(self.builder, next_acc, *index, ty)?;
            copy_array(self.builder, source, *owned, element, *len)?;
            with_product_field(self.builder, next_acc, *index, *owned)?
        } else {
            next_acc
        };
        let next_acc = storage_cast(self.builder, next_acc, &acc_ty)?;
        self.reusable = dominating_reuses;
        self.params.remove(&acc_sym);
        self.extents.capacities.remove(&acc_sym);
        self.extents.lengths.remove(&acc_sym);
        if let CarryStorage::Field(index) = storage {
            self.extents.field_capacities.remove(&(acc_sym, index));
            self.extents.field_lengths.remove(&(acc_sym, index));
        }
        self.values = dominating;
        self.builder.terminate(Terminator::Branch {
            target: continuing,
            args: vec![],
        })?;
        self.builder.switch_to_block(continuing)?;
        let mut args = vec![next_acc];
        if let Some((i, sym, ty, one, ..)) = index {
            self.params.remove(&sym);
            args.push(
                self.builder
                    .push_inst(
                        InstKind::Op {
                            tag: OpTag::BinOp(BinaryOperator::Add),
                            operands: vec![i, ValueRef::Const(one)],
                        },
                        ty,
                    )?
                    .into(),
            );
        }
        self.builder.terminate(Terminator::Branch { target: header, args })?;
        self.builder.switch_to_block(end)?;
        let result = match array {
            Some((owned, ..)) if !keeps_view => owned,
            _ => output,
        };
        Ok(Output::Value(result))
    }

    fn scatter(
        &mut self,
        event: TermId,
        callback: TermId,
        destination: TermId,
        inputs: &[TermId],
        captures: &[TermId],
        array: Type,
        to: Destination,
    ) -> Result<Output, OptimizeError> {
        let src = self.src;
        let (params, body) = callback_body(src, callback)?;
        if params.len() != inputs.len() + captures.len() {
            return Err(invalid("scatter callback arity"));
        }
        let arrays = inputs.iter().map(|term| self.value(*term)).collect::<Result<Vec<_>, _>>()?;
        let captured = captures.iter().map(|term| self.value(*term)).collect::<Result<Vec<_>, _>>()?;
        let Some(&first) = arrays.first() else {
            return Err(invalid("scatter input"));
        };
        let length = array_length(self.builder, first)?;
        let scratch = match src.app(destination)? {
            ("Result", [event, slot]) => matches!(
                self.results.get(&(*event, src.usize(*slot)?)),
                Some(Output::Scratch(_))
            ),
            _ => false,
        };
        let original = self.value(destination)?;
        let capacity = array_length(self.builder, original)?;
        let array = types::strip_existentials(&array);
        let element = array.elem_type().ok_or_else(|| invalid("scatter element"))?;
        let writes_view = src.event_has_plan(event, "ScatterWritesView")?;
        let (target, result) = if writes_view {
            (ArrayPlace::Value(original), Output::Value(original))
        } else {
            self.collection_destination(event, array, element, capacity, to)?
        };
        if !writes_view && !scratch {
            serial_range(self.builder, capacity, |builder, i| {
                let value = ArrayPlace::Value(original).read(builder, i, element)?;
                let place = target.at(builder, i, element)?;
                store(builder, place, value)
            })?;
        }
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        serial_range(self.builder, length, |builder, lane| {
            let elements = arrays
                .iter()
                .zip(&params)
                .map(|(&arr, (_, ty))| ArrayPlace::Value(arr).read(builder, lane, ty))
                .collect::<Result<Vec<_>, _>>()?;
            let locals = params
                .iter()
                .map(|(sym, _)| *sym)
                .zip(elements.into_iter().chain(captured.iter().copied()))
                .collect();
            let pair = emit_region(
                src,
                body,
                builder,
                locals,
                Destination::Virtual,
                None,
                self.arrays.as_deref_mut(),
                src.callback_storage(self.placement)?,
                LookupMap::default(),
                ExtentBindings::default(),
            )?
            .ok_or_else(|| invalid("scatter index and value"))?;
            let Type::Constructed(TypeName::Tuple(2), fields) = builder.func().value_ref_type(pair) else {
                return Err(invalid("scatter index and value"));
            };
            let index = builder.push_inst(
                InstKind::Op {
                    tag: OpTag::Project { index: 0 },
                    operands: vec![pair],
                },
                fields[0].clone(),
            )?;
            let index = integer_cast(builder, index.into(), &uint)?;
            in_bounds(builder, index, capacity, |builder| {
                let item = project_field(builder, pair, 1, &fields[1])?;
                let place = target.at(builder, index, element)?;
                store(builder, place, item)
            })
        })?;
        result.deliver(to, self.builder)
    }

    fn reduce_by_index(
        &mut self,
        event: TermId,
        callback: TermId,
        dest: TermId,
        neutral: TermId,
        indices: TermId,
        items: TermId,
        captures: &[TermId],
        array: Type,
        to: Destination,
    ) -> Result<Output, OptimizeError> {
        let src = self.src;
        let (params, body) = callback_body(src, callback)?;
        if params.len() != 2 + captures.len() {
            return Err(invalid("indexed reduction callback arity"));
        }
        let dest = self.value(dest)?;
        // Evaluate the supplied identity. The initialized destination already
        // accounts for the identity at buckets with no incoming values.
        self.value(neutral)?;
        let indices = self.value(indices)?;
        let items = self.value(items)?;
        let captured = captures.iter().map(|term| self.value(*term)).collect::<Result<Vec<_>, _>>()?;
        let capacity = array_length(self.builder, dest)?;
        let len = array_length(self.builder, indices)?;
        let index_ty = collection_element(&self.builder.func().value_ref_type(indices))
            .ok_or_else(|| invalid("indexed reduction indices"))?;
        let array = types::strip_existentials(&array);
        let element = array.elem_type().ok_or_else(|| invalid("indexed reduction element"))?;
        if array.array_rank() != Some(1) {
            return Err(OptimizeError::Unsupported("ranked indexed reduction destination"));
        }
        let (target, result) = self.collection_destination(event, array, element, capacity, to)?;
        serial_range(self.builder, capacity, |builder, i| {
            let value = ArrayPlace::Value(dest).read(builder, i, element)?;
            let place = target.at(builder, i, element)?;
            store(builder, place, value)
        })?;
        // Serial fallback until egglog can select an indexed reduction plan.
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        serial_range(self.builder, len, |builder, i| {
            let index = ArrayPlace::Value(indices).read(builder, i, &index_ty)?;
            let index = integer_cast(builder, index, &uint)?;
            in_bounds(builder, index, capacity, |builder| {
                let current = target.read(builder, index, &params[0].1)?;
                let item = ArrayPlace::Value(items).read(builder, i, &params[1].1)?;
                let params = params
                    .iter()
                    .map(|(symbol, _)| *symbol)
                    .zip([current, item].into_iter().chain(captured.iter().copied()))
                    .collect();
                let next = emit_region(
                    src,
                    body,
                    builder,
                    params,
                    Destination::Virtual,
                    None,
                    self.arrays.as_deref_mut(),
                    src.callback_storage(self.placement)?,
                    LookupMap::default(),
                    ExtentBindings::default(),
                )?
                .ok_or_else(|| invalid("indexed reduction result"))?;
                let place = target.at(builder, index, element)?;
                store(builder, place, next)
            })
        })?;
        result.deliver(to, self.builder)
    }

    fn collection_destination(
        &mut self,
        event: TermId,
        array: &Type,
        element: &Type,
        length: ValueRef,
        to: Destination,
    ) -> Result<(ArrayPlace, Output), OptimizeError> {
        match self.collective_target(event, array, element, length, to)? {
            CollectiveTarget::Array(place, output) => Ok((place, output)),
            CollectiveTarget::Product(..) => Err(invalid("single collection destination")),
        }
    }

    fn collective_target(
        &mut self,
        event: TermId,
        array: &Type,
        element: &Type,
        length: ValueRef,
        to: Destination,
    ) -> Result<CollectiveTarget, OptimizeError> {
        use CollectiveTarget::Array;
        match to {
            Destination::Buffer(view) => return Ok(Array(ArrayPlace::Value(view), Output::Delivered(to))),
            Destination::Place(place) => return CollectiveTarget::into_place(self.builder, place, length),
            Destination::Virtual | Destination::Discard => {}
        }
        match self.src.collection_storage(event, self.placement)? {
            CollectionStorage::Components(size) => {
                CollectiveTarget::fixed(self.builder, array, size as usize)
            }
            CollectionStorage::Array(size) => CollectiveTarget::local(self.builder, size as usize, element),
            CollectionStorage::Buffer => {
                let arrays =
                    self.arrays.as_deref_mut().ok_or_else(|| invalid("planned collection buffer"))?;
                let capacity =
                    self.src.allocation_extent(event).ok_or_else(|| invalid("collection capacity plan"))?;
                let Some(capacity) = arrays.extent_in_scope(self.src, capacity, &self.extents)? else {
                    return Err(OptimizeError::Output(format!(
                        "unbound collection capacity for {}: {}",
                        self.src.dag.to_string(event),
                        self.src.dag.to_string(capacity)
                    )));
                };
                let view = arrays.producer_view(self.builder, event, element, length, capacity)?;
                Ok(Array(ArrayPlace::Value(view), Output::Value(view)))
            }
        }
    }

    fn fold_array(
        &mut self,
        event: TermId,
        callback: TermId,
        neutral: TermId,
        input: TermId,
        captures: &[TermId],
        result_ty: Type,
        scan: bool,
        to: Destination,
    ) -> Result<Output, OptimizeError> {
        let src = self.src;
        let (params, callback) = callback_body(src, callback)?;
        if params.len() != 2 + captures.len() {
            return Err(invalid("combiner capture arity"));
        }
        let captures = captures.iter().map(|term| self.value(*term)).collect::<Result<Vec<_>, _>>()?;
        let input =
            match self.arrays.as_ref().and_then(|arrays| {
                arrays.partial_reduction_inputs.get(&event).copied().or(arrays.fold_input)
            }) {
                Some(input) => ArrayPlace::Value(input),
                None => self.array_place(input)?,
            };
        let length = input.length(self.builder)?;
        let neutral = self.value(neutral)?;
        if let Some(phase) = self.arrays.as_ref().and_then(|arrays| arrays.scan_phase) {
            let combine = |builder: &mut FuncBuilder, left, right| {
                let locals = params
                    .iter()
                    .map(|(sym, _)| *sym)
                    .zip([left, right].into_iter().chain(captures.iter().copied()))
                    .collect();
                lower_region(src, callback, builder, locals, Destination::Virtual, None)?
                    .ok_or_else(|| invalid("workgroup scan combiner result"))
            };
            let map = if let Some(plan) = self.arrays.as_ref().and_then(|arrays| arrays.scan_map.as_ref()) {
                if let Some(output) = plan.output {
                    let (params, callback) = callback_body(src, plan.callback)?;
                    let terms = plan.captures.clone();
                    let element = plan.element.clone();
                    let captures =
                        terms.into_iter().map(|arg| self.value(arg)).collect::<Result<Vec<_>, _>>()?;
                    if params.len() != 1 + captures.len() {
                        return Err(invalid("scan map capture arity"));
                    }
                    Some((output, params, callback, captures, element))
                } else {
                    None
                }
            } else {
                None
            };
            let grid = self.arrays.as_ref().and_then(|arrays| arrays.grid);
            let result = scan_phase(
                self.builder,
                phase,
                grid,
                input,
                neutral,
                length,
                &params[0].1,
                combine,
                |builder, index| {
                    read_reduction_element(
                        src,
                        builder,
                        input,
                        index,
                        &params[0].1,
                        self.arrays.as_ref().and_then(|arrays| arrays.reduction_map.as_ref()),
                    )
                },
                map.as_ref().map(|(output, params, callback, captures, element)| {
                    move |builder: &mut FuncBuilder, index, value| {
                        let locals = params
                            .iter()
                            .map(|(sym, _)| *sym)
                            .zip(std::iter::once(value).chain(captures.iter().copied()))
                            .collect();
                        let value =
                            lower_region(src, *callback, builder, locals, Destination::Virtual, None)?
                                .ok_or_else(|| invalid("scan map result"))?;
                        let place = ArrayPlace::Value(*output).at(builder, index, element)?;
                        store(builder, place, value)
                    }
                }),
            )?;
            return Output::Value(result).deliver(to, self.builder);
        }
        if let Some(Traversal::WorkgroupFold(width) | Traversal::FoldChunk(width)) = self.traversal {
            if scan {
                return Err(invalid("workgroup fold selected for scan"));
            }
            let mut first = ValueRef::Const(ConstantValue::U32(0));
            let mut count = length;
            if matches!(self.traversal, Some(Traversal::FoldChunk(_))) {
                let grid = self.arrays.as_ref().and_then(|arrays| arrays.grid);
                let (group, groups) = workgroup_geometry(self.builder, grid)?;
                (first, count) = chunk_bounds(self.builder, length, group, groups)?;
            }
            let result = cooperative_reduce(
                src,
                self.builder,
                width,
                input,
                neutral,
                first,
                count,
                &params,
                callback,
                &captures,
                self.arrays.as_ref().and_then(|arrays| arrays.reduction_map.as_ref()),
            )?;
            if self.arrays.as_ref().is_some_and(|arrays| arrays.partial_reduction_inputs.len() > 1) {
                // Every lane must finish reading this reduction's result before
                // the next reduction reuses its workgroup bank.
                self.builder.push_void_inst(InstKind::ControlBarrier)?;
            }
            return Output::Value(result).deliver(to, self.builder);
        }
        if let Some(Traversal::WorkgroupScan(width)) = self.traversal {
            if !scan {
                return Err(invalid("workgroup scan selected for reduction"));
            }
            let array = types::strip_existentials(&result_ty);
            let element = collection_element(array).ok_or_else(|| invalid("scan element"))?;
            let (output, result) = self.collection_destination(event, array, &element, length, to)?;
            cooperative_scan(
                self.builder,
                width,
                input,
                output,
                neutral,
                length,
                &element,
                |builder, left, right| {
                    let locals = params
                        .iter()
                        .map(|(sym, _)| *sym)
                        .zip([left, right].into_iter().chain(captures.iter().copied()))
                        .collect();
                    lower_region(src, callback, builder, locals, Destination::Virtual, None)?
                        .ok_or_else(|| invalid("workgroup scan combiner result"))
                },
            )?;
            return result.deliver(to, self.builder);
        }
        let accumulator_type = src.carry_type(event, params[0].1.clone())?;
        let item_type = src.carry_type(event, params[1].1.clone())?;
        let mut extents = ExtentBindings::default();
        if let Some(length) = src.fixed_carry_length(event)? {
            for (symbol, _) in &params[..2] {
                extents.bind_fixed_collection(*symbol, length);
            }
        }
        let accumulator = self.builder.new_place(accumulator_type.clone());
        self.builder.push_void_inst(InstKind::Alloca { result: accumulator })?;
        store(self.builder, accumulator, neutral)?;

        // The serial traversal is a legal execution for this ordered combine.
        // The dispatch planner must opt into a parallel algorithm explicitly.
        let destination = if scan {
            Some(self.collective_target(
                event,
                types::strip_existentials(&result_ty),
                &accumulator_type,
                length,
                to,
            )?)
        } else {
            None
        };
        serial_range(self.builder, length, |builder, index| {
            let acc = builder.push_inst(InstKind::Load { place: accumulator }, accumulator_type.clone())?.into();
            let item = input.read(builder, index, &item_type)?;
            let values = params
                .iter()
                .map(|(symbol, _)| *symbol)
                .zip([acc, item].into_iter().chain(captures.iter().copied()))
                .collect();
            let next = emit_region(
                src,
                callback,
                builder,
                values,
                Destination::Virtual,
                None,
                self.arrays.as_deref_mut(),
                src.callback_storage(self.placement)?,
                LookupMap::default(),
                extents,
            )?
            .ok_or_else(|| invalid("combiner result"))?;
            store(builder, accumulator, next)?;
            if let Some(output) = &destination {
                output.store(builder, index, &accumulator_type, next)?;
            }
            Ok(())
        })?;
        if let Some(result) = destination {
            return result.finish(self.builder)?.deliver(to, self.builder);
        }
        let result =
            self.builder.push_inst(InstKind::Load { place: accumulator }, accumulator_type)?.into();
        Output::Value(result).deliver(to, self.builder)
    }

    fn map(
        &mut self,
        event: TermId,
        callbacks: &[TermId],
        inputs: &[TermId],
        captures: &[TermId],
        array_type: TermId,
        to: Destination,
        filter: bool,
    ) -> Result<Output, OptimizeError> {
        if let Some(Traversal::SubgroupRows(plan)) = self.traversal {
            let [input] = inputs else {
                return Err(invalid("subgroup row input"));
            };
            return self.subgroup_rows(event, *input, array_type, to, plan);
        }
        if let Some(Traversal::RowCollectives(plan)) = self.traversal {
            let ([callback], [input]) = (callbacks, inputs) else {
                return Err(invalid("workgroup row operands"));
            };
            return self.row_collective(event, *callback, *input, captures, to, plan);
        }
        if let Some(Traversal::RectangularMap(width)) = self.traversal {
            return self.rectangular_map(event, callbacks, inputs, captures, array_type, to, Some(width));
        }
        if self.arrays.is_some() && self.src.event_has_plan(event, "FlattenStorageForLayout")? {
            return self.rectangular_map(event, callbacks, inputs, captures, array_type, to, None);
        }
        let src = self.src;
        let captured = captures.iter().map(|c| self.value(*c)).collect::<Result<Vec<_>, _>>()?;
        let mut steps = Vec::with_capacity(callbacks.len());
        let mut callback_extents = ExtentBindings::default();
        for (index, &callback) in callbacks.iter().enumerate() {
            let (mut params, body) = callback_body(src, callback)?;
            let operands = if index == 0 { inputs.len() } else { 1 };
            if params.len() != operands + captured.len() {
                return Err(invalid("callback capture arity"));
            }
            if index == 0 {
                for ((symbol, ty), &input) in params.iter_mut().zip(inputs) {
                    let rank = nested_array_rank(ty);
                    if rank > 0 {
                        if let ("Result", [producer, slot]) = src.app(input)? {
                            if src.usize(*slot)? == 0 {
                                let extents = src.static_extents(*producer, rank + 1)?;
                                *ty = resolve_static_extents(ty, &extents[1..]);
                                if let (1, Some(length)) = (callbacks.len(), extents[1]) {
                                    let length = u32::try_from(length)
                                        .map_err(|_| invalid("map input row extent"))?;
                                    callback_extents.bind_fixed_collection(*symbol, length);
                                }
                            }
                        }
                    }
                }
            }
            steps.push((params, body));
        }
        let (last, prefix) = steps.split_last().ok_or_else(|| invalid("map callback"))?;
        let array = src.ty(array_type)?;
        let array = types::strip_existentials(&array);
        let rank = nested_array_rank(array);
        let resolved;
        let array = if !filter && rank > 1 {
            let extents = src.static_extents(event, rank)?;
            resolved = resolve_static_extents(array, &extents);
            &resolved
        } else {
            array
        };
        let output_element_ty = collection_element(array).ok_or_else(|| invalid("map element type"))?;
        let output_element = &output_element_ty;
        let inputs = inputs.iter().map(|input| self.array_place(*input)).collect::<Result<Vec<_>, _>>()?;
        let Some(&first) = inputs.first() else {
            return Err(invalid("map input"));
        };
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let length = first.length(self.builder)?;
        if let Some(Traversal::WorkgroupFilter(width)) = self.traversal {
            if !filter {
                return Err(invalid("workgroup filter selected for map"));
            }
            let (output, result) = self.collection_destination(event, array, output_element, length, to)?;
            let Output::Value(backing) = result else {
                return Err(invalid("workgroup filter output backing"));
            };
            let ((predicate_params, predicate), postmaps) =
                steps.split_first().ok_or_else(|| invalid("workgroup filter predicate"))?;
            let len = cooperative_filter(
                self.builder,
                width,
                first,
                output,
                length,
                output_element,
                |builder, value| {
                    let locals = predicate_params
                        .iter()
                        .map(|(sym, _)| *sym)
                        .zip(std::iter::once(value).chain(captured.iter().copied()))
                        .collect();
                    lower_region(src, *predicate, builder, locals, Destination::Virtual, None)?
                        .ok_or_else(|| invalid("workgroup filter predicate"))
                },
                |builder, mut value| {
                    for (params, body) in postmaps {
                        let locals = params
                            .iter()
                            .map(|(sym, _)| *sym)
                            .zip(std::iter::once(value).chain(captured.iter().copied()))
                            .collect();
                        value = lower_region(src, *body, builder, locals, Destination::Virtual, None)?
                            .ok_or_else(|| invalid("workgroup filter mapper"))?;
                    }
                    Ok(value)
                },
            )?;
            let binding = types::array_view_buffer(&self.builder.func().value_ref_type(backing))
                .ok_or_else(|| invalid("workgroup filter descriptor"))?;
            return Output::Value(view(self.builder, binding, output_element, len)?)
                .deliver(to, self.builder);
        }
        let output = if src.event_has_plan(event, "MapWritesView")? {
            let ArrayPlace::Value(view) = first else {
                return Err(invalid("in-place map view"));
            };
            CollectiveTarget::Array(first, Output::Value(view))
        } else if let Some(Traversal::WorkgroupFold(_)) = self.traversal {
            let size = src.workgroup_map_size(event)?;
            let place = workgroup_bank(self.builder, output_element, size, 1)?;
            let ArrayPlace::Value(value) = place else {
                return Err(invalid("workgroup map buffer"));
            };
            CollectiveTarget::Array(place, Output::Value(value))
        } else {
            self.collective_target(event, array, output_element, length, to)?
        };
        let compact = if filter {
            let p = self.builder.new_place(uint.clone());
            self.builder.push_void_inst(InstKind::Alloca { result: p })?;
            self.builder.push_void_inst(InstKind::Store {
                place: p,
                value: ValueRef::Const(ConstantValue::U32(0)),
            })?;
            Some(p)
        } else {
            None
        };
        let traversal = if matches!(self.traversal, Some(Traversal::StagedScan(_)))
            && src.event_has_plan(event, "StagedScanPrivateSeed")?
        {
            None
        } else {
            self.traversal
        };
        let grid = self.arrays.as_ref().and_then(|arrays| arrays.grid);
        let mut emit = |builder: &mut FuncBuilder, index| {
            let mut operands = inputs
                .iter()
                .zip(&steps[0].0)
                .map(|(&input, (_, element))| input.read(builder, index, element))
                .collect::<Result<Vec<_>, _>>()?;
            for (params, body) in prefix {
                let values = params
                    .iter()
                    .map(|(sym, _)| *sym)
                    .zip(operands.into_iter().chain(captured.iter().copied()))
                    .collect();
                let result = lower_region(src, *body, builder, values, Destination::Virtual, None)?
                    .ok_or_else(|| invalid("map callback result"))?;
                operands = vec![result];
            }
            let first = operands[0];
            let values = last
                .0
                .iter()
                .map(|(sym, _)| *sym)
                .zip(operands.into_iter().chain(captured.iter().copied()))
                .collect();
            if let Some(counter) = compact {
                let predicate = emit_region(
                    src,
                    last.1,
                    builder,
                    values,
                    Destination::Virtual,
                    None,
                    self.arrays.as_deref_mut(),
                    src.callback_storage(self.placement)?,
                    LookupMap::default(),
                    std::mem::take(&mut callback_extents),
                )?
                .ok_or_else(|| invalid("filter predicate"))?;
                let header = builder.current_block().ok_or_else(|| invalid("filter block"))?;
                let keep = builder.create_block();
                let end = builder.create_block();
                builder.set_control_header(header, ControlHeader::Selection { merge: end });
                builder.terminate(Terminator::CondBranch {
                    cond: predicate,
                    then_target: keep,
                    then_args: vec![],
                    else_target: end,
                    else_args: vec![],
                })?;
                builder.switch_to_block(keep)?;
                let n = builder.push_inst(InstKind::Load { place: counter }, uint.clone())?.into();
                output.store(builder, n, output_element, first)?;
                let next = builder
                    .push_inst(
                        InstKind::Op {
                            tag: OpTag::BinOp(BinaryOperator::Add),
                            operands: vec![n, ValueRef::Const(ConstantValue::U32(1))],
                        },
                        uint.clone(),
                    )?
                    .into();
                builder.push_void_inst(InstKind::Store {
                    place: counter,
                    value: next,
                })?;
                builder.terminate(Terminator::Branch {
                    target: end,
                    args: vec![],
                })?;
                builder.switch_to_block(end)?;
            } else {
                let target = match &output {
                    CollectiveTarget::Array(place, _) => {
                        Destination::Place(place.at(builder, index, output_element)?)
                    }
                    CollectiveTarget::Product(..) => Destination::Virtual,
                };
                let uploads = self
                    .arrays
                    .as_ref()
                    .and_then(|arrays| arrays.map_uploads.get(&event))
                    .cloned()
                    .unwrap_or_default();
                let element = emit_region(
                    src,
                    last.1,
                    builder,
                    values,
                    target,
                    None,
                    self.arrays.as_deref_mut(),
                    src.callback_storage(self.placement)?,
                    uploads,
                    std::mem::take(&mut callback_extents),
                )?;
                if let Destination::Virtual = target {
                    output.store(
                        builder,
                        index,
                        output_element,
                        element.ok_or_else(|| invalid("map product element"))?,
                    )?;
                }
            }
            Ok(())
        };
        match traversal {
            Some(Traversal::GridStride(width)) => grid_stride(self.builder, length, grid, width, emit)?,
            Some(Traversal::InvocationX) => {
                let index = invocation_value(self.builder, catalog().known().thread_id, &uint)?;
                emit(self.builder, index)?;
            }
            Some(Traversal::WorkgroupFold(_)) => {
                let lane = invocation_value(self.builder, catalog().known().local_id, &uint)?;
                in_bounds(self.builder, lane, length, |builder| emit(builder, lane))?;
                self.builder.push_void_inst(InstKind::ControlBarrier)?;
            }
            Some(
                Traversal::StagedFold(_)
                | Traversal::FoldChunk(_)
                | Traversal::WorkgroupScan(_)
                | Traversal::StagedScan(_)
                | Traversal::RectangularMap(_)
                | Traversal::AtomicIndexed(_)
                | Traversal::RangeScatter { .. }
                | Traversal::WorkgroupFilter(_)
                | Traversal::SubgroupRows(_)
                | Traversal::RowCollectives(_),
            ) => {
                return Err(invalid("workgroup collective selected for map"));
            }
            Some(Traversal::SerialRange) | None => serial_range(self.builder, length, emit)?,
        }
        let result = output.finish(self.builder)?;
        if let Some(counter) = compact {
            match result {
                Output::Value(value) => {
                    let binding = types::array_view_buffer(&self.builder.func().value_ref_type(value))
                        .ok_or_else(|| invalid("filter output binding"))?;
                    let len = self.builder.push_inst(InstKind::Load { place: counter }, uint)?.into();
                    return Output::Value(view(self.builder, binding, output_element, len)?)
                        .deliver(to, self.builder);
                }
                Output::PrivateArray(..) => {
                    let elements = result.value(self.builder)?;
                    let CollectionStorage::Array(capacity) =
                        src.collection_storage(event, self.placement)?
                    else {
                        return Err(invalid("private filter capacity plan"));
                    };
                    let capacity = Type::Constructed(TypeName::Size(capacity as usize), vec![]);
                    let len = self.builder.push_inst(InstKind::Load { place: counter }, uint)?.into();
                    let len = integer_cast(self.builder, len, &types::i32())?;
                    let ty = types::make_array1(
                        output_element.clone(),
                        types::array_variant_bounded(),
                        capacity,
                        types::no_buffer(),
                    );
                    let bounded = self.builder.push_inst(
                        InstKind::Op {
                            tag: OpTag::Tuple,
                            operands: vec![elements, len],
                        },
                        ty,
                    )?;
                    return Ok(Output::Value(bounded.into()));
                }
                _ => {}
            }
        }
        result.deliver(to, self.builder)
    }

    fn emit_length(&mut self, value: ValueRef, ty: &Type) -> Result<ValueRef, OptimizeError> {
        let layout_length = self
            .arrays
            .as_ref()
            .and_then(|arrays| arrays.flat_layouts.get(&value))
            .and_then(|layout| layout.extents.first().copied());
        let length = match layout_length {
            Some(length) => length,
            None => array_length(self.builder, value)?,
        };
        integer_cast(self.builder, length, ty)
    }

    fn value(&mut self, id: TermId) -> Result<ValueRef, OptimizeError> {
        if let Some(value) = self.values.get(&id) {
            return Ok(*value);
        }
        let value = self.emit_value(id)?;
        if value.as_ssa().is_some() && self.builder.recorded_length(value).is_none() {
            if let Some(extent) = self.src.planned_length(id) {
                if let ("FixedExtent", [size]) = self.src.app(extent)? {
                    let length = ValueRef::Const(ConstantValue::U32(self.src.u32(*size)?));
                    self.builder.record_length(value, length);
                }
            }
        }
        Ok(value)
    }

    fn emit_value(&mut self, id: TermId) -> Result<ValueRef, OptimizeError> {
        let src = self.src;
        let (inst, ty) = match src.app(id)? {
            ("Result", [site, slot]) => {
                let Some(output) = self.results.get(&(*site, src.usize(*slot)?)) else {
                    return Err(invalid("scheduled event result"));
                };
                return output.value(self.builder);
            }
            ("Var", [sym, _]) => {
                let Some(&definition) = src.definitions.get(sym) else {
                    return Err(invalid("imported value definition"));
                };
                if self.calls.contains(sym) {
                    return Err(OptimizeError::Unsupported("recursive value definition"));
                }
                let result = src.pure_result(definition)?;
                self.calls.push(*sym);
                let value = self.value(result);
                self.calls.pop();
                let value = value?;
                self.values.insert(id, value);
                return Ok(value);
            }
            ("Param", [sym, _]) => {
                let Some(value) = self.params.get(&src.symbol(*sym)?) else {
                    return Err(invalid("bound parameter"));
                };
                return Ok(*value);
            }
            ("I32", [n]) => {
                return Ok(ValueRef::Const(ConstantValue::I32(
                    i32::try_from(src.number(*n)?).map_err(|_| invalid("i32 literal"))?,
                )));
            }
            ("IntLit", [ty, n]) if src.ty(*ty)? == Type::Constructed(TypeName::UInt(32), vec![]) => {
                let n = src.text(*n)?.parse().map_err(|_| invalid("u32 literal"))?;
                return Ok(ValueRef::Const(ConstantValue::U32(n)));
            }
            ("IntLit", [ty, text]) => {
                let ty = src.ty(*ty)?;
                let text = src.text(*text)?.to_owned();
                let tag = match ty {
                    Type::Constructed(TypeName::Int(_), _) => OpTag::Int(text),
                    Type::Constructed(TypeName::UInt(_), _) => OpTag::Uint(text),
                    _ => return Err(invalid("integer literal type")),
                };
                (
                    InstKind::Op {
                        tag,
                        operands: vec![],
                    },
                    ty,
                )
            }
            ("BoolLit", [b]) => {
                let Term::Lit(Literal::Bool(b)) = src.dag.get(*b) else {
                    return Err(invalid("bool literal"));
                };
                return Ok(ValueRef::Const(ConstantValue::Bool(*b)));
            }
            ("F32", [n]) => {
                return Ok(ValueRef::Const(ConstantValue::from_f32(f32::from_bits(
                    src.u32(*n)?,
                ))));
            }
            ("FloatLit", [ty, bits]) => {
                let value = f32::from_bits(src.u32(*bits)?);
                (
                    InstKind::Op {
                        tag: OpTag::Float(value.to_string()),
                        operands: vec![],
                    },
                    src.ty(*ty)?,
                )
            }
            (op @ ("Eq" | "Add" | "Sub" | "Mul"), [ty, a, b]) => (
                InstKind::Op {
                    tag: OpTag::BinOp(match op {
                        "Eq" => BinaryOperator::Equal,
                        "Add" => BinaryOperator::Add,
                        "Sub" => BinaryOperator::Subtract,
                        _ => BinaryOperator::Multiply,
                    }),
                    operands: vec![self.value(*a)?, self.value(*b)?],
                },
                src.ty(*ty)?,
            ),
            ("Intrinsic", [ty, id, overload, args]) => {
                let Some(def) = catalog().defs().get(src.usize(*id)?) else {
                    return Err(invalid("builtin"));
                };
                let overload_idx = src.usize(*overload)?;
                if def.id != catalog().known().length && !def.is_speculatable(overload_idx) {
                    return Err(OptimizeError::Unsupported("non-speculatable vertex intrinsic"));
                }
                let operands: Vec<_> =
                    src.vector(*args)?.iter().map(|v| self.value(*v)).collect::<Result<_, _>>()?;
                if def.id == catalog().known().length {
                    let [value] = operands.as_slice() else {
                        return Err(invalid("length operand"));
                    };
                    return self.emit_length(*value, &src.ty(*ty)?);
                }
                (
                    InstKind::Op {
                        tag: OpTag::Intrinsic {
                            id: def.id,
                            overload_idx,
                        },
                        operands,
                    },
                    src.ty(*ty)?,
                )
            }
            ("If", [cond, yes, no]) => {
                let no = self.value(*no)?;
                let yes = self.value(*yes)?;
                let cond = self.value(*cond)?;
                let ty = self.builder.func().value_ref_type(yes);
                let plan = match src.expression_capacity(id) {
                    Some(plan) if src.buffered_expression_scope(self.placement)? => Some(plan),
                    _ => None,
                };
                let backing = if let Some(plan) = plan {
                    let arrays =
                        self.arrays.as_deref_mut().ok_or_else(|| invalid("conditional allocator"))?;
                    let element = ty.elem_type().ok_or_else(|| invalid("conditional array element"))?;
                    let count = arrays
                        .extent_in_scope(src, plan, &self.extents)?
                        .ok_or_else(|| invalid("conditional array capacity"))?;
                    let yes_len = array_length(self.builder, yes)?;
                    let no_len = array_length(self.builder, no)?;
                    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
                    let length =
                        self.builder.push_inst(InstKind::select(no_len, yes_len, cond), uint)?.into();
                    let dest = arrays.producer_view(self.builder, id, element, length, count)?;
                    Some((dest, element.clone(), yes_len, no_len))
                } else {
                    if self.builder.func().value_ref_type(no) != ty {
                        return Err(invalid("conditional value representations selected by egglog"));
                    }
                    None
                };
                if backing.is_some()
                    || !matches!(
                        &ty,
                        Type::Constructed(
                            TypeName::Bool
                                | TypeName::Int(_)
                                | TypeName::UInt(_)
                                | TypeName::Float(_)
                                | TypeName::Vec,
                            _
                        )
                    )
                {
                    // Aggregate selects have no portable WGSL instruction.
                    let header =
                        self.builder.current_block().ok_or_else(|| invalid("conditional header"))?;
                    let then_block = self.builder.create_block();
                    let else_block = self.builder.create_block();
                    let merge = self.builder.create_block();
                    let result = match &backing {
                        Some((dest, ..)) => *dest,
                        None => self.builder.add_block_param(merge, ty).into(),
                    };
                    self.builder.set_control_header(header, ControlHeader::Selection { merge });
                    self.builder.terminate(Terminator::CondBranch {
                        cond,
                        then_target: then_block,
                        then_args: vec![],
                        else_target: else_block,
                        else_args: vec![],
                    })?;
                    for (block, selected, on_true) in [(then_block, yes, true), (else_block, no, false)] {
                        self.builder.switch_to_block(block)?;
                        let args = if let Some((dest, element, yes_len, no_len)) = &backing {
                            let len = if on_true { *yes_len } else { *no_len };
                            copy_array(self.builder, selected, *dest, element, len)?;
                            vec![]
                        } else {
                            vec![selected]
                        };
                        self.builder.terminate(Terminator::Branch { target: merge, args })?;
                    }
                    self.builder.switch_to_block(merge)?;
                    self.values.insert(id, result);
                    return Ok(result);
                }
                (InstKind::select(no, yes, cond), ty)
            }
            ("BinaryValue", [ty, op, a, b]) => {
                let ("Binary", [name]) = src.app(*op)? else {
                    return Err(invalid("binary operator"));
                };
                let op =
                    BinaryOperator::try_from(src.text(*name)?).map_err(|_| invalid("binary operator"))?;
                (
                    InstKind::Op {
                        tag: OpTag::BinOp(op),
                        operands: vec![self.value(*a)?, self.value(*b)?],
                    },
                    src.ty(*ty)?,
                )
            }
            ("UnaryValue", [ty, op, a]) => {
                let ("Unary", [name]) = src.app(*op)? else {
                    return Err(invalid("unary operator"));
                };
                let op =
                    UnaryOperator::try_from(src.text(*name)?).map_err(|_| invalid("unary operator"))?;
                (
                    InstKind::Op {
                        tag: OpTag::UnaryOp(op),
                        operands: vec![self.value(*a)?],
                    },
                    src.ty(*ty)?,
                )
            }
            ("RangeValue", [ty, args]) => {
                let args = src.vector(*args)?;
                let mut operands: Vec<_> = args.iter().map(|v| self.value(*v)).collect::<Result<_, _>>()?;
                let length = operands.get_mut(1).ok_or_else(|| invalid("range length"))?;
                *length = clamp_range_length(self.builder, *length)?;
                (
                    InstKind::Op {
                        tag: OpTag::ArrayRange {
                            has_step: operands.len() == 3,
                        },
                        operands,
                    },
                    src.ty(*ty)?,
                )
            }
            ("Tuple", [ty, fields]) => {
                let operands: Vec<_> =
                    src.vector(*fields)?.iter().map(|v| self.value(*v)).collect::<Result<_, _>>()?;
                let mut ty = src.ty(*ty)?;
                if let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) = &mut ty {
                    *fields = operands.iter().map(|v| self.builder.func().value_ref_type(*v)).collect();
                }
                (
                    InstKind::Op {
                        tag: OpTag::Tuple,
                        operands,
                    },
                    ty,
                )
            }
            ("VecLit", [ty, fields]) => {
                let operands =
                    src.vector(*fields)?.iter().map(|v| self.value(*v)).collect::<Result<_, _>>()?;
                (
                    InstKind::Op {
                        tag: OpTag::Vector,
                        operands,
                    },
                    src.ty(*ty)?,
                )
            }
            ("ArrayLit", [ty, fields]) => {
                let ty = src.ty(*ty)?;
                let fields = src.vector(*fields)?;
                let element = collection_element(&ty).ok_or_else(|| invalid("array literal element"))?;
                let mut operands = Vec::with_capacity(fields.len());
                for &field in fields {
                    operands.push(self.value(field)?);
                }
                if let Some(binding) =
                    self.arrays.as_ref().and_then(|arrays| arrays.outputs.get(&id).copied())
                {
                    let len = u32::try_from(operands.len()).map_err(|_| invalid("array literal extent"))?;
                    let array = view(
                        self.builder,
                        binding,
                        &element,
                        ValueRef::Const(ConstantValue::U32(len)),
                    )?;
                    for (index, value) in operands.into_iter().enumerate() {
                        let index = ValueRef::Const(ConstantValue::U32(index as u32));
                        let at = ArrayPlace::Value(array).at(self.builder, index, &element)?;
                        store(self.builder, at, value)?;
                    }
                    self.values.insert(id, array);
                    return Ok(array);
                }
                for operand in &mut operands {
                    *operand = storage_cast(self.builder, *operand, &element)?;
                }
                (
                    InstKind::Op {
                        tag: OpTag::ArrayLit,
                        operands,
                    },
                    ty,
                )
            }
            ("TupleProj", [ty, tuple, index]) => {
                let index = src.u32(*index)?;
                let base = self.value(*tuple)?;
                let physical = self.builder.func().value_ref_type(base);
                let ty = match &physical {
                    Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) => {
                        fields.get(index as usize).cloned().ok_or_else(|| invalid("projection field"))?
                    }
                    _ => src.ty(*ty)?,
                };
                (
                    InstKind::Op {
                        tag: OpTag::Project { index },
                        operands: vec![base],
                    },
                    ty,
                )
            }
            (head, _) => {
                return Err(OptimizeError::Output(format!(
                    "unsupported SSA value expression {head}"
                )));
            }
        };
        let value = self.builder.push_inst_with_span(inst, ty, src.spans.get(&id).copied())?.into();
        self.values.insert(id, value);
        Ok(value)
    }
}

enum CollectiveTarget {
    Array(ArrayPlace, Output),
    Product(Vec<CollectiveTarget>, Option<PlaceId>),
}

impl CollectiveTarget {
    fn fixed(builder: &mut FuncBuilder, array: &Type, size: usize) -> Result<Self, OptimizeError> {
        if let Some(fields) = types::as_soa_tuple(array) {
            return Ok(Self::Product(
                fields.iter().map(|field| Self::fixed(builder, field, size)).collect::<Result<_, _>>()?,
                None,
            ));
        }
        let element = array.elem_type().ok_or_else(|| invalid("private collection element"))?;
        Self::local(builder, size, element)
    }

    fn local(builder: &mut FuncBuilder, size: usize, element: &Type) -> Result<Self, OptimizeError> {
        let place = builder.new_place(types::sized_array(size, element.clone()));
        builder.push_void_inst(InstKind::Alloca { result: place })?;
        let length = ValueRef::Const(ConstantValue::U32(
            u32::try_from(size).map_err(|_| invalid("local array extent"))?,
        ));
        Ok(Self::Array(
            ArrayPlace::Local(place, length),
            Output::PrivateArray(place, length),
        ))
    }

    fn into_place(builder: &mut FuncBuilder, place: PlaceId, length: ValueRef) -> Result<Self, OptimizeError> {
        let destination = Destination::Place(place);
        let Some(fields) = types::as_soa_tuple(builder.place_elem_ty(place)).map(<[_]>::to_vec) else {
            return Ok(Self::Array(ArrayPlace::Local(place, length), Output::Delivered(destination)));
        };
        let fields = fields
            .into_iter()
            .enumerate()
            .map(|(index, ty)| {
                let field = builder.new_place(ty);
                let index = u32::try_from(index).map_err(|_| invalid("collection field index"))?;
                builder.push_void_inst(InstKind::PlaceIndex {
                    place,
                    index: ValueRef::Const(ConstantValue::U32(index)),
                    result: field,
                })?;
                Self::into_place(builder, field, length)
            })
            .collect::<Result<_, OptimizeError>>()?;
        Ok(Self::Product(fields, Some(place)))
    }

    fn store(
        &self,
        builder: &mut FuncBuilder,
        index: ValueRef,
        element: &Type,
        value: ValueRef,
    ) -> Result<(), OptimizeError> {
        match self {
            Self::Array(place, _) => {
                let target = place.at(builder, index, element)?;
                store(builder, target, value)
            }
            Self::Product(fields, _) => {
                let Type::Constructed(TypeName::Tuple(_), types) = builder.func().value_ref_type(value)
                else {
                    return Err(invalid("collective product element"));
                };
                let Type::Constructed(TypeName::Tuple(_), elements) = element else {
                    return Err(invalid("collective product type"));
                };
                if fields.len() != types.len() || fields.len() != elements.len() {
                    return Err(invalid("collective product arity"));
                }
                for (i, ((field, ty), element)) in fields.iter().zip(types).zip(elements).enumerate() {
                    let value = project_field(builder, value, i as u32, &ty)?;
                    field.store(builder, index, element, value)?;
                }
                Ok(())
            }
        }
    }

    fn finish(self, builder: &mut FuncBuilder) -> Result<Output, OptimizeError> {
        match self {
            Self::Array(_, output) => Ok(output),
            Self::Product(_, Some(place)) => Ok(Output::Delivered(Destination::Place(place))),
            Self::Product(fields, None) => {
                let mut operands = Vec::with_capacity(fields.len());
                let mut types = Vec::with_capacity(fields.len());
                for field in fields {
                    let value = field.finish(builder)?.value(builder)?;
                    types.push(builder.func().value_ref_type(value));
                    operands.push(value);
                }
                let product = builder
                    .push_inst(
                        InstKind::Op {
                            tag: OpTag::Tuple,
                            operands,
                        },
                        types::tuple(types),
                    )?
                    .into();
                Ok(Output::Value(product))
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum ArrayPlace {
    Value(ValueRef),
    Local(PlaceId, ValueRef),
}

impl ArrayPlace {
    fn ty(self, builder: &FuncBuilder) -> Type {
        match self {
            Self::Value(value) => builder.func().value_ref_type(value),
            Self::Local(place, _) => builder.place_elem_ty(place).clone(),
        }
    }

    fn length(self, builder: &mut FuncBuilder) -> Result<ValueRef, OptimizeError> {
        match self {
            Self::Value(value) => array_length(builder, value),
            Self::Local(_, length) => Ok(length),
        }
    }

    pub(super) fn read(
        self,
        builder: &mut FuncBuilder,
        index: ValueRef,
        element: &Type,
    ) -> Result<ValueRef, OptimizeError> {
        if let Self::Value(value @ ValueRef::Ssa(id)) = self {
            let ty = builder.func().value_type(id).clone();
            if let Some(fields) = types::as_soa_tuple(&ty) {
                let unpacked;
                let row = if matches!(element, Type::Constructed(TypeName::Tuple(_), _)) {
                    element
                } else {
                    let Some(row) = collection_element(&ty) else {
                        return Err(invalid("component collection element"));
                    };
                    unpacked = row;
                    &unpacked
                };
                let Type::Constructed(TypeName::Tuple(_), elements) = row else {
                    return Err(invalid("component collection row"));
                };
                if fields.len() != elements.len() {
                    return Err(invalid("tuple collection element arity"));
                }
                let mut operands = Vec::with_capacity(fields.len());
                for (field, (array, ty)) in fields.iter().zip(elements).enumerate() {
                    let value = project_field(builder, value, field as u32, array)?;
                    operands.push(Self::Value(value).read(builder, index, ty)?);
                }
                let value = builder
                    .push_inst(
                        InstKind::Op {
                            tag: OpTag::Tuple,
                            operands,
                        },
                        row.clone(),
                    )?
                    .into();
                // A fixed row reconstructed from component arrays is an inline value.
                if let (Some(Type::Variable(_)), Some(Type::Constructed(TypeName::Size(size), _))) =
                    (element.array_variant(), element.array_size())
                {
                    if element.array_rank() == Some(1) {
                        let Some(item) = element.elem_type() else {
                            return Err(invalid("component row element type"));
                        };
                        return storage_cast(builder, value, &types::sized_array(*size, item.clone()));
                    }
                }
                return storage_cast(builder, value, element);
            }
            if builder.func().value_type(id).array_variant().is_some_and(|v| {
                types::is_array_variant_composite(v)
                    || types::is_array_variant_virtual(v)
                    || types::is_array_variant_bounded(v)
            }) {
                let index = if builder
                    .func()
                    .value_type(id)
                    .array_variant()
                    .is_some_and(types::is_array_variant_virtual)
                {
                    integer_cast(builder, index, element)?
                } else {
                    index
                };
                return Ok(builder
                    .push_inst(
                        InstKind::Op {
                            tag: OpTag::Index,
                            operands: vec![value, index],
                        },
                        element.clone(),
                    )?
                    .into());
            }
        }
        let place = self.at(builder, index, element)?;
        let ty = builder.place_elem_ty(place).clone();
        let value = builder.push_inst(InstKind::Load { place }, ty)?.into();
        storage_cast(builder, value, element)
    }

    pub(super) fn at(
        self,
        builder: &mut FuncBuilder,
        index: ValueRef,
        element: &Type,
    ) -> Result<PlaceId, OptimizeError> {
        let element = match self {
            Self::Value(view) => builder
                .func()
                .value_ref_type(view)
                .elem_type()
                .cloned()
                .ok_or_else(|| invalid("storage view element"))?,
            Self::Local(place, _) => {
                collection_element(builder.place_elem_ty(place)).unwrap_or_else(|| element.clone())
            }
        };
        let result = builder.new_place(element);
        builder.push_void_inst(match self {
            Self::Value(view) => InstKind::ViewIndex { view, index, result },
            Self::Local(place, _) => InstKind::PlaceIndex { place, index, result },
        })?;
        Ok(result)
    }
}

fn maximum_length(builder: &mut FuncBuilder, a: ValueRef, b: ValueRef) -> Result<ValueRef, OptimizeError> {
    let larger = scan_binary(builder, BinaryOperator::Greater, a, b, &types::bool_type())?;
    let ty = Type::Constructed(TypeName::UInt(32), vec![]);
    Ok(builder.push_inst(InstKind::select(b, a, larger), ty)?.into())
}

fn copy_array(
    b: &mut FuncBuilder,
    src: ValueRef,
    dst: ValueRef,
    elem: &Type,
    len: ValueRef,
) -> Result<(), OptimizeError> {
    serial_range(b, len, |b, i| {
        let value = ArrayPlace::Value(src).read(b, i, elem)?;
        let place = ArrayPlace::Value(dst).at(b, i, elem)?;
        store(b, place, value)
    })
}

pub(super) fn callback_body(
    src: &Decode<'_>,
    callback: TermId,
) -> Result<(Vec<(SymbolId, Type)>, TermId), OptimizeError> {
    match src.app(callback)? {
        ("Var", [sym, _]) => {
            let Some(&definition) = src.definitions.get(sym) else {
                return Err(invalid("callback definition"));
            };
            src.function_body(definition)
        }
        ("Lambda", [_, binders, body]) => Ok((
            src.vector(*binders)?.iter().map(|b| src.binder(*b)).collect::<Result<Vec<_>, _>>()?,
            *body,
        )),
        _ => Err(invalid("collection callback")),
    }
}

fn in_bounds(
    builder: &mut FuncBuilder,
    index: ValueRef,
    capacity: ValueRef,
    emit: impl FnOnce(&mut FuncBuilder) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let cond = builder.push_inst(
        InstKind::Op {
            tag: OpTag::BinOp(BinaryOperator::Less),
            operands: vec![index, capacity],
        },
        types::bool_type(),
    )?;
    guard_if(builder, cond.into(), emit)
}

pub(super) fn guard_if(
    builder: &mut FuncBuilder,
    cond: ValueRef,
    emit: impl FnOnce(&mut FuncBuilder) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let header = builder.current_block().ok_or_else(|| invalid("indexed update block"))?;
    let update = builder.create_block();
    let done = builder.create_block();
    builder.set_control_header(header, ControlHeader::Selection { merge: done });
    builder.terminate(Terminator::CondBranch {
        cond,
        then_target: update,
        then_args: vec![],
        else_target: done,
        else_args: vec![],
    })?;
    builder.switch_to_block(update)?;
    emit(builder)?;
    builder.terminate(Terminator::Branch {
        target: done,
        args: vec![],
    })?;
    builder.switch_to_block(done)?;
    Ok(())
}

pub(super) fn project_field(
    builder: &mut FuncBuilder,
    value: ValueRef,
    index: u32,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::Project { index },
                operands: vec![value],
            },
            ty.clone(),
        )?
        .into())
}

fn with_product_field(
    builder: &mut FuncBuilder,
    value: ValueRef,
    index: u32,
    field: ValueRef,
) -> Result<ValueRef, OptimizeError> {
    let Type::Constructed(kind @ (TypeName::Tuple(_) | TypeName::Record(_)), fields) =
        builder.func().value_ref_type(value)
    else {
        return Err(invalid("loop carry product"));
    };
    let mut operands = Vec::with_capacity(fields.len());
    for (i, ty) in fields.iter().enumerate() {
        operands.push(if i as u32 == index { field } else { project_field(builder, value, i as u32, ty)? });
    }
    let ty = Type::Constructed(
        kind,
        operands.iter().map(|&value| builder.func().value_ref_type(value)).collect(),
    );
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::Tuple,
                operands,
            },
            ty,
        )?
        .into())
}

fn same_local_representation(physical: &Type, declared: &Type) -> bool {
    if physical == declared {
        return true;
    }
    if let (
        Type::Constructed(kind @ (TypeName::Tuple(_) | TypeName::Record(_)), fields),
        Type::Constructed(declared_kind, declared_fields),
    ) = (physical, declared)
    {
        return kind == declared_kind
            && fields.len() == declared_fields.len()
            && fields.iter().zip(declared_fields).all(|(field, ty)| same_local_representation(field, ty));
    }
    let (Some(source), Some(target)) = (physical.as_tensor(), declared.as_tensor()) else {
        return false;
    };
    physical.array_variant().is_some_and(types::is_array_variant_composite)
        && declared.array_variant().is_some_and(|variant| {
            matches!(variant, Type::Variable(_))
                || types::is_array_variant_abstract(variant)
                || types::is_array_variant_composite(variant)
        })
        && source.dims.len() == target.dims.len()
        && source.dims == target.dims
        && same_local_representation(source.elem, target.elem)
}

fn nested_array_rank(ty: &Type) -> usize {
    if ty.is_array() {
        ty.as_tensor().map_or(0, |tensor| tensor.dims.len() + nested_array_rank(tensor.elem))
    } else if let Some(fields) = types::as_soa_tuple(ty) {
        fields.iter().map(nested_array_rank).max().unwrap_or(0)
    } else {
        0
    }
}

fn resolve_static_extents(ty: &Type, extents: &[Option<usize>]) -> Type {
    if let Some(fields) = types::as_soa_tuple(ty) {
        return types::tuple(fields.iter().map(|field| resolve_static_extents(field, extents)).collect());
    }
    let Type::Constructed(TypeName::Array, args) = ty else {
        return ty.clone();
    };
    let [element, variant, dimensions @ .., region] = args.as_slice() else {
        return ty.clone();
    };
    let dimensions: Vec<_> = dimensions
        .iter()
        .enumerate()
        .map(|(axis, dim)| {
            let extent = extents.get(axis).copied().flatten();
            if let (Some(extent), Type::Variable(_) | Type::Constructed(TypeName::SizePlaceholder, _)) =
                (extent, dim)
            {
                Type::Constructed(TypeName::Size(extent), vec![])
            } else {
                dim.clone()
            }
        })
        .collect();
    let inner = &extents[dimensions.len().min(extents.len())..];
    let mut args = vec![resolve_static_extents(element, inner), variant.clone()];
    args.extend(dimensions);
    args.push(region.clone());
    Type::Constructed(TypeName::Array, args)
}

pub(super) fn array_length(builder: &mut FuncBuilder, value: ValueRef) -> Result<ValueRef, OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    if let Some(length) = builder.recorded_length(value) {
        return integer_cast(builder, length, &uint);
    }
    let ty = builder.func().value_ref_type(value);
    if ty.array_variant().is_some_and(types::is_array_variant_bounded) {
        let len = project_field(builder, value, 1, &types::i32())?;
        return integer_cast(builder, len, &uint);
    }
    if let Some(fields) = types::as_soa_tuple(&ty) {
        let field = project_field(builder, value, 0, &fields[0])?;
        return array_length(builder, field);
    }
    if ty.array_variant().is_some_and(types::is_array_variant_virtual) {
        let Some(element) = ty.elem_type() else {
            return Err(invalid("range element"));
        };
        let len = builder.push_inst(
            InstKind::Op {
                tag: OpTag::Project { index: 2 },
                operands: vec![value],
            },
            element.clone(),
        )?;
        return integer_cast(builder, len.into(), &uint);
    }
    if ty.array_variant().is_some_and(types::is_array_variant_view) {
        return Ok(builder
            .push_inst(
                InstKind::Op {
                    tag: OpTag::StorageViewLen,
                    operands: vec![value],
                },
                uint,
            )?
            .into());
    }
    if ty.array_variant().is_some_and(types::is_array_variant_composite) {
        let len = builder.push_inst(
            InstKind::Op {
                tag: OpTag::Intrinsic {
                    id: catalog().known().length,
                    overload_idx: 0,
                },
                operands: vec![value],
            },
            types::i32(),
        )?;
        return integer_cast(builder, len.into(), &uint);
    }
    Err(invalid("collection length"))
}

pub(super) fn store(
    builder: &mut FuncBuilder,
    place: PlaceId,
    value: ValueRef,
) -> Result<(), OptimizeError> {
    let ty = builder.place_elem_ty(place).clone();
    let value = storage_cast(builder, value, &ty)?;
    builder.push_void_inst(InstKind::Store { place, value })?;
    Ok(())
}

pub(super) fn storage_cast(
    builder: &mut FuncBuilder,
    value: ValueRef,
    target: &Type,
) -> Result<ValueRef, OptimizeError> {
    let ty = builder.func().value_ref_type(value);
    if same_local_representation(&ty, target) {
        return Ok(value);
    }
    let bool_ty = types::bool_type();
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let zero = ValueRef::Const(ConstantValue::U32(0));
    if ty == bool_ty && *target == uint {
        return Ok(builder
            .push_inst(
                InstKind::select(zero, ValueRef::Const(ConstantValue::U32(1)), value),
                uint,
            )?
            .into());
    }
    if ty == uint && *target == bool_ty {
        return Ok(builder
            .push_inst(
                InstKind::Op {
                    tag: OpTag::BinOp(BinaryOperator::NotEqual),
                    operands: vec![value, zero],
                },
                bool_ty,
            )?
            .into());
    }
    if let (
        Type::Constructed(a @ (TypeName::Tuple(_) | TypeName::Record(_)), fields),
        Type::Constructed(b, target_fields),
    ) = (&ty, target)
    {
        if a == b && fields.len() == target_fields.len() {
            let mut operands = Vec::with_capacity(fields.len());
            for (index, (field, target)) in fields.iter().zip(target_fields).enumerate() {
                let field = project_field(builder, value, index as u32, field)?;
                operands.push(storage_cast(builder, field, target)?);
            }
            return Ok(builder
                .push_inst(
                    InstKind::Op {
                        tag: OpTag::Tuple,
                        operands,
                    },
                    target.clone(),
                )?
                .into());
        }
    }
    if target.array_variant().is_some_and(types::is_array_variant_composite) {
        if let Some(Type::Constructed(TypeName::Size(size), _)) = target.array_size() {
            if ty.is_array() || types::as_soa_tuple(&ty).is_some() {
                let element = collection_element(&ty).ok_or_else(|| invalid("source collection element"))?;
                let Some(target_element) = target.elem_type() else {
                    return Err(invalid("composite element"));
                };
                if *size == 0 {
                    return Ok(builder
                        .push_inst(
                            InstKind::Op {
                                tag: OpTag::ArrayLit,
                                operands: vec![],
                            },
                            target.clone(),
                        )?
                        .into());
                }
                let place = builder.new_place(target.clone());
                builder.push_void_inst(InstKind::Alloca { result: place })?;
                let len = ValueRef::Const(ConstantValue::U32(
                    u32::try_from(*size).map_err(|_| invalid("composite length"))?,
                ));
                serial_range(builder, len, |builder, index| {
                    let item = ArrayPlace::Value(value).read(builder, index, &element)?;
                    let at = ArrayPlace::Local(place, len).at(builder, index, target_element)?;
                    store(builder, at, item)
                })?;
                return Ok(builder.push_inst(InstKind::Load { place }, target.clone())?.into());
            }
        }
    }
    Err(OptimizeError::Output(format!(
        "cannot convert storage value from {ty} to {target}"
    )))
}

fn scan_phase(
    builder: &mut FuncBuilder,
    phase: ScanPhase,
    grid: Option<(u32, u32, u32)>,
    input: ArrayPlace,
    neutral: ValueRef,
    length: ValueRef,
    element: &Type,
    combine: impl Fn(&mut FuncBuilder, ValueRef, ValueRef) -> Result<ValueRef, OptimizeError>,
    read: impl Fn(&mut FuncBuilder, ValueRef) -> Result<ValueRef, OptimizeError>,
    map: Option<impl Fn(&mut FuncBuilder, ValueRef, ValueRef) -> Result<(), OptimizeError>>,
) -> Result<ValueRef, OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let literal = |n| ValueRef::Const(ConstantValue::U32(n));
    let known = catalog().known();
    if let ScanPhase::Carries { width, values } = phase {
        scan_tiles(
            builder,
            width,
            literal(0),
            length,
            read,
            |builder, index, value| {
                let slot = ArrayPlace::Value(values).at(builder, index, element)?;
                store(builder, slot, value)
            },
            neutral,
            element,
            combine,
        )?;
        return Ok(values);
    }
    let (group, groups) = workgroup_geometry(builder, grid)?;
    let (first, count) = chunk_bounds(builder, length, group, groups)?;
    match phase {
        ScanPhase::Chunks {
            width,
            output,
            carries,
        } => {
            let total = scan_tiles(
                builder,
                width,
                first,
                count,
                read,
                |builder, index, value| {
                    let slot = ArrayPlace::Value(output).at(builder, index, element)?;
                    store(builder, slot, value)
                },
                neutral,
                element,
                combine,
            )?;
            let slot = ArrayPlace::Value(carries).at(builder, group, element)?;
            let lane = invocation_value(builder, known.local_id, &uint)?;
            let leader = scan_binary(
                builder,
                BinaryOperator::Equal,
                lane,
                literal(0),
                &types::bool_type(),
            )?;
            guard_if(builder, leader, |builder| store(builder, slot, total))?;
            Ok(output)
        }
        ScanPhase::Apply {
            width,
            output,
            carries,
        } => {
            let has_carry = scan_binary(
                builder,
                BinaryOperator::Greater,
                group,
                literal(0),
                &types::bool_type(),
            )?;
            let write_range = |builder: &mut FuncBuilder, carry| {
                let lane = invocation_value(builder, known.local_id, &uint)?;
                index_range(builder, count, lane, literal(width), |builder, index| {
                    let index = scan_binary(builder, BinaryOperator::Add, first, index, &uint)?;
                    let value = input.read(builder, index, element)?;
                    let value =
                        if let Some(carry) = carry { combine(builder, carry, value)? } else { value };
                    let slot = ArrayPlace::Value(output).at(builder, index, element)?;
                    store(builder, slot, value)?;
                    if let Some(map) = &map {
                        map(builder, index, value)?;
                    }
                    Ok(())
                })
            };
            guard_if(builder, has_carry, |builder| {
                let previous = scan_binary(builder, BinaryOperator::Subtract, group, literal(1), &uint)?;
                let carry = ArrayPlace::Value(carries).read(builder, previous, element)?;
                write_range(builder, Some(carry))
            })?;
            if map.is_some() {
                let first_group = scan_binary(
                    builder,
                    BinaryOperator::Equal,
                    group,
                    literal(0),
                    &types::bool_type(),
                )?;
                guard_if(builder, first_group, |builder| write_range(builder, None))?;
            }
            Ok(output)
        }
        ScanPhase::Carries { .. } => unreachable!("carry scan handled above"),
    }
}

fn scan_tiles(
    builder: &mut FuncBuilder,
    width: u32,
    first: ValueRef,
    count: ValueRef,
    read: impl Fn(&mut FuncBuilder, ValueRef) -> Result<ValueRef, OptimizeError>,
    write: impl Fn(&mut FuncBuilder, ValueRef, ValueRef) -> Result<(), OptimizeError>,
    neutral: ValueRef,
    element: &Type,
    combine: impl Fn(&mut FuncBuilder, ValueRef, ValueRef) -> Result<ValueRef, OptimizeError>,
) -> Result<ValueRef, OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let literal = |n| ValueRef::Const(ConstantValue::U32(n));
    let lane = invocation_value(builder, catalog().known().local_id, &uint)?;
    let acc = builder.new_place(element.clone());
    let carry = builder.new_place(element.clone());
    builder.push_void_inst(InstKind::Alloca { result: acc })?;
    builder.push_void_inst(InstKind::Alloca { result: carry })?;
    store(builder, carry, neutral)?;
    let shared = workgroup_array(builder, element, width)?;
    let own = shared.at(builder, lane, element)?;
    index_range(builder, count, literal(0), literal(width), |builder, tile| {
        let remaining = scan_binary(builder, BinaryOperator::Subtract, count, tile, &uint)?;
        let active = scan_binary(
            builder,
            BinaryOperator::Less,
            lane,
            remaining,
            &types::bool_type(),
        )?;
        let base = scan_binary(builder, BinaryOperator::Add, first, tile, &uint)?;
        let index = scan_binary(builder, BinaryOperator::Add, base, lane, &uint)?;
        store(builder, acc, neutral)?;
        guard_if(builder, active, |builder| {
            let value = read(builder, index)?;
            store(builder, acc, value)
        })?;
        let prefix = workgroup_prefix(builder, width, lane, shared, acc, element, &combine)?;
        let previous = builder.push_inst(InstKind::Load { place: carry }, element.clone())?.into();
        let prefix = combine(builder, previous, prefix)?;
        guard_if(builder, active, |builder| write(builder, index, prefix))?;
        store(builder, own, prefix)?;
        builder.push_void_inst(InstKind::ControlBarrier)?;
        let last = shared.read(builder, literal(width - 1), element)?;
        store(builder, carry, last)?;
        builder.push_void_inst(InstKind::ControlBarrier)?;
        Ok(())
    })?;
    Ok(builder.push_inst(InstKind::Load { place: carry }, element.clone())?.into())
}

pub(super) fn scan_binary(
    builder: &mut FuncBuilder,
    op: BinaryOperator,
    left: ValueRef,
    right: ValueRef,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(op),
                operands: vec![left, right],
            },
            ty.clone(),
        )?
        .into())
}

fn cooperative_scan(
    builder: &mut FuncBuilder,
    width: u32,
    input: ArrayPlace,
    output: ArrayPlace,
    neutral: ValueRef,
    length: ValueRef,
    element: &Type,
    combine: impl Fn(&mut FuncBuilder, ValueRef, ValueRef) -> Result<ValueRef, OptimizeError>,
) -> Result<(), OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let lane = invocation_value(builder, catalog().known().local_id, &uint)?;
    let acc = builder.new_place(element.clone());
    builder.push_void_inst(InstKind::Alloca { result: acc })?;
    store(builder, acc, neutral)?;
    in_bounds(builder, lane, length, |b| {
        let value = input.read(b, lane, element)?;
        store(b, acc, value)
    })?;
    let shared = workgroup_array(builder, element, width)?;
    let value = workgroup_prefix(builder, width, lane, shared, acc, element, combine)?;
    in_bounds(builder, lane, length, |b| {
        let place = output.at(b, lane, element)?;
        store(b, place, value)
    })
}

fn workgroup_prefix(
    builder: &mut FuncBuilder,
    width: u32,
    lane: ValueRef,
    shared: ArrayPlace,
    acc: PlaceId,
    element: &Type,
    combine: impl Fn(&mut FuncBuilder, ValueRef, ValueRef) -> Result<ValueRef, OptimizeError>,
) -> Result<ValueRef, OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let literal = |n| ValueRef::Const(ConstantValue::U32(n));
    let own = shared.at(builder, lane, element)?;
    serial_range(builder, literal(width.ilog2()), |b, step| {
        let value = b.push_inst(InstKind::Load { place: acc }, element.clone())?.into();
        store(b, own, value)?;
        b.push_void_inst(InstKind::ControlBarrier)?;
        let stride = b
            .push_inst(
                InstKind::Op {
                    tag: OpTag::BinOp(BinaryOperator::ShiftLeft),
                    operands: vec![literal(1), step],
                },
                uint.clone(),
            )?
            .into();
        let active = b.push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(BinaryOperator::GreaterEqual),
                operands: vec![lane, stride],
            },
            types::bool_type(),
        )?;
        guard_if(b, active.into(), |b| {
            let previous = b.push_inst(
                InstKind::Op {
                    tag: OpTag::BinOp(BinaryOperator::Subtract),
                    operands: vec![lane, stride],
                },
                uint.clone(),
            )?;
            let left = shared.read(b, previous.into(), element)?;
            let result = combine(b, left, value)?;
            store(b, acc, result)
        })?;
        // Keep the current prefix available until every lane has read it.
        b.push_void_inst(InstKind::ControlBarrier)?;
        Ok(())
    })?;
    Ok(builder.push_inst(InstKind::Load { place: acc }, element.clone())?.into())
}

pub(super) fn cooperative_filter(
    builder: &mut FuncBuilder,
    width: u32,
    input: ArrayPlace,
    output: ArrayPlace,
    length: ValueRef,
    element: &Type,
    predicate: impl Fn(&mut FuncBuilder, ValueRef) -> Result<ValueRef, OptimizeError>,
    map_survivor: impl Fn(&mut FuncBuilder, ValueRef) -> Result<ValueRef, OptimizeError>,
) -> Result<ValueRef, OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let literal = |n| ValueRef::Const(ConstantValue::U32(n));
    let arithmetic = |b: &mut FuncBuilder, op, left, right| -> Result<ValueRef, OptimizeError> {
        Ok(b.push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(op),
                operands: vec![left, right],
            },
            uint.clone(),
        )?
        .into())
    };
    let lane = invocation_value(builder, catalog().known().local_id, &uint)?;
    let shared = workgroup_array(builder, &uint, width)?;
    let own = shared.at(builder, lane, &uint)?;
    let prefix = builder.new_place(uint.clone());
    let total = builder.new_place(uint.clone());
    builder.push_void_inst(InstKind::Alloca { result: prefix })?;
    builder.push_void_inst(InstKind::Alloca { result: total })?;
    store(builder, total, literal(0))?;
    index_range(builder, length, literal(0), literal(width), |b, tile| {
        let index = arithmetic(b, BinaryOperator::Add, tile, lane)?;
        store(b, prefix, literal(0))?;
        in_bounds(b, index, length, |b| {
            let value = input.read(b, index, element)?;
            let keep = predicate(b, value)?;
            let flag = b.push_inst(InstKind::select(literal(0), literal(1), keep), uint.clone())?;
            store(b, prefix, flag.into())
        })?;
        let flag = b.push_inst(InstKind::Load { place: prefix }, uint.clone())?.into();
        let inclusive = workgroup_prefix(b, width, lane, shared, prefix, &uint, |b, left, right| {
            arithmetic(b, BinaryOperator::Add, left, right)
        })?;
        store(b, own, inclusive)?;
        b.push_void_inst(InstKind::ControlBarrier)?;
        let previous = b.push_inst(InstKind::Load { place: total }, uint.clone())?.into();
        let writes = b.push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(BinaryOperator::NotEqual),
                operands: vec![flag, literal(0)],
            },
            types::bool_type(),
        )?;
        guard_if(b, writes.into(), |b| {
            let index_in_tile = arithmetic(b, BinaryOperator::Subtract, inclusive, literal(1))?;
            let dest = arithmetic(b, BinaryOperator::Add, previous, index_in_tile)?;
            let place = output.at(b, dest, element)?;
            let item = input.read(b, index, element)?;
            let mapped = map_survivor(b, item)?;
            store(b, place, mapped)
        })?;
        let tile_count = shared.read(b, literal(width - 1), &uint)?;
        let total_count = arithmetic(b, BinaryOperator::Add, previous, tile_count)?;
        store(b, total, total_count)?;
        // The next tile reuses the prefix bank.
        b.push_void_inst(InstKind::ControlBarrier)?;
        Ok(())
    })?;
    Ok(builder.push_inst(InstKind::Load { place: total }, uint)?.into())
}

fn workgroup_array(
    builder: &mut FuncBuilder,
    element: &Type,
    width: u32,
) -> Result<ArrayPlace, OptimizeError> {
    workgroup_bank(builder, element, width, 0)
}

fn workgroup_bank(
    builder: &mut FuncBuilder,
    element: &Type,
    width: u32,
    id: u32,
) -> Result<ArrayPlace, OptimizeError> {
    let view = builder.push_inst(
        InstKind::Op {
            tag: OpTag::StorageView(PureViewSource::Workgroup {
                id,
                count: width.max(1),
            }),
            operands: vec![
                ValueRef::Const(ConstantValue::U32(0)),
                ValueRef::Const(ConstantValue::U32(width)),
            ],
        },
        types::view_array_with_size(
            &storage_value_type(element),
            Type::Constructed(TypeName::Size(width as usize), vec![]),
            types::no_buffer(),
        ),
    )?;
    Ok(ArrayPlace::Value(view.into()))
}

pub(super) fn chunk_bounds(
    builder: &mut FuncBuilder,
    length: ValueRef,
    index: ValueRef,
    chunks: ValueRef,
) -> Result<(ValueRef, ValueRef), OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let zero = ValueRef::Const(ConstantValue::U32(0));
    let one = ValueRef::Const(ConstantValue::U32(1));
    let bin = |b: &mut FuncBuilder, op, left, right, ty: &Type| {
        b.push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(op),
                operands: vec![left, right],
            },
            ty.clone(),
        )
        .map(ValueRef::from)
    };
    let base = bin(builder, BinaryOperator::Divide, length, chunks, &uint)?;
    let excess = bin(builder, BinaryOperator::Remainder, length, chunks, &uint)?;
    let extra = bin(builder, BinaryOperator::Less, index, excess, &types::bool_type())?;
    let preceding_extras = builder.push_inst(InstKind::select(excess, index, extra), uint.clone())?.into();
    let preceding_base = bin(builder, BinaryOperator::Multiply, index, base, &uint)?;
    let start = bin(
        builder,
        BinaryOperator::Add,
        preceding_base,
        preceding_extras,
        &uint,
    )?;
    let extra = builder.push_inst(InstKind::select(zero, one, extra), uint.clone())?.into();
    let count = bin(builder, BinaryOperator::Add, base, extra, &uint)?;
    Ok((start, count))
}

fn cooperative_reduce(
    src: &Decode<'_>,
    builder: &mut FuncBuilder,
    width: u32,
    input: ArrayPlace,
    neutral: ValueRef,
    first: ValueRef,
    length: ValueRef,
    params: &[(SymbolId, Type)],
    body: TermId,
    captures: &[ValueRef],
    map: Option<&ReductionMap>,
) -> Result<ValueRef, OptimizeError> {
    let ty = &params[0].1;
    reduce_workgroup(
        builder,
        width,
        neutral,
        first,
        length,
        ty,
        |b, index| read_reduction_element(src, b, input, index, &params[1].1, map),
        |b, left, right| combine_reduction(src, b, params, body, captures, left, right),
    )
}

pub(super) fn read_reduction_element(
    src: &Decode<'_>,
    builder: &mut FuncBuilder,
    input: ArrayPlace,
    index: ValueRef,
    element: &Type,
    map: Option<&ReductionMap>,
) -> Result<ValueRef, OptimizeError> {
    if let Some(map) = map {
        let item = input.read(builder, index, &map.params[0].1)?;
        let locals = map
            .params
            .iter()
            .map(|(sym, _)| *sym)
            .zip(std::iter::once(item).chain(map.captures.iter().copied()))
            .collect();
        lower_region(src, map.body, builder, locals, Destination::Virtual, None)?
            .ok_or_else(|| invalid("fused reduction map value"))
    } else {
        input.read(builder, index, element)
    }
}

pub(super) fn combine_reduction(
    src: &Decode<'_>,
    builder: &mut FuncBuilder,
    params: &[(SymbolId, Type)],
    body: TermId,
    captures: &[ValueRef],
    left: ValueRef,
    right: ValueRef,
) -> Result<ValueRef, OptimizeError> {
    let locals = params
        .iter()
        .map(|(sym, _)| *sym)
        .zip([left, right].into_iter().chain(captures.iter().copied()))
        .collect();
    lower_region(src, body, builder, locals, Destination::Virtual, None)?
        .ok_or_else(|| invalid("workgroup reducer result"))
}

pub(super) fn reduce_workgroup(
    builder: &mut FuncBuilder,
    width: u32,
    neutral: ValueRef,
    first: ValueRef,
    length: ValueRef,
    ty: &Type,
    read: impl Fn(&mut FuncBuilder, ValueRef) -> Result<ValueRef, OptimizeError>,
    combine: impl Fn(&mut FuncBuilder, ValueRef, ValueRef) -> Result<ValueRef, OptimizeError>,
) -> Result<ValueRef, OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let literal = |n| ValueRef::Const(ConstantValue::U32(n));
    let lane = invocation_value(builder, catalog().known().local_id, &uint)?;
    let arithmetic = |b: &mut FuncBuilder, op, a, c| -> Result<ValueRef, OptimizeError> {
        Ok(b.push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(op),
                operands: vec![a, c],
            },
            uint.clone(),
        )?
        .into())
    };
    let less = |b: &mut FuncBuilder, a, c| -> Result<ValueRef, OptimizeError> {
        Ok(b.push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(BinaryOperator::Less),
                operands: vec![a, c],
            },
            types::bool_type(),
        )?
        .into())
    };
    // Each lane gets a contiguous chunk so associative, noncommutative reducers
    // see their arguments in source order.
    let (start, chunk) = chunk_bounds(builder, length, lane, literal(width))?;
    let start = arithmetic(builder, BinaryOperator::Add, first, start)?;
    let end = arithmetic(builder, BinaryOperator::Add, start, chunk)?;
    let acc = builder.new_place(ty.clone());
    builder.push_void_inst(InstKind::Alloca { result: acc })?;
    store(builder, acc, neutral)?;
    index_range(builder, end, start, literal(1), |b, index| {
        let left = b.push_inst(InstKind::Load { place: acc }, ty.clone())?.into();
        let right = read(b, index)?;
        let value = combine(b, left, right)?;
        store(b, acc, value)
    })?;
    let shared = workgroup_array(builder, ty, width)?;
    let value = builder.push_inst(InstKind::Load { place: acc }, ty.clone())?;
    let lane_slot = shared.at(builder, lane, ty)?;
    store(builder, lane_slot, value.into())?;
    builder.push_void_inst(InstKind::ControlBarrier)?;
    serial_range(builder, literal(width.ilog2()), |b, step| {
        let stride = arithmetic(b, BinaryOperator::ShiftLeft, literal(1), step)?;
        let pair_width = arithmetic(b, BinaryOperator::Multiply, stride, literal(2))?;
        let position = arithmetic(b, BinaryOperator::Remainder, lane, pair_width)?;
        let active = less(b, position, literal(1))?;
        let begin = b.current_block().ok_or_else(|| invalid("workgroup reduction block"))?;
        let combine_block = b.create_block();
        let barrier = b.create_block();
        b.set_control_header(begin, ControlHeader::Selection { merge: barrier });
        b.terminate(Terminator::CondBranch {
            cond: active,
            then_target: combine_block,
            then_args: vec![],
            else_target: barrier,
            else_args: vec![],
        })?;
        b.switch_to_block(combine_block)?;
        let right_lane = arithmetic(b, BinaryOperator::Add, lane, stride)?;
        let left = shared.read(b, lane, ty)?;
        let right = shared.read(b, right_lane, ty)?;
        let value = combine(b, left, right)?;
        store(b, lane_slot, value)?;
        b.terminate(Terminator::Branch {
            target: barrier,
            args: vec![],
        })?;
        b.switch_to_block(barrier)?;
        b.push_void_inst(InstKind::ControlBarrier)?;
        Ok(())
    })?;
    shared.read(builder, literal(0), ty)
}

fn clamp_range_length(builder: &mut FuncBuilder, length: ValueRef) -> Result<ValueRef, OptimizeError> {
    if let ValueRef::Const(ConstantValue::I32(n)) = length {
        return Ok(ValueRef::Const(ConstantValue::I32(n.max(0))));
    }
    let ty = types::i32();
    if builder.func().value_ref_type(length) != ty {
        return Ok(length);
    }
    let builtin =
        catalog().lookup_by_surface_name("i32.max").ok_or_else(|| invalid("range length clamp"))?;
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::Intrinsic {
                    id: builtin.id,
                    overload_idx: 0,
                },
                operands: vec![length, ValueRef::Const(ConstantValue::I32(0))],
            },
            ty,
        )?
        .into())
}

fn integer_cast(builder: &mut FuncBuilder, value: ValueRef, ty: &Type) -> Result<ValueRef, OptimizeError> {
    let actual = builder.func().value_ref_type(value);
    if &actual == ty {
        return Ok(value);
    }
    match (value, ty) {
        (ValueRef::Const(ConstantValue::I32(n)), Type::Constructed(TypeName::UInt(32), _)) => {
            return Ok(ValueRef::Const(ConstantValue::U32(n as u32)));
        }
        (ValueRef::Const(ConstantValue::U32(n)), Type::Constructed(TypeName::Int(32), _)) => {
            return Ok(ValueRef::Const(ConstantValue::I32(n as i32)));
        }
        _ => {}
    }
    let (Type::Constructed(from, _), Type::Constructed(to, _)) = (&actual, ty) else {
        return Err(invalid("integer conversion"));
    };
    let id = catalog().conversion(to, from).ok_or_else(|| invalid("integer conversion"))?;
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::Intrinsic { id, overload_idx: 0 },
                operands: vec![value],
            },
            ty.clone(),
        )?
        .into())
}

pub(super) fn invocation_value(
    builder: &mut FuncBuilder,
    id: BuiltinId,
    ty: &Type,
) -> Result<ValueRef, OptimizeError> {
    let is_workgroup = id == catalog().known().workgroup_id;
    let intrinsic_type = if is_workgroup { types::vec(3, ty.clone()) } else { ty.clone() };
    let value = builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::Intrinsic { id, overload_idx: 0 },
                operands: vec![],
            },
            intrinsic_type,
        )?
        .into();
    if is_workgroup {
        project_field(builder, value, 0, ty)
    } else {
        Ok(value)
    }
}

pub(super) fn grid_stride(
    builder: &mut FuncBuilder,
    length: ValueRef,
    grid: Option<(u32, u32, u32)>,
    width: u32,
    emit: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let (group, groups) = workgroup_geometry(builder, grid)?;
    let width = ValueRef::Const(ConstantValue::U32(width));
    let base = scan_binary(builder, BinaryOperator::Multiply, group, width, &uint)?;
    let lane = invocation_value(builder, catalog().known().local_id, &uint)?;
    let index = scan_binary(builder, BinaryOperator::Add, base, lane, &uint)?;
    let stride = scan_binary(builder, BinaryOperator::Multiply, groups, width, &uint)?;
    index_range(builder, length, index, stride, emit)
}

pub(super) fn workgroup_geometry(
    builder: &mut FuncBuilder,
    grid: Option<(u32, u32, u32)>,
) -> Result<(ValueRef, ValueRef), OptimizeError> {
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let known = catalog().known();
    let Some((x, y, z)) = grid else {
        let group = invocation_value(builder, known.workgroup_id, &uint)?;
        let groups = invocation_value(builder, known.num_workgroups, &uint)?;
        return Ok((group, groups));
    };
    let coordinates = builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::Intrinsic {
                    id: known.workgroup_id,
                    overload_idx: 0,
                },
                operands: vec![],
            },
            types::vec(3, uint.clone()),
        )?
        .into();
    let mut group = project_field(builder, coordinates, 0, &uint)?;
    for (axis, count, stride) in [(1, y, x), (2, z, x * y)] {
        if count > 1 {
            let coordinate = project_field(builder, coordinates, axis, &uint)?;
            let stride = ValueRef::Const(ConstantValue::U32(stride));
            let offset = scan_binary(builder, BinaryOperator::Multiply, coordinate, stride, &uint)?;
            group = scan_binary(builder, BinaryOperator::Add, group, offset, &uint)?;
        }
    }
    Ok((group, ValueRef::Const(ConstantValue::U32(x * y * z))))
}

pub(super) fn serial_range(
    builder: &mut FuncBuilder,
    length: ValueRef,
    emit: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    let zero = ValueRef::Const(ConstantValue::U32(0));
    let one = ValueRef::Const(ConstantValue::U32(1));
    index_range(builder, length, zero, one, emit)
}

fn index_range(
    builder: &mut FuncBuilder,
    length: ValueRef,
    first: ValueRef,
    stride: ValueRef,
    emit: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<(), OptimizeError>,
) -> Result<(), OptimizeError> {
    if length == ValueRef::Const(ConstantValue::U32(0)) {
        return Ok(());
    }
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let header = builder.create_block();
    let body = builder.create_block();
    let continuing = builder.create_block();
    let end = builder.create_block();
    let index = builder.add_block_param(header, uint.clone()).into();
    builder.terminate(Terminator::Branch {
        target: header,
        args: vec![first],
    })?;
    builder.switch_to_block(header)?;
    builder.set_control_header(
        header,
        ControlHeader::Loop {
            merge: end,
            continue_block: continuing,
        },
    );
    let cond = builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(BinaryOperator::Less),
                operands: vec![index, length],
            },
            types::bool_type(),
        )?
        .into();
    builder.terminate(Terminator::CondBranch {
        cond,
        then_target: body,
        then_args: vec![],
        else_target: end,
        else_args: vec![],
    })?;
    builder.switch_to_block(body)?;
    emit(builder, index)?;
    builder.terminate(Terminator::Branch {
        target: continuing,
        args: vec![],
    })?;
    builder.switch_to_block(continuing)?;
    let next = builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::BinOp(BinaryOperator::Add),
                operands: vec![index, stride],
            },
            uint,
        )?
        .into();
    builder.terminate(Terminator::Branch {
        target: header,
        args: vec![next],
    })?;
    builder.switch_to_block(end)?;
    Ok(())
}
