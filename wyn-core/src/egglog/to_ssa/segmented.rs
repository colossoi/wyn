//! A segmented flatmap packs callback rows into a bounded arena. Each input
//! publishes its own (start, used) descriptor and side result.
use super::{
    array_length, callback_body, collection_element, emit_region, guard_if, integer_cast, invalid,
    project_field, scan_binary, serial_range, store, ArrayPlace, CollectiveTarget, Destination,
    OptimizeError, Output, Values,
};
use crate::egglog::collections::fixed_collection_size;
use crate::egglog::destinations::StoragePlacement;
use crate::host::ScalarExpr;
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeName};
use egglog_engine::TermId;

impl Values<'_, '_> {
    pub(super) fn segmented_flatmap(
        &mut self,
        callback: TermId,
        arena: TermId,
        input: TermId,
        captures: &[TermId],
        result: Type,
        to: Destination,
    ) -> Result<Output, OptimizeError> {
        let src = self.src;
        let Type::Constructed(TypeName::Tuple(2), fields) = types::strip_existentials(&result) else {
            return Err(invalid("segmented storage and descriptors"));
        };
        let (params, body) = callback_body(src, callback)?;
        if params.len() != 1 + captures.len() {
            return Err(invalid("flatmap callback arity"));
        }
        let captures = captures.iter().map(|&term| self.value(term)).collect::<Result<Vec<_>, _>>()?;
        let original = self.value(arena)?;
        let source = self.value(input)?;
        let capacity = array_length(self.builder, original)?;
        let lanes = array_length(self.builder, source)?;
        let elements = collection_element(&fields[0]).ok_or_else(|| invalid("segmented arena element"))?;
        let record = collection_element(&fields[1]).ok_or_else(|| invalid("segmented descriptor row"))?;
        let scratch = match src.app(arena)? {
            ("Result", [site, field]) => match self.results.get(&(*site, src.usize(*field)?)) {
                Some(Output::Scratch(place)) => Some(*place),
                _ => None,
            },
            _ => None,
        };
        let data = if let Some(place) = scratch {
            CollectiveTarget::Array(place, Output::Scratch(place))
        } else {
            let target = self.component_target(&fields[0], src.collection_capacity(arena), capacity)?;
            serial_range(self.builder, capacity, |b, i| {
                let old = ArrayPlace::Value(original).read(b, i, &elements)?;
                target.store(b, i, &elements, old)
            })?;
            target
        };
        let records = self.component_target(&fields[1], src.collection_capacity(input), lanes)?;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let zero = ValueRef::Const(ConstantValue::U32(0));
        let cursor = self.builder.new_place(uint.clone());
        self.builder.push_void_inst(InstKind::Alloca { result: cursor })?;
        store(self.builder, cursor, zero)?;
        serial_range(self.builder, lanes, |b, index| {
            let item = ArrayPlace::Value(source).read(b, index, &params[0].1)?;
            let locals = params
                .iter()
                .map(|(symbol, _)| *symbol)
                .zip(std::iter::once(item).chain(captures.iter().copied()))
                .collect();
            let pair = emit_region(
                src,
                body,
                b,
                locals,
                Destination::Virtual,
                None,
                self.arrays.as_deref_mut(),
                src.callback_storage(self.placement)?,
                Default::default(),
                Default::default(),
            )?
            .ok_or_else(|| invalid("flatmap callback result"))?;
            let Type::Constructed(TypeName::Tuple(2), fields) = b.func().value_ref_type(pair) else {
                return Err(invalid("flatmap callback row and side result"));
            };
            let row = project_field(b, pair, 0, &fields[0])?;
            let side = project_field(b, pair, 1, &fields[1])?;
            let length = array_length(b, row)?;
            let start = b.push_inst(InstKind::Load { place: cursor }, uint.clone())?.into();
            // Testing the remaining space before adding also prevents wraparound.
            let remaining = scan_binary(b, BinaryOperator::Subtract, capacity, start, &uint)?;
            let fits = scan_binary(
                b,
                BinaryOperator::LessEqual,
                length,
                remaining,
                &types::bool_type(),
            )?;
            guard_if(b, fits, |b| {
                let end = scan_binary(b, BinaryOperator::Add, start, length, &uint)?;
                store(b, cursor, end)?;
                serial_range(b, length, |b, offset| {
                    let at = scan_binary(b, BinaryOperator::Add, start, offset, &uint)?;
                    let value = ArrayPlace::Value(row).read(b, offset, &elements)?;
                    data.store(b, at, &elements, value)
                })
            })?;
            let start = integer_cast(b, start, &types::i32())?;
            let start = b
                .push_inst(
                    InstKind::select(ValueRef::Const(ConstantValue::I32(-1)), start, fits),
                    types::i32(),
                )?
                .into();
            let used = b.push_inst(InstKind::select(zero, length, fits), uint.clone())?.into();
            let used = integer_cast(b, used, &types::i32())?;
            let handle = tuple(b, start, used)?;
            let value = tuple(b, handle, side)?;
            records.store(b, index, &record, value)
        })?;
        let data = data.finish(self.builder)?.value(self.builder)?;
        let records = records.finish(self.builder)?.value(self.builder)?;
        Output::Value(tuple(self.builder, data, records)?).deliver(to, self.builder)
    }

    pub(super) fn component_target(
        &mut self,
        ty: &Type,
        extent: Option<TermId>,
        length: ValueRef,
    ) -> Result<CollectiveTarget, OptimizeError> {
        if let Some(fields) = types::as_soa_tuple(ty) {
            let children = fields
                .iter()
                .map(|field| self.component_target(field, extent, length))
                .collect::<Result<_, _>>()?;
            return Ok(CollectiveTarget::Product(children, None));
        }
        let element = collection_element(ty).ok_or_else(|| invalid("segmented storage element"))?;
        let fixed = fixed_collection_size(ty);
        if self.placement != StoragePlacement::Scratch {
            let size = fixed.ok_or_else(|| invalid("private segmented array capacity"))?;
            let capacity = u32::try_from(size).map_err(|_| invalid("segmented capacity"))?;
            return CollectiveTarget::local(self.builder, capacity, length, &element);
        }
        let arrays = self.arrays.as_deref_mut().ok_or_else(|| invalid("segmented storage bindings"))?;
        let capacity = if let Some(n) = fixed {
            ScalarExpr::U32(u32::try_from(n).map_err(|_| invalid("segmented capacity"))?)
        } else {
            let extent = extent.ok_or_else(|| invalid("collection component capacity"))?;
            arrays
                .extent_in_scope(self.src, extent, &self.extents)?
                .ok_or_else(|| invalid("segmented host capacity"))?
        };
        let view = arrays.scratch_view(self.builder, &element, length, capacity)?;
        Ok(CollectiveTarget::Array(
            ArrayPlace::Value(view),
            Output::Value(view),
        ))
    }
}

fn tuple(b: &mut FuncBuilder, first: ValueRef, second: ValueRef) -> Result<ValueRef, OptimizeError> {
    let ty = types::tuple(vec![
        b.func().value_ref_type(first),
        b.func().value_ref_type(second),
    ]);
    Ok(b.push_inst(
        InstKind::Op {
            tag: OpTag::Tuple,
            operands: vec![first, second],
        },
        ty,
    )?
    .into())
}
