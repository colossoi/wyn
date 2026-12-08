//! A loop-carried array must remain readable until the entire next value is available.
use super::super::values::{binary, element_place, guard_if, integer_cast, read_item, serial_range, store};
use super::iteration::OutputExtent;
use super::*;
use crate::egglog::collections::fixed_collection_size;
use crate::egglog::region::Event;
use crate::op::BinaryOperator;
use crate::SymbolId;

pub(super) fn lower(
    src: &Decode<'_>,
    event: Event,
    scalars: &ScalarScope,
    params: &[(SymbolId, Type)],
    inputs: &[EntryInput],
    sizes: &LookupMap<ValueRef, (OutputExtent, ValueRef)>,
    b: &mut FuncBuilder,
    stage: &str,
    module: &mut ModuleInterface,
    next: &mut u32,
    storage: &mut Vec<StorageBindingDecl>,
) -> Result<Option<(ValueRef, OutputExtent, ValueRef)>, OptimizeError> {
    let ("ForRange", [acc, index, body]) = src.app(event.op)? else {
        return Ok(None);
    };
    let (acc, ty) = src.binder(*acc)?;
    let (index, it) = src.binder(*index)?;
    if !ty.is_array() || it != types::i32() {
        return Ok(None);
    }
    let schedule = src.schedule(*body)?;
    let Some((&last, prefix)) = schedule.events.split_last() else {
        return Ok(None);
    };
    if !matches!(src.app(schedule.result)?, ("Result",[site,slot]) if *site == last.id && src.number(*slot)? == 0)
        || !src.physical.traversals.contains_key(&last.op)
    {
        return Ok(None);
    }
    let [init, bound] = src.vector(event.args)? else {
        return Err(invalid("array loop operands"));
    };
    let init = scalars.value(src, *init, b)?;
    let bound = scalars.value(src, *bound, b)?;
    let (extent, n) = if let Some(size) = sizes.get(&init) {
        size.clone()
    } else {
        let n = fixed_collection_size(&ty)
            .or_else(|| fixed_collection_size(&b.func().value_ref_type(init)))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| invalid("array loop initial extent"))?;
        (
            OutputExtent::exact(ScalarExpr::U32(n)),
            ValueRef::Const(ConstantValue::U32(n)),
        )
    };
    let element = ty.elem_type().ok_or_else(|| invalid("array loop element"))?;
    let mut reserve = || -> Result<BindingRef, OptimizeError> {
        let binding = BindingRef::new(AUTO_STORAGE_SET, *next);
        *next = next.checked_add(1).ok_or_else(|| invalid("array loop scratch binding"))?;
        storage.push(StorageBindingDecl {
            binding,
            role: StorageRole::Intermediate,
            elem_ty: storage_value_type(element),
            host: StorageHost {
                initial_contents: InitialContents::Zeroed,
                logical_resource: format!("{stage}_intermediate_{}", binding.binding),
                length: bytes(allocation_count(extent.capacity.clone()), element)?,
            },
        });
        Ok(binding)
    };
    let carry = view(b, reserve()?, element, n)?;
    let scratch = reserve()?;
    let copy = |b: &mut FuncBuilder, from| {
        serial_range(b, n, |b, i| {
            let item = read_item(b, from, i, element)?;
            let p = element_place(b, carry, i)?;
            store(b, p, item)
        })
    };
    copy(b, init)?;
    let positive = binary(
        b,
        BinaryOperator::Greater,
        bound,
        ValueRef::Const(ConstantValue::I32(0)),
        &types::bool_type(),
    )?;
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    guard_if(b, positive, |b| {
        let rounds = integer_cast(b, bound, &uint)?;
        serial_range(b, rounds, |b, i| {
            let mut scope = scalars.clone();
            scope.locals.insert(acc, carry);
            scope.locals.insert(index, integer_cast(b, i, &it)?);
            for &ev in prefix {
                let v = scope.event(src, ev, b)?;
                scope.results.insert(event_number(src.dag, ev.id)?, v);
            }
            let target = Target {
                ty: ty.clone(),
                destination: Destination::Buffer(scratch),
                aliases: None,
            };
            let mut sizes = sizes.clone();
            sizes.insert(carry, (extent.clone(), n));
            let (results, bindings) = emit(
                src,
                last.op,
                params,
                inputs,
                &scope,
                &sizes,
                b,
                &[target],
                stage,
                module,
                next,
            )?;
            let [(out, _)] = results.as_slice() else {
                return Err(invalid("array loop publication"));
            };
            if out.live != extent.live || out.capacity != extent.capacity {
                return Err(OptimizeError::Unsupported("variable-extent array carry"));
            }
            storage.extend(bindings);
            let from = view(b, scratch, element, n)?;
            copy(b, from)
        })
    })?;
    Ok(Some((carry, extent, n)))
}
