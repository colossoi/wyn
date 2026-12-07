//! Emit masked traversals and their selected prefix and output destination.
use super::{
    callback_body, in_bounds, index_range, integer_cast, invocation_value, lower_region, project_field,
    scan_binary, scan_survivors, store, view, ArrayPlace, Destination, Output, Values,
};
use crate::builtins::catalog;
use crate::egglog::extract::{invalid, Decode};
use crate::egglog::OptimizeError;
use crate::op::{BinaryOperator, OpTag};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeName};
use egglog_engine::TermId;

pub(in crate::egglog) fn apply(
    src: &Decode<'_>,
    builder: &mut FuncBuilder,
    f: TermId,
    args: &[ValueRef],
) -> Result<ValueRef, OptimizeError> {
    apply_to(src, builder, f, args, Destination::Virtual)?
        .ok_or_else(|| invalid("masked lane result"))
}

pub(in crate::egglog) fn apply_to(
    src: &Decode<'_>,
    builder: &mut FuncBuilder,
    f: TermId,
    args: &[ValueRef],
    destination: Destination,
) -> Result<Option<ValueRef>, OptimizeError> {
    let (params, body) = callback_body(src, f)?;
    if params.len() != args.len() {
        return Err(invalid("masked lane callback arity"));
    }
    let locals = params.into_iter().map(|(sym, _)| sym).zip(args.iter().copied()).collect();
    lower_region(src, body, builder, locals, destination, None)
}

pub(in crate::egglog) fn lane(
    src: &Decode<'_>,
    b: &mut FuncBuilder,
    expr: TermId,
    item: ValueRef,
) -> Result<ValueRef, OptimizeError> {
    match src.app(expr)? {
        ("LaneItem", []) => Ok(item),
        ("LaneMap", [f, input]) => {
            let input = lane(src, b, *input, item)?;
            apply(src, b, *f, &[input])
        }
        _ => Err(invalid("masked lane expression")),
    }
}

fn pair(
    builder: &mut FuncBuilder,
    ty: &Type,
    first: ValueRef,
    second: ValueRef,
) -> Result<ValueRef, OptimizeError> {
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::Tuple,
                operands: vec![first, second],
            },
            ty.clone(),
        )?
        .into())
}

impl Values<'_, '_> {
    pub(super) fn masked_lanes(
        &mut self,
        plan: TermId,
        width: u32,
    ) -> Result<(TermId, Output), OptimizeError> {
        let src = self.src;
        let ("MaskedLanes", [id, source, predicate, prefix, writer]) = src.app(plan)? else {
            return Err(invalid("masked lane traversal"));
        };
        let ("Param", [_, ty]) = src.app(*source)? else {
            return Err(invalid("masked lane source"));
        };
        let element =
            crate::egglog::collections::collection_element(types::strip_existentials(&src.ty(*ty)?))
                .ok_or_else(|| invalid("masked lane element"))?;
        let input = self.array_place(*source)?;
        let len = input.length(self.builder)?;
        let binding = *self
            .arrays
            .as_ref()
            .and_then(|a| a.outputs.get(id))
            .ok_or_else(|| invalid("masked output binding"))?;
        let uint = Type::Constructed(TypeName::UInt(32), vec![]);
        let zero = ValueRef::Const(ConstantValue::U32(0));
        let one = ValueRef::Const(ConstantValue::U32(1));
        let prefix = match src.app(*prefix)? {
            ("CountOnly", []) => None,
            ("CountAndPrefix", [combine, seed, mapped]) => {
                let (params, _) = callback_body(src, *combine)?;
                let [(_, ty), _] = params.as_slice() else {
                    return Err(invalid("masked prefix combiner"));
                };
                Some((*combine, self.value(*seed)?, *mapped, ty.clone()))
            }
            _ => return Err(invalid("masked prefix")),
        };
        let state = match &prefix {
            Some((_, _, _, ty)) => types::tuple(vec![uint.clone(), ty.clone()]),
            None => uint.clone(),
        };
        let identity = match &prefix {
            Some((_, neutral, _, _)) => pair(self.builder, &state, zero, *neutral)?,
            None => zero,
        };
        let (kind, args) = src.app(*writer)?;
        let (output, capacity, output_type) = match (kind, args) {
            ("WriteDense", [_, ty]) => {
                let output_type = src.ty(*ty)?;
                (view(self.builder, binding, &output_type, len)?, len, output_type)
            }
            ("WriteIndexed", [dest, n, _, _, _, ty]) => {
                let capacity = ValueRef::Const(ConstantValue::U32(src.u32(*n)?));
                let output_type = src.ty(*ty)?;
                let initial = self.array_place(*dest)?;
                let output = view(self.builder, binding, &output_type, capacity)?;
                let lane = invocation_value(self.builder, catalog().known().local_id, &uint)?;
                index_range(
                    self.builder,
                    capacity,
                    lane,
                    ValueRef::Const(ConstantValue::U32(width)),
                    |b, i| {
                        let value = initial.read(b, i, &output_type)?;
                        let place = ArrayPlace::Value(output).at(b, i, &output_type)?;
                        store(b, place, value)
                    },
                )?;
                self.builder.push_void_inst(InstKind::StorageBarrier)?;
                (output, capacity, output_type)
            }
            _ => return Err(invalid("masked lane writer")),
        };
        let count = scan_survivors(
            self.builder,
            width,
            input,
            len,
            &element,
            &state,
            identity,
            |b, value| apply(src, b, *predicate, &[value]),
            |b, value| match &prefix {
                Some((_, _, mapped, _)) => {
                    let value = lane(src, b, *mapped, value)?;
                    pair(b, &state, one, value)
                }
                None => Ok(one),
            },
            |b, left, right| match &prefix {
                Some((combine, _, _, ty)) => {
                    let a = project_field(b, left, 0, &uint)?;
                    let c = project_field(b, right, 0, &uint)?;
                    let count = scan_binary(b, BinaryOperator::Add, a, c, &uint)?;
                    let a = project_field(b, left, 1, ty)?;
                    let c = project_field(b, right, 1, ty)?;
                    let value = apply(src, b, *combine, &[a, c])?;
                    pair(b, &state, count, value)
                }
                None => scan_binary(b, BinaryOperator::Add, left, right, &uint),
            },
            |b, input, inclusive| {
                let (index, value) = match &prefix {
                    Some((_, _, _, ty)) => (
                        project_field(b, inclusive, 0, &uint)?,
                        project_field(b, inclusive, 1, ty)?,
                    ),
                    None => (inclusive, input),
                };
                match (kind, args) {
                    ("WriteDense", [expr, _]) => {
                        let value = lane(src, b, *expr, value)?;
                        let index = scan_binary(b, BinaryOperator::Subtract, index, one, &uint)?;
                        let place = ArrayPlace::Value(output).at(b, index, &output_type)?;
                        store(b, place, value)
                    }
                    ("WriteIndexed", [_, _, f, a, c, _]) => {
                        let a = lane(src, b, *a, value)?;
                        let c = lane(src, b, *c, value)?;
                        let item = apply(src, b, *f, &[a, c])?;
                        let index = project_field(b, item, 0, &types::i32())?;
                        let index = integer_cast(b, index, &uint)?;
                        let value = project_field(b, item, 1, &output_type)?;
                        in_bounds(b, index, capacity, |b| {
                            let place = ArrayPlace::Value(output).at(b, index, &output_type)?;
                            store(b, place, value)
                        })
                    }
                    _ => Err(invalid("masked lane writer")),
                }
            },
        )?;
        let output = if kind == "WriteDense" {
            let count =
                if prefix.is_some() { project_field(self.builder, count, 0, &uint)? } else { count };
            view(self.builder, binding, &output_type, count)?
        } else {
            output
        };
        Ok((*id, Output::Value(output)))
    }
}
