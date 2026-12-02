//! The single SSA call convention: arguments are values, results are places.

use super::types::{FuncBody, InstKind, PlaceOrigin, Program};
use crate::error::{CompilerError, Result};
use crate::types::{Type, TypeExt, TypeName};
use crate::LookupMap;

pub(super) fn verify<Tag, Context>(program: &Program<Tag, Context>) -> Result<()> {
    let functions: LookupMap<_, _> = program.functions.iter().map(|f| (f.id, &f.body)).collect();
    for body in
        program.functions.iter().map(|f| &f.body).chain(program.entry_points.iter().map(|e| &e.body))
    {
        verify_body(body)?;
        for node in body.inner.insts.values() {
            let InstKind::Call {
                function,
                arguments,
                destination,
            } = &node.data
            else {
                continue;
            };
            let callee =
                functions.get(function).ok_or_else(|| invalid("call refers to missing function"))?;
            if node.result.is_some() {
                return Err(invalid("call cannot define a register"));
            }
            if arguments.len() != callee.params().len() {
                return Err(invalid("call argument arity mismatch"));
            }
            for (argument, (_, ty)) in arguments.iter().zip(callee.params()) {
                if body.value_ref_type(*argument) != *ty {
                    return Err(invalid("call argument type mismatch"));
                }
            }
            let actual = destination
                .map(|place| {
                    body.places
                        .get(place)
                        .map(|info| &info.elem_ty)
                        .ok_or_else(|| invalid("call destination is missing"))
                })
                .transpose()?;
            let expected = callee.destination.map(|place| callee.place_elem_ty(place));
            if actual != expected {
                return Err(invalid("call destination type mismatch"));
            }
        }
    }
    Ok(())
}

fn verify_body(body: &FuncBody) -> Result<()> {
    if let Some(place) = body.destination {
        if !body.places.get(place).is_some_and(|info| info.origin == PlaceOrigin::Destination) {
            return Err(invalid("function destination has no destination parameter"));
        }
    }
    for (place, info) in &body.places {
        if info.origin == PlaceOrigin::Destination && Some(place) != body.destination {
            return Err(invalid("orphan function destination"));
        }
    }
    for node in body.inner.insts.values() {
        if let InstKind::PlaceView { place, length } = node.data {
            let Some(storage) = body.places.get(place) else {
                return Err(invalid("local view refers to a missing place"));
            };
            let Some(result) = node.result else {
                return Err(invalid("local view has no register result"));
            };
            let ty = body.get_value_type(result);
            if storage.elem_ty.array_rank() != Some(1)
                || !storage.elem_ty.array_variant().is_some_and(crate::types::is_array_variant_composite)
                || !ty.array_variant().is_some_and(crate::types::is_array_variant_view)
                || ty.elem_type() != storage.elem_ty.elem_type()
                || !matches!(
                    body.value_ref_type(length),
                    Type::Constructed(TypeName::Int(32) | TypeName::UInt(32), _)
                )
            {
                return Err(invalid(
                    "local view disagrees with its array storage or length type",
                ));
            }
        }
        if let InstKind::Store { place, value } = node.data {
            let ty = body.places.get(place).ok_or_else(|| invalid("store destination is missing"))?;
            if ty.elem_ty != body.value_ref_type(value) {
                return Err(invalid(format!(
                    "store destination type mismatch: {:?} receives {:?}",
                    ty.elem_ty,
                    body.value_ref_type(value)
                )));
            }
        }
    }
    Ok(())
}

fn invalid(message: impl std::fmt::Display) -> CompilerError {
    CompilerError::Internal(format!("SSA destination contract: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::builder::FuncBuilder;
    use crate::ssa::types::{ConstantValue, Function, ValueRef};
    use crate::{ast::Span, types, FunctionId};

    #[test]
    fn inline_array_destinations_ignore_nonexistent_backing_regions() {
        let value_ty = types::make_array1(
            types::i32(),
            types::array_variant_composite(),
            types::Type::Constructed(crate::ast::TypeName::Size(2), vec![]),
            types::Type::Variable(999),
        );
        let mut builder = FuncBuilder::new(vec![value_ty], types::sized_array(2, types::i32()));
        builder.return_value(builder.get_param(0).into()).unwrap();
        let program = Program::bare(
            vec![Function {
                id: FunctionId::from(1),
                body: builder.finish().unwrap(),
                name: "inline_array".into(),
                span: Span::generated(),
                linkage_name: None,
            }],
            vec![],
        );
        verify(&program).unwrap();
    }

    #[test]
    fn calls_use_typed_places_and_register_arithmetic_stays_in_values() {
        let id = FunctionId::from(1);
        let mut callee = FuncBuilder::new(vec![types::i32()], types::i32());
        let parameter = callee.get_param(0).into();
        let square = callee
            .push_inst(
                InstKind::Op {
                    tag: crate::op::OpTag::BinOp(crate::op::BinaryOperator::Multiply),
                    operands: vec![parameter, parameter],
                },
                types::i32(),
            )
            .unwrap();
        callee.return_value(square.into()).unwrap();
        let mut caller = FuncBuilder::new(vec![], types::i32());
        caller
            .call(
                id,
                vec![ValueRef::Const(ConstantValue::I32(7))],
                caller.destination(),
            )
            .unwrap();
        caller.terminate(super::super::types::Terminator::Return(None)).unwrap();
        let function = |id, body| Function {
            id,
            body,
            name: "test".into(),
            span: Span::generated(),
            linkage_name: None,
        };
        let mut program = Program::bare(
            vec![
                function(id, callee.finish().unwrap()),
                function(FunctionId::from(2), caller.finish().unwrap()),
            ],
            vec![],
        );
        verify(&program).unwrap();
        let effects = super::super::storage::workgroup_call_effects(&program).unwrap();
        assert_eq!(
            effects[&id], None,
            "a result destination is function storage, not shared memory"
        );
        let body = &mut program.functions[1].body;
        assert!(
            !body
                .inner
                .insts
                .values()
                .any(|node| matches!(node.data, InstKind::Alloca { .. } | InstKind::Load { .. })),
            "a returned call writes directly into the enclosing destination"
        );
        let place = body
            .inner
            .insts
            .values()
            .find_map(|node| match node.data {
                InstKind::Call { destination, .. } => destination,
                _ => None,
            })
            .unwrap();
        body.places[place].elem_ty = types::f32();
        assert!(verify(&program).is_err());
    }
}
