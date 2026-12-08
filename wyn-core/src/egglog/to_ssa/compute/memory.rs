use crate::egglog::collections::fixed_collection_size;
use crate::egglog::extract::invalid;
use crate::egglog::OptimizeError;
use crate::host::{BufferLen, Expr, ScalarExpr, ScalarSource, ScalarType};
use crate::interface::publish::EntryInput;
use crate::op::{OpTag, PureViewSource};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::layout::{storage_elem_stride, storage_value_type};
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::BindingRef;

pub(super) fn bytes(count: ScalarExpr, element: &Type) -> Result<BufferLen, OptimizeError> {
    let physical = storage_value_type(element);
    let stride = storage_elem_stride(&physical)
        .ok_or_else(|| OptimizeError::Output(format!("no fixed storage stride for {physical}")))?;
    let fixed = match &count {
        ScalarExpr::U32(count) => Some(u64::from(*count)),
        ScalarExpr::I32(count) => {
            Some(u64::try_from(*count).map_err(|_| invalid("nonnegative buffer length"))?)
        }
        _ => None,
    };
    if let Some(count) = fixed {
        return Ok(BufferLen::Fixed {
            bytes: count * u64::from(stride),
        });
    }
    Ok(BufferLen::Computed {
        bytes: Expr::Multiply(
            Box::new(Expr::Scalar(count)),
            Box::new(Expr::Integer(i64::from(stride))),
        ),
    })
}

pub(in crate::egglog) fn view(
    builder: &mut FuncBuilder,
    binding: BindingRef,
    element: &Type,
    length: ValueRef,
) -> Result<ValueRef, OptimizeError> {
    Ok(builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::StorageView(PureViewSource::Storage(binding)),
                operands: vec![ValueRef::Const(ConstantValue::U32(0)), length],
            },
            types::view_array_with_size(
                &storage_value_type(element),
                match length {
                    ValueRef::Const(ConstantValue::U32(n)) => {
                        Type::Constructed(TypeName::Size(n as usize), vec![])
                    }
                    _ => Type::Constructed(TypeName::SizePlaceholder, vec![]),
                },
                types::buffer_tag(binding),
            ),
        )?
        .into())
}

pub(super) fn input_length_expr(input: &EntryInput) -> Result<ScalarExpr, OptimizeError> {
    if let Some(n) = fixed_collection_size(&input.ty) {
        return Ok(ScalarExpr::U32(
            u32::try_from(n).map_err(|_| invalid("input extent"))?,
        ));
    }
    let Some(binding) = input.storage_binding() else {
        return Err(invalid("extent input binding"));
    };
    let Some(element) = input.ty.elem_type() else {
        return Err(invalid("extent input element"));
    };
    let Some(stride) = storage_elem_stride(&storage_value_type(element)) else {
        return Err(invalid("source element stride"));
    };
    let length = ScalarExpr::BufferLength {
        source: ScalarSource::Binding {
            set: binding.set,
            binding: binding.binding,
        },
        stride,
    };
    // BufferLength has the source language's i32 length type. Iteration uses u32.
    Ok(ScalarExpr::Apply {
        op: "to-u32".into(),
        ty: ScalarType::I32,
        args: vec![length],
    })
}
