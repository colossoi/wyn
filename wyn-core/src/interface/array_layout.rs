//! Physical storage and host dimension sources for a rectangular compute input.
use crate::host::{ScalarExpr, ScalarSource, ScalarType};
use crate::types::{self, Type, TypeExt};
use crate::BindingRef;
pub(crate) fn rectangular_axes(ty: &Type) -> (Vec<&Type>, &Type) {
    let mut axes = Vec::new();
    let mut ty = types::strip_existentials(ty);
    while let Some(tensor) = ty.as_tensor().filter(|_| ty.is_array()) {
        axes.extend(tensor.dims);
        ty = tensor.elem;
    }
    (axes, ty)
}

pub(crate) fn buffer_length(binding: BindingRef, stride: u32) -> ScalarExpr {
    let length = ScalarExpr::BufferLength {
        source: ScalarSource::Binding {
            set: binding.set,
            binding: binding.binding,
        },
        stride,
    };
    // BufferLength has the source language's i32 length type. Iteration uses u32.
    ScalarExpr::Apply {
        op: "to-u32".into(),
        ty: ScalarType::I32,
        args: vec![length],
    }
}
