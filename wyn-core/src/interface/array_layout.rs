//! Physical storage and host dimension sources for a rectangular compute input.
use crate::host::{ScalarExpr, ScalarSource, ScalarType};
use crate::BindingRef;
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
