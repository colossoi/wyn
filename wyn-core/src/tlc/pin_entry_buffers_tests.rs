use super::*;
use crate::ast::TypeName;
use crate::ast_type_holes;
use crate::compile_thru_frontend;
use crate::tlc::Producer;
use crate::tlc::{self, DefMeta};
use crate::types::TypeExt;
use polytype::Type;

/// Compile `src` through type-check → TLC → region-pinning and return the
/// pinned program.
fn pin(src: &str) -> tlc::stage::BuffersPinned {
    let type_checked = compile_thru_frontend(src).expect("type_check");
    let program = ast_type_holes::reject_type_holes(type_checked).expect("type holes");
    let program = tlc::lower_from_ast(program).expect("lower_from_ast");
    let program = tlc::validate_ownership(program).expect("validate_ownership");
    let program = tlc::partial_eval(program);
    let program = tlc::specialize_types(program).expect("specialize_types");
    let program = tlc::inline_unified_helpers(program);
    let program = tlc::extract_stages(program).expect("extract_stages");
    tlc::pin_entry_buffers(program).expect("pin_entry_buffers")
}

/// The buffer slot of the sole entry's `param_index`-th flattened param.
fn entry_param_buffer(program: &tlc::stage::BuffersPinned, param_index: usize) -> Type<TypeName> {
    let def = program
        .defs
        .iter()
        .find(|d| matches!(&d.meta, DefMeta::EntryPoint(_)))
        .expect("program has an entry point");
    let (_, params) = extract_lambda_params_ref(&def.body);
    let ty = &params[param_index].1;
    ty.array_buffer().expect("param is an array").clone()
}

#[test]
fn single_view_param_pins_to_binding_zero() {
    // The lone `[]f32` storage param auto-allocates `(set 0, binding 0)`,
    // so after pinning its buffer slot is `Region(0, 0)` — concrete, not a
    // variable.
    let program = pin("\n\
         entry sum_array(data: []f32) f32 =\n\
         \x20   reduce(|a: f32, b: f32| a + b, 0.0, data)\n");
    let region = entry_param_buffer(&program, 0);
    assert_eq!(
        region,
        Type::Constructed(TypeName::Buffer(wyn_host::ResourceId(0)), vec![]),
        "view param region should be pinned to its auto-allocated binding"
    );
}

#[test]
fn two_view_params_pin_to_distinct_bindings() {
    // Two storage params auto-allocate `(0,0)` and `(0,1)` in declaration
    // order; pinning records each region distinctly.
    let program = pin("\n\
         entry add(xs: []f32, ys: []f32) f32 =\n\
         \x20   reduce(|a: f32, b: f32| a + b, 0.0, xs) + reduce(|a: f32, b: f32| a + b, 0.0, ys)\n");
    assert_eq!(
        entry_param_buffer(&program, 0),
        Type::Constructed(TypeName::Buffer(wyn_host::ResourceId(0)), vec![]),
    );
    assert_eq!(
        entry_param_buffer(&program, 1),
        Type::Constructed(TypeName::Buffer(wyn_host::ResourceId(1)), vec![]),
    );
}

#[test]
fn aliased_and_nested_slices_keep_the_input_descriptor() {
    for body in [
        "let alias = xs in let copy = alias in let sliced = copy[start..7] in sliced[0]",
        "let pair = (0, xs) in let alias = pair.1 in alias[start..7][0]",
        "let first = xs[start..7] in let alias = first in alias[1..3][0]",
    ] {
        let program = pin(&format!("entry main(xs: []i32, start: i32) i32 = {body}"));
        let mut slices = 0;
        for def in program.defs.iter().filter(|def| matches!(def.meta, DefMeta::EntryPoint(_))) {
            def.body.walk(&mut |term: &Term| {
                if matches!(&term.kind, TermKind::Produce { operation: Producer::Call { func, .. }, .. }
                    if matches!(func.kind, TermKind::Var(VarRef::Builtin { id, .. })
                        if id == builtins::catalog().known().slice))
                {
                    slices += 1;
                    assert_eq!(
                        term.ty.array_buffer(),
                        Some(&buffer_tag(wyn_host::ResourceId(0))),
                        "{body}"
                    );
                }
                tlc::WalkDecision::Recurse
            });
        }
        assert!(slices > 0, "fixture must retain a slice: {body}");
    }
}
