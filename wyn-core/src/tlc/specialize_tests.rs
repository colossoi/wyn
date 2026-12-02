#![cfg(test)]

use super::specialize_intrinsic;
use super::VarRef;
use crate::ast::TypeName;
use crate::builtins;
use crate::builtins::by_id;
use crate::tlc::context::RewriteGlobal;
use crate::tlc::data::PolymorphicDefinition;
use crate::tlc::test_support::TestBuilder;
use crate::tlc::Producer;
use crate::tlc::{Def, DefMeta, Program, Term, TermKind};
use crate::types;
use crate::LookupSet;
use polytype::Type;
use wyn_base::IdSource;

#[test]
fn test_specialize_sign_f32() {
    let mut b = TestBuilder::new();
    let f32_ty = Type::Constructed(TypeName::Float(32), vec![]);

    let x_sym = b.sym("x");
    let test_sym = b.sym("test");

    // Build sign(x) where x: f32. Catalog calls reach `specialize` as
    // `VarRef::Builtin`; `VarRef::Symbol` denotes a user binding that may
    // shadow a catalog name.
    let x_var = Term {
        id: b.next_id(),
        ty: f32_ty.clone(),
        span: b.span(),
        kind: TermKind::Var(VarRef::Symbol(x_sym)),
    };

    let sign_id = builtins::catalog().known().sign;
    let sign_var = Term {
        id: b.next_id(),
        ty: Type::Constructed(TypeName::Arrow, vec![f32_ty.clone(), f32_ty.clone()]),
        span: b.span(),
        kind: TermKind::Var(VarRef::Builtin {
            id: sign_id,
            overload_idx: 0,
        }),
    };

    let sign_call = {
        let destination = b.ids.destinations.alloc((f32_ty.clone()).clone());
        Term {
            id: b.next_id(),
            ty: f32_ty.clone(),
            span: b.span(),
            kind: TermKind::Produce {
                destination,
                operation: Producer::Call {
                    func: Box::new(sign_var),
                    args: vec![x_var],
                },
            },
        }
    };

    let (symbols, term_ids) = b.finish();

    let mut program: crate::tlc::stage::BuffersPinned = Program::from_parts(
        vec![Def {
            data: PolymorphicDefinition { scheme: None },
            name: test_sym,
            package: None,
            ty: f32_ty.clone(),
            body: sign_call,
            meta: DefMeta::Function,
            arity: 0,
            param_diets: vec![],
            return_diet: types::Diet::observing(),
        }],
        symbols,
        term_ids,
        RewriteGlobal {
            known_defs: LookupSet::new(),
            auto_storage_binding_ids: IdSource::new(),
        },
    );

    specialize_intrinsic(&mut program.defs[0].body, &mut program.term_ids);

    // Check that sign became f32.sign
    match &program.defs[0].body.kind {
        TermKind::Produce {
            operation: Producer::Call { func, .. },
            ..
        } => {
            let name = match &func.kind {
                TermKind::Var(VarRef::Symbol(sym)) => {
                    program.symbols.get(*sym).expect("BUG: symbol not in table").clone()
                }
                TermKind::Var(VarRef::Builtin { id, .. }) => by_id(*id).raw.surface_name.to_string(),
                _ => panic!("Expected Var, got {:?}", func.kind),
            };
            assert_eq!(name, "f32.sign");
        }
        _ => panic!("Expected App"),
    }
}

#[test]
fn test_specialize_min_i32() {
    let mut b = TestBuilder::new();
    let i32_ty = Type::Constructed(TypeName::Int(32), vec![]);

    let a_sym = b.sym("a");
    let b_sym = b.sym("b");
    let test_sym = b.sym("test");

    // Build: min(a, b) where a, b: i32. Catalog refs arrive as
    // `VarRef::Builtin` post-NameResolution.
    let a_var = Term {
        id: b.next_id(),
        ty: i32_ty.clone(),
        span: b.span(),
        kind: TermKind::Var(VarRef::Symbol(a_sym)),
    };

    let b_var = Term {
        id: b.next_id(),
        ty: i32_ty.clone(),
        span: b.span(),
        kind: TermKind::Var(VarRef::Symbol(b_sym)),
    };

    let partial_ty = Type::Constructed(TypeName::Arrow, vec![i32_ty.clone(), i32_ty.clone()]);
    let func_ty = Type::Constructed(TypeName::Arrow, vec![i32_ty.clone(), partial_ty.clone()]);

    let min_id = builtins::catalog().known().min;
    let min_var = Term {
        id: b.next_id(),
        ty: func_ty,
        span: b.span(),
        kind: TermKind::Var(VarRef::Builtin {
            id: min_id,
            overload_idx: 0,
        }),
    };

    let min_a_b = {
        let destination = b.ids.destinations.alloc((i32_ty.clone()).clone());
        Term {
            id: b.next_id(),
            ty: i32_ty.clone(),
            span: b.span(),
            kind: TermKind::Produce {
                destination,
                operation: Producer::Call {
                    func: Box::new(min_var),
                    args: vec![a_var, b_var],
                },
            },
        }
    };

    let (symbols, term_ids) = b.finish();

    let mut program: crate::tlc::stage::BuffersPinned = Program::from_parts(
        vec![Def {
            data: PolymorphicDefinition { scheme: None },
            name: test_sym,
            package: None,
            ty: i32_ty.clone(),
            body: min_a_b,
            meta: DefMeta::Function,
            arity: 0,
            param_diets: vec![],
            return_diet: types::Diet::observing(),
        }],
        symbols,
        term_ids,
        RewriteGlobal {
            known_defs: LookupSet::new(),
            auto_storage_binding_ids: IdSource::new(),
        },
    );

    specialize_intrinsic(&mut program.defs[0].body, &mut program.term_ids);

    // Check that min became i32.min in the application
    match &program.defs[0].body.kind {
        TermKind::Produce {
            operation: Producer::Call { func, args },
            ..
        } => {
            let name = match &func.kind {
                TermKind::Var(VarRef::Symbol(sym)) => {
                    program.symbols.get(*sym).expect("BUG: symbol not in table").clone()
                }
                TermKind::Var(VarRef::Builtin { id, .. }) => by_id(*id).raw.surface_name.to_string(),
                _ => panic!("Expected Var, got {:?}", func.kind),
            };
            assert_eq!(name, "i32.min");
            assert_eq!(args.len(), 2, "Expected 2 args in flattened App");
        }
        _ => panic!("Expected App"),
    }
}
