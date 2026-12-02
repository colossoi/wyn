//! Tests for closure conversion and its verifier.

use super::*;
use crate::ast::{Span, TypeName};
use crate::tlc;
use crate::tlc::Producer;
use crate::tlc::{
    data::{Empty, ExplicitCapturesPayload, ExplicitClosurePayload},
    Def, DefMeta, Lambda, Payload, Program, SoacBody, SoacOp, Term, TermIdSource, TermKind,
};
use crate::types;
use crate::SymbolId;
use crate::SymbolTable;
use polytype::Type;
use wyn_base::IdSource;

fn input_ae(boxed: Box<Term<Empty, Empty>>) -> tlc::ArrayExpr<Empty, Empty> {
    use crate::tlc::{ArrayExpr, TermKind};
    let t = *boxed;
    match t.kind {
        TermKind::Var(vr) => ArrayExpr::Var(vr, t.ty),
        TermKind::Produce {
            operation: Producer::Array(ae),
            ..
        } => ae,
        other => panic!("test SOAC input must be a variable or array expr, got {other:?}"),
    }
}

fn span() -> Span {
    Span::generated()
}

fn unit_ty() -> Type<TypeName> {
    Type::Constructed(TypeName::Unit, vec![])
}

fn empty_program() -> tlc::stage::SoacsAnfNormalized {
    Program::from_parts(
        vec![],
        SymbolTable::new(),
        TermIdSource::new(),
        tlc::context::RewriteGlobal {
            known_defs: Default::default(),
            auto_storage_binding_ids: IdSource::new(),
        },
    )
}

fn empty_converted_program() -> Defunctionalized {
    Program::from_parts(
        vec![],
        SymbolTable::new(),
        TermIdSource::new(),
        tlc::context::PostClosureGlobal {
            auto_storage_binding_ids: IdSource::new(),
        },
    )
}

fn term(
    program: &mut tlc::stage::SoacsAnfNormalized,
    kind: TermKind<Empty, Empty>,
    ty: Type<TypeName>,
) -> Term<Empty, Empty> {
    Term {
        id: program.next_term_id(),
        ty,
        span: span(),
        kind,
    }
}

fn converted_term(
    program: &mut Defunctionalized,
    kind: TermKind<ExplicitClosurePayload, ExplicitCapturesPayload>,
    ty: Type<TypeName>,
) -> Term<ExplicitClosurePayload, ExplicitCapturesPayload> {
    Term {
        id: program.next_term_id(),
        ty,
        span: span(),
        kind,
    }
}

fn term_with_ids<C: Payload, S: Payload>(
    ids: &mut TermIdSource,
    kind: TermKind<C, S>,
    ty: Type<TypeName>,
) -> Term<C, S> {
    Term {
        id: ids.next_id(),
        ty,
        span: span(),
        kind,
    }
}

#[test]
fn empty_program_passes_verifier() {
    let program = empty_converted_program();
    assert!(verify_closure_converted(&program).is_ok());
}

#[test]
fn def_with_simple_body_passes_verifier() {
    let mut program = empty_converted_program();
    let sym = program.symbols.alloc("f".to_string());
    let body = converted_term(&mut program, TermKind::IntLit("0".into()), unit_ty());
    program.defs.push(Def {
        data: (),
        name: sym,
        package: None,
        ty: unit_ty(),
        body,
        meta: DefMeta::Function,
        arity: 0,
        param_diets: vec![],
        return_diet: types::Diet::observing(),
    });
    assert!(verify_closure_converted(&program).is_ok());
}

#[test]
fn unlifted_lambda_in_body_fails_verifier() {
    let mut program = empty_converted_program();
    let sym = program.symbols.alloc("f".to_string());
    let nested_body = converted_term(&mut program, TermKind::IntLit("0".into()), unit_ty());
    let destination = program.term_ids.destinations.alloc(unit_ty());
    let nested_lam = converted_term(
        &mut program,
        TermKind::Lambda(Lambda {
            params: vec![],
            body: Box::new(nested_body),
            destination,
        }),
        unit_ty(),
    );
    let let_body = converted_term(&mut program, TermKind::IntLit("0".into()), unit_ty());
    let name = program.symbols.alloc("x".to_string());
    let body = converted_term(
        &mut program,
        TermKind::Let {
            name,
            name_ty: unit_ty(),
            rhs: Box::new(nested_lam),
            body: Box::new(let_body),
        },
        unit_ty(),
    );
    program.defs.push(Def {
        data: (),
        name: sym,
        package: None,
        ty: unit_ty(),
        body,
        meta: DefMeta::Function,
        arity: 0,
        param_diets: vec![],
        return_diet: types::Diet::observing(),
    });
    let err = verify_closure_converted(&program).unwrap_err();
    assert!(matches!(err, ClosureConvertError::UnliftedLambda { .. }));
}

#[test]
fn append_capture_params_extends_param_list() {
    let mut symbols = SymbolTable::new();
    let mut ids = tlc::TermIdSource::new();

    let x = symbols.alloc("x".into());
    let cap_a = symbols.alloc("a".into());
    let cap_b = symbols.alloc("b".into());

    let inner_body = term_with_ids(&mut ids, TermKind::Var(VarRef::Symbol(x)), unit_ty());
    let lam_ty = Type::Constructed(TypeName::Arrow, vec![unit_ty(), unit_ty()]);
    let destination = ids.destinations.alloc(unit_ty());
    let lam = Term {
        id: ids.next_id(),
        ty: lam_ty,
        span: span(),
        kind: TermKind::Lambda(Lambda {
            params: vec![(x, unit_ty())],
            body: Box::new(inner_body),
            destination,
        }),
    };

    let captures: Vec<(SymbolId, Type<TypeName>)> = vec![(cap_a, unit_ty()), (cap_b, unit_ty())];

    let out = append_capture_params(lam, &captures, span(), &mut ids);

    let TermKind::Lambda(Lambda { params, body, .. }) = out.kind else {
        panic!("expected Lambda result");
    };
    assert_eq!(
        params,
        vec![(x, unit_ty()), (cap_a, unit_ty()), (cap_b, unit_ty())]
    );
    assert!(matches!(body.kind, TermKind::Var(VarRef::Symbol(s)) if s == x));
}

#[test]
fn param_spine_lambdas_are_skipped() {
    let mut program = empty_converted_program();
    let sym = program.symbols.alloc("f".to_string());
    let p = program.symbols.alloc("p".to_string());
    let inner = converted_term(&mut program, TermKind::Var(VarRef::Symbol(p)), unit_ty());
    let destination = program.term_ids.destinations.alloc(unit_ty());
    let body = converted_term(
        &mut program,
        TermKind::Lambda(Lambda {
            params: vec![(p, unit_ty())],
            body: Box::new(inner),
            destination,
        }),
        unit_ty(),
    );
    program.defs.push(Def {
        data: (),
        name: sym,
        package: None,
        ty: unit_ty(),
        body,
        meta: DefMeta::Function,
        arity: 1,
        param_diets: vec![],
        return_diet: types::Diet::observing(),
    });
    assert!(verify_closure_converted(&program).is_ok());
}

#[test]
fn unlifted_scatter_envelope_fails_verifier() {
    let mut program = empty_converted_program();
    let sym = program.symbols.alloc("f".to_string());
    let dest = program.symbols.alloc("dest".to_string());
    let scatter_body = converted_term(&mut program, TermKind::UnitLit, unit_ty());
    let input_destination = converted_term(&mut program, TermKind::Var(VarRef::Symbol(dest)), unit_ty());
    let destination = program.term_ids.destinations.alloc(unit_ty());
    let scatter = {
        let operation = Producer::Soac(SoacOp::Scatter {
            dest: Box::new(input_destination),
            lam: SoacBody {
                lam: Lambda {
                    params: vec![],
                    body: Box::new(scatter_body),
                    destination,
                },
                data: tlc::data::ExplicitCaptures { captures: vec![] },
            },
            inputs: vec![],
        });
        Term::produce(&mut program.term_ids, unit_ty(), Span::generated(), operation)
    };
    program.defs.push(Def {
        data: (),
        name: sym,
        package: None,
        ty: unit_ty(),
        body: scatter,
        meta: DefMeta::Function,
        arity: 0,
        param_diets: vec![],
        return_diet: types::Diet::observing(),
    });

    let err = verify_closure_converted(&program).unwrap_err();
    assert!(matches!(err, ClosureConvertError::SoacLambdaNotLifted { .. }));
}

#[test]
fn scatter_envelope_params_count_as_bound_symbols() {
    let mut symbols = SymbolTable::new();
    let mut ids = tlc::TermIdSource::new();
    let dest = symbols.alloc("dest".to_string());
    let param = symbols.alloc("p".to_string());
    let scatter = {
        let destination = ids.destinations.alloc((unit_ty()).clone());
        Term {
            id: ids.next_id(),
            ty: unit_ty(),
            span: span(),
            kind: TermKind::Produce {
                destination,
                operation: Producer::Soac(SoacOp::Scatter {
                    dest: Box::new(term_with_ids(
                        &mut ids,
                        TermKind::Var(VarRef::Symbol(dest)),
                        unit_ty(),
                    )),
                    lam: SoacBody {
                        lam: Lambda {
                            params: vec![(param, unit_ty())],
                            body: Box::new(term_with_ids(
                                &mut ids,
                                TermKind::<ExplicitClosurePayload, ExplicitCapturesPayload>::Var(
                                    VarRef::Symbol(param),
                                ),
                                unit_ty(),
                            )),
                            destination: ids.destinations.alloc(unit_ty()),
                        },
                        data: tlc::data::ExplicitCaptures { captures: vec![] },
                    },
                    inputs: vec![],
                }),
            },
        }
    };

    let (values, _) = Dataflow::build(&scatter);
    let free = values.free_variables::<ExplicitClosurePayload, ExplicitCapturesPayload>(|_| false);
    assert!(
        free.iter()
            .any(|term| matches!(term.kind, TermKind::Var(VarRef::Symbol(symbol)) if symbol == dest)),
        "destination must be captured"
    );
    assert!(
        !free
            .iter()
            .any(|term| matches!(&term.kind, TermKind::Var(VarRef::Symbol(symbol)) if *symbol == param)),
        "scatter envelope param should be treated like other SOAC lambda params"
    );
}

// --- Eta-reduction of SOAC operators -----------------------------------

/// `a -> a -> a`, the type of a binary SOAC operator over `elem`.
fn binop_ty(elem: &Type<TypeName>) -> Type<TypeName> {
    Type::Constructed(
        TypeName::Arrow,
        vec![
            elem.clone(),
            Type::Constructed(TypeName::Arrow, vec![elem.clone(), elem.clone()]),
        ],
    )
}

/// Build `main(arr) = reduce(<op>, (), arr)` plus a top-level binary
/// function `g`, run closure conversion, and return the converted program
/// alongside `g` and `main`'s symbols. `op_args` chooses how the operator
/// envelope forwards its parameters to `g` (in order → eta-reducible).
fn reduce_with_operator(
    op_args: impl Fn(SymbolId, SymbolId) -> [SymbolId; 2],
) -> (Defunctionalized, SymbolId, SymbolId) {
    let mut program = empty_program();
    let elem = unit_ty();
    let op_ty = binop_ty(&elem);

    let g = program.symbols.alloc("g".to_string());
    let ga = program.symbols.alloc("ga".to_string());
    let gb = program.symbols.alloc("gb".to_string());
    let g_lambda_body = term(&mut program, TermKind::Var(VarRef::Symbol(ga)), elem.clone());
    let destination = program.term_ids.destinations.alloc(elem.clone());
    let g_body = term(
        &mut program,
        TermKind::Lambda(Lambda {
            params: vec![(ga, elem.clone()), (gb, elem.clone())],
            body: Box::new(g_lambda_body),
            destination,
        }),
        op_ty.clone(),
    );
    program.defs.push(Def {
        data: (),
        name: g,
        package: None,
        ty: op_ty.clone(),
        body: g_body,
        meta: DefMeta::Function,
        arity: 2,
        param_diets: vec![],
        return_diet: types::Diet::observing(),
    });

    let p0 = program.symbols.alloc("p0".to_string());
    let p1 = program.symbols.alloc("p1".to_string());
    let [a0, a1] = op_args(p0, p1);
    let op_func = term(&mut program, TermKind::Var(VarRef::Symbol(g)), op_ty.clone());
    let op_arg0 = term(&mut program, TermKind::Var(VarRef::Symbol(a0)), elem.clone());
    let op_arg1 = term(&mut program, TermKind::Var(VarRef::Symbol(a1)), elem.clone());
    let op_body = {
        let operation = Producer::Call {
            func: Box::new(op_func),
            args: vec![op_arg0, op_arg1],
        };
        Term::produce(&mut program.term_ids, elem.clone(), Span::generated(), operation)
    };
    let destination = program.term_ids.destinations.alloc(elem.clone());
    let op = tlc::SoacBody {
        lam: Lambda {
            params: vec![(p0, elem.clone()), (p1, elem.clone())],
            body: Box::new(op_body),
            destination,
        },
        data: (),
    };

    let arr = program.symbols.alloc("arr".to_string());
    let ne = term(&mut program, TermKind::UnitLit, elem.clone());
    let input = term(&mut program, TermKind::Var(VarRef::Symbol(arr)), elem.clone());
    let reduce = {
        let operation = Producer::Soac(SoacOp::Reduce {
            op,
            ne: Box::new(ne),
            input: input_ae(Box::new(input)),
        });
        Term::produce(&mut program.term_ids, elem.clone(), Span::generated(), operation)
    };
    let main = program.symbols.alloc("main".to_string());
    let main_ty = Type::Constructed(TypeName::Arrow, vec![elem.clone(), elem.clone()]);
    let destination = program.term_ids.destinations.alloc(elem.clone());
    let main_body = term(
        &mut program,
        TermKind::Lambda(Lambda {
            params: vec![(arr, elem.clone())],
            body: Box::new(reduce),
            destination,
        }),
        main_ty.clone(),
    );
    program.defs.push(Def {
        data: (),
        name: main,
        package: None,
        ty: main_ty.clone(),
        body: main_body,
        meta: DefMeta::Function,
        arity: 1,
        param_diets: vec![],
        return_diet: types::Diet::observing(),
    });

    let result = convert_closures(program);
    (result, g, main)
}

/// Peel `main`'s parameter spine and return its tail `reduce` operator body.
fn reduce_operator_body(
    program: &Defunctionalized,
    main: SymbolId,
) -> Term<ExplicitClosurePayload, ExplicitCapturesPayload> {
    let def = program.defs.iter().find(|d| d.name == main).expect("main def");
    let mut body = &def.body;
    while let TermKind::Lambda(Lambda { body: inner, .. }) = &body.kind {
        body = inner;
    }
    let TermKind::Produce {
        operation: Producer::Soac(SoacOp::Reduce { op, .. }),
        ..
    } = &body.kind
    else {
        panic!("expected reduce soac, got {:?}", body.kind);
    };
    (*op.lam.body).clone()
}

#[test]
fn eta_wrapper_operator_references_function_directly() {
    // `λ(p0,p1). g(p0,p1)` is a pure forwarder — the operator is just `g`.
    let (result, g, main) = reduce_with_operator(|p0, p1| [p0, p1]);

    assert_eq!(
        result.defs.iter().filter(|d| matches!(d.meta, DefMeta::LiftedLambda)).count(),
        0,
        "an eta-wrapper operator must not lift a forwarder def"
    );
    let op_body = reduce_operator_body(&result, main);
    assert!(
        matches!(op_body.kind, TermKind::Var(VarRef::Symbol(s)) if s == g),
        "reduce operator should reference g directly, got {:?}",
        op_body.kind
    );
}

#[test]
fn non_forwarding_operator_is_lifted() {
    // `λ(p0,p1). g(p1,p0)` swaps its arguments — not eta-reducible, so the
    // envelope must still be lifted to its own def.
    let (result, g, main) = reduce_with_operator(|p0, p1| [p1, p0]);

    assert_eq!(
        result.defs.iter().filter(|d| matches!(d.meta, DefMeta::LiftedLambda)).count(),
        1,
        "a non-forwarding operator must be lifted"
    );
    let op_body = reduce_operator_body(&result, main);
    let TermKind::Var(VarRef::Symbol(s)) = op_body.kind else {
        panic!("expected operator to be a Var, got {:?}", op_body.kind);
    };
    assert_ne!(s, g, "swapped-arg operator must not collapse to g");
}
