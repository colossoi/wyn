use crate::ast::{BinaryOp, TypeName};
use crate::op::BinaryOperator;
use crate::tlc;
use crate::tlc::test_support::TestBuilder;
use crate::tlc::Producer;
use crate::tlc::{Def, DefMeta, Family, Lambda, LoopKind, Payload, Program, Term, TermKind, VarRef};
use crate::types;
use crate::SymbolTable;
use polytype::Type;
use wyn_base::IdSource;

#[test]
fn unapplied_callback_remains_a_function_value_after_partial_evaluation() {
    let source = "def bits(xs:[]i32,get_bit:i32 -> i32 -> i32,bit:i32) []i32 =
        map(|x|get_bit(bit,x),xs)
        entry main() []i32 = bits([-2147483648,0,2147483647],i32.get_bit,31)";
    assert_callable_program_normalizes(source);
}

#[test]
fn integer_get_bit_can_be_passed_through_a_capturing_callback() {
    let source = "def bits(xs:[]i32, get_bit:i32 -> i32 -> i32, bit:i32) []i32 =
        map(|x|get_bit(bit,x),xs)
        def signed_bits(xs:[]i32, get_bit:i32 -> i32 -> i32, bit:i32) []i32 =
        bits(xs,|i,x|if i==31 then get_bit(i,x)^1 else get_bit(i,x),bit)
        entry main(xs:[]i32,bit:i32) []i32 = signed_bits(xs,i32.get_bit,bit)";
    assert_callable_program_normalizes(source);
}

#[test]
fn multiple_callable_arguments_are_fully_specialized() {
    let source = "def combine(f:i32 -> i32,g:i32 -> i32,x:i32) i32 =
        if x<0 then f(x) else g(x)
        entry main(xs:[]i32,bias:i32) []i32 =
        map(|x|combine(|y|y+bias,|y|y*bias,x),xs)";
    assert_callable_program_normalizes(source);
}

fn assert_callable_program_normalizes(source: &str) {
    let program = crate::compile_thru_tlc(source).expect("callable source must normalize");
    let entry =
        program.defs.iter().find(|def| matches!(def.meta, DefMeta::EntryPoint(_))).expect("entry retained");
    let (body, _) = crate::tlc::extract_lambda_params_ref(&entry.body);
    assert!(
        !super::hof_specialize::is_arrow_type(&body.ty),
        "entry result must be a value"
    );
}

/// End-to-end runner for the three internal defunctionalization algorithms. Mirrors what
/// `tlc::defunctionalize` does in production.
fn defunctionalize(program: tlc::stage::SoacsAnfNormalized) -> tlc::stage::Defunctionalized {
    super::defunctionalize(program)
}

fn i32_ty() -> Type<TypeName> {
    Type::Constructed(TypeName::Int(32), vec![])
}

#[allow(dead_code)]
fn array_ty(elem: Type<TypeName>) -> Type<TypeName> {
    // Array args = [elem, variant, size]. Test-fixture placeholder
    // with Composite variant + opaque Variable size.
    Type::Constructed(
        TypeName::Array,
        vec![
            elem,
            Type::Constructed(TypeName::ArrayVariantComposite, vec![]),
            Type::Variable(0),
            types::no_buffer(),
        ],
    )
}

fn arrow(from: Type<TypeName>, to: Type<TypeName>) -> Type<TypeName> {
    Type::Constructed(TypeName::Arrow, vec![from, to])
}

/// Helper to print TLC term structure for debugging
#[allow(dead_code)]
fn print_term<C: Payload, S: Payload>(term: &Term<C, S>, symbols: &SymbolTable, indent: usize) -> String {
    let unknown = "<unknown>".to_string();
    let pad = "  ".repeat(indent);
    match &term.kind {
        TermKind::Var(VarRef::Symbol(sym)) => {
            let name = symbols.get(*sym).unwrap_or(&unknown);
            format!("{}Var({})", pad, name)
        }
        TermKind::IntLit(n) => format!("{}Int({})", pad, n),
        TermKind::FloatLit(f) => format!("{}Float({})", pad, f),
        TermKind::BoolLit(b) => format!("{}Bool({})", pad, b),
        TermKind::Lambda(Lambda { params, body, .. }) => {
            let names: Vec<&str> =
                params.iter().map(|(p, _)| symbols.get(*p).unwrap_or(&unknown).as_str()).collect();
            format!(
                "{}Lambda({})\n{}",
                pad,
                names.join(", "),
                print_term(body, symbols, indent + 1)
            )
        }
        TermKind::Produce {
            operation: Producer::Call { func, args },
            ..
        } => {
            let args_str: Vec<_> = args.iter().map(|a| print_term(a, symbols, indent + 2)).collect();
            format!(
                "{}App\n{}  func:\n{}\n{}  args:\n{}",
                pad,
                pad,
                print_term(func, symbols, indent + 2),
                pad,
                args_str.join("\n")
            )
        }
        TermKind::BinOp(op) => format!("{}BinOp({})", pad, op.op),
        TermKind::UnOp(op) => format!("{}UnOp({})", pad, op.op),
        TermKind::Let { name, rhs, body, .. } => {
            let n = symbols.get(*name).unwrap_or(&unknown);
            format!(
                "{}Let {} =\n{}\n{}in\n{}",
                pad,
                n,
                print_term(rhs, symbols, indent + 1),
                pad,
                print_term(body, symbols, indent + 1)
            )
        }
        TermKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            format!(
                "{}If\n{}\n{}then\n{}\n{}else\n{}",
                pad,
                print_term(cond, symbols, indent + 1),
                pad,
                print_term(then_branch, symbols, indent + 1),
                pad,
                print_term(else_branch, symbols, indent + 1)
            )
        }
        TermKind::Loop {
            loop_var,
            init,
            kind,
            body,
            ..
        } => {
            let lv = symbols.get(*loop_var).unwrap_or(&unknown);
            let kind_str = match kind {
                LoopKind::For { var, .. } => {
                    let v = symbols.get(*var).unwrap_or(&unknown);
                    format!("for {} in ...", v)
                }
                LoopKind::ForRange { var, .. } => {
                    let v = symbols.get(*var).unwrap_or(&unknown);
                    format!("for {} < ...", v)
                }
                LoopKind::While { .. } => "while ...".to_string(),
            };
            format!(
                "{}Loop {} = {} ({})\n{}body:\n{}",
                pad,
                lv,
                print_term(init, symbols, 0).trim(),
                kind_str,
                pad,
                print_term(body, symbols, indent + 1)
            )
        }
        TermKind::Extern(linkage) => format!("{}Extern(\"{}\")", pad, linkage),
        _ => format!("{}<??>", pad),
    }
}

/// Helper to print all defs in a program
#[allow(dead_code)]
fn print_program<Tag, F: Family, GlobalContext>(program: &Program<Tag, F, GlobalContext>) -> String {
    let unknown = "<unknown>".to_string();
    let mut out = String::new();
    for def in &program.defs {
        let name = program.symbols.get(def.name).unwrap_or(&unknown);
        out.push_str(&format!("\n=== {} (arity {}) ===\n", name, def.arity));
        out.push_str(&print_term(&def.body, &program.symbols, 0));
        out.push('\n');
    }
    out
}

#[test]
fn test_defunc_simple_lambda_no_capture() {
    // def f = |x| x
    let mut b = TestBuilder::new();

    let x_sym = b.sym("x");
    let f_sym = b.sym("f");

    let lam = Term {
        id: b.next_id(),
        ty: arrow(i32_ty(), i32_ty()),
        span: b.span(),
        kind: TermKind::Lambda({
            let destination = b.ids.destinations.alloc((i32_ty()).clone());
            Lambda {
                params: vec![(x_sym, i32_ty())],
                body: Box::new(Term {
                    id: b.next_id(),
                    ty: i32_ty(),
                    span: b.span(),
                    kind: TermKind::Var(VarRef::Symbol(x_sym)),
                }),
                destination,
            }
        }),
    };

    let (symbols, term_ids) = b.finish();
    let program = Program::from_parts(
        vec![Def {
            data: (),
            name: f_sym,
            package: None,
            ty: lam.ty.clone(),
            body: lam,
            meta: DefMeta::Function,
            arity: 1,
            param_diets: vec![],
            return_diet: types::Diet::observing(),
        }],
        symbols,
        term_ids,
        tlc::context::RewriteGlobal {
            known_defs: Default::default(),
            auto_storage_binding_ids: IdSource::new(),
        },
    );

    let result = defunctionalize(program);

    // Should preserve the parameter lambda (not lift it)
    assert_eq!(result.defs.len(), 1);
    assert!(matches!(result.defs[0].body.kind, TermKind::Lambda(..)));
}

#[test]
fn test_defunc_lambda_with_capture() {
    // def f y = let g = |x| x + y in g
    // The lambda |x| x + y captures y
    let mut b = TestBuilder::new();

    let x_sym = b.sym("x");
    let y_sym = b.sym("y");
    let g_sym = b.sym("g");
    let f_sym = b.sym("f");

    // Build: |x| x + y  (where y is free)
    let inner_lam = Term {
        id: b.next_id(),
        ty: arrow(i32_ty(), i32_ty()),
        span: b.span(),
        kind: TermKind::Lambda({
            let destination = b.ids.destinations.alloc((i32_ty()).clone());
            Lambda {
                params: vec![(x_sym, i32_ty())],
                body: Box::new({
                    let destination = b.ids.destinations.alloc((i32_ty()).clone());
                    Term {
                        id: b.next_id(),
                        ty: i32_ty(),
                        span: b.span(),
                        kind: TermKind::Produce {
                            destination,
                            operation: Producer::Call {
                                func: Box::new(Term {
                                    id: b.next_id(),
                                    ty: arrow(i32_ty(), arrow(i32_ty(), i32_ty())),
                                    span: b.span(),
                                    kind: TermKind::BinOp(BinaryOp {
                                        op: BinaryOperator::Add,
                                    }),
                                }),
                                args: vec![Term {
                                    id: b.next_id(),
                                    ty: i32_ty(),
                                    span: b.span(),
                                    kind: TermKind::Var(VarRef::Symbol(y_sym)),
                                }],
                            },
                        },
                    }
                }),
                destination,
            }
        }),
    };

    // let g = inner_lam in g
    let let_expr = Term {
        id: b.next_id(),
        ty: arrow(i32_ty(), i32_ty()),
        span: b.span(),
        kind: TermKind::Let {
            name: g_sym,
            name_ty: arrow(i32_ty(), i32_ty()),
            rhs: Box::new(inner_lam),
            body: Box::new(Term {
                id: b.next_id(),
                ty: arrow(i32_ty(), i32_ty()),
                span: b.span(),
                kind: TermKind::Var(VarRef::Symbol(g_sym)),
            }),
        },
    };

    // |y| let_expr
    let outer_lam = Term {
        id: b.next_id(),
        ty: arrow(i32_ty(), arrow(i32_ty(), i32_ty())),
        span: b.span(),
        kind: TermKind::Lambda({
            let destination = b.ids.destinations.alloc((arrow(i32_ty(), i32_ty())).clone());
            Lambda {
                params: vec![(y_sym, i32_ty())],
                body: Box::new(let_expr),
                destination,
            }
        }),
    };

    let (symbols, term_ids) = b.finish();

    let program = Program::from_parts(
        vec![Def {
            data: (),
            name: f_sym,
            package: None,
            ty: outer_lam.ty.clone(),
            body: outer_lam,
            meta: DefMeta::Function,
            arity: 1,
            param_diets: vec![],
            return_diet: types::Diet::observing(),
        }],
        symbols,
        term_ids,
        tlc::context::RewriteGlobal {
            known_defs: Default::default(),
            auto_storage_binding_ids: IdSource::new(),
        },
    );

    let result = defunctionalize(program);

    // Should have lifted the inner lambda
    assert!(result.defs.len() >= 2, "Expected lifted lambda def");

    // Find the lifted lambda by its DefMeta marker.
    let lifted = result.defs.iter().find(|d| matches!(d.meta, DefMeta::LiftedLambda));
    assert!(lifted.is_some(), "Should have a LiftedLambda definition");
}

/// Test that specialized HOF bodies are properly defunctionalized.
///
/// This is a stricter test: hof_outer doesn't have a lambda in its body,
/// it just passes `g` directly. But the CALL SITE wraps `g` in a new lambda.
///
/// hof_inner(f, x) = f(x)
/// hof_outer(g, y) = hof_inner(g, y)  // No lambda here, just passes g through
/// main(cap) = hof_outer(|a| a + cap, 5)
///
/// When hof_outer is specialized for _w_lambda_0:
/// - hof_outer$0 body becomes: hof_inner(_w_lambda_0, y)
/// - This should trigger specialization of hof_inner for _w_lambda_0
///
/// This test fails if specialized bodies aren't processed (fixpoint issue).
#[test]
fn test_nested_hof_passthrough() {
    let mut b = TestBuilder::new();

    let f_sym = b.sym("f");
    let x_sym = b.sym("x");
    let g_sym = b.sym("g");
    let y_sym = b.sym("y");
    let hof_inner_sym = b.sym("hof_inner");
    let hof_outer_sym = b.sym("hof_outer");
    let main_sym = b.sym("main");
    let a_sym = b.sym("a");
    let cap_sym = b.sym("cap");

    let span = b.span();

    // hof_inner = |f| |x| f(x)
    let hof_inner_body = {
        let destination = b.ids.destinations.alloc((i32_ty()).clone());
        Term {
            id: b.next_id(),
            ty: i32_ty(),
            span,
            kind: TermKind::Produce {
                destination,
                operation: Producer::Call {
                    func: Box::new(Term {
                        id: b.next_id(),
                        ty: arrow(i32_ty(), i32_ty()),
                        span,
                        kind: TermKind::Var(VarRef::Symbol(f_sym)),
                    }),
                    args: vec![Term {
                        id: b.next_id(),
                        ty: i32_ty(),
                        span,
                        kind: TermKind::Var(VarRef::Symbol(x_sym)),
                    }],
                },
            },
        }
    };

    let hof_inner = Term {
        id: b.next_id(),
        ty: arrow(arrow(i32_ty(), i32_ty()), arrow(i32_ty(), i32_ty())),
        span,
        kind: TermKind::Lambda({
            let destination = b.ids.destinations.alloc((i32_ty()).clone());
            Lambda {
                params: vec![(f_sym, arrow(i32_ty(), i32_ty())), (x_sym, i32_ty())],
                body: Box::new(hof_inner_body),
                destination,
            }
        }),
    };

    // hof_outer = |g| |y| hof_inner g y
    // Just passes g directly to hof_inner, no lambda wrapping
    let hof_inner_call = {
        let destination = b.ids.destinations.alloc((i32_ty()).clone());
        Term {
            id: b.next_id(),
            ty: i32_ty(),
            span,
            kind: TermKind::Produce {
                destination,
                operation: Producer::Call {
                    func: Box::new(Term {
                        id: b.next_id(),
                        ty: arrow(arrow(i32_ty(), i32_ty()), arrow(i32_ty(), i32_ty())),
                        span,
                        kind: TermKind::Var(VarRef::Symbol(hof_inner_sym)),
                    }),
                    args: vec![
                        Term {
                            id: b.next_id(),
                            ty: arrow(i32_ty(), i32_ty()),
                            span,
                            kind: TermKind::Var(VarRef::Symbol(g_sym)), // <-- Just passes g, no lambda
                        },
                        Term {
                            id: b.next_id(),
                            ty: i32_ty(),
                            span,
                            kind: TermKind::Var(VarRef::Symbol(y_sym)),
                        },
                    ],
                },
            },
        }
    };

    let hof_outer = Term {
        id: b.next_id(),
        ty: arrow(arrow(i32_ty(), i32_ty()), arrow(i32_ty(), i32_ty())),
        span,
        kind: TermKind::Lambda({
            let destination = b.ids.destinations.alloc((i32_ty()).clone());
            Lambda {
                params: vec![(g_sym, arrow(i32_ty(), i32_ty())), (y_sym, i32_ty())],
                body: Box::new(hof_inner_call),
                destination,
            }
        }),
    };

    // main = |cap| hof_outer (|a| a + cap) 5
    let a_plus_cap = {
        let destination = b.ids.destinations.alloc((i32_ty()).clone());
        Term {
            id: b.next_id(),
            ty: i32_ty(),
            span,
            kind: TermKind::Produce {
                destination,
                operation: Producer::Call {
                    func: Box::new(Term {
                        id: b.next_id(),
                        ty: arrow(i32_ty(), arrow(i32_ty(), i32_ty())),
                        span,
                        kind: TermKind::BinOp(BinaryOp {
                            op: BinaryOperator::Add,
                        }),
                    }),
                    args: vec![
                        Term {
                            id: b.next_id(),
                            ty: i32_ty(),
                            span,
                            kind: TermKind::Var(VarRef::Symbol(a_sym)),
                        },
                        Term {
                            id: b.next_id(),
                            ty: i32_ty(),
                            span,
                            kind: TermKind::Var(VarRef::Symbol(cap_sym)),
                        },
                    ],
                },
            },
        }
    };

    let capturing_lambda = Term {
        id: b.next_id(),
        ty: arrow(i32_ty(), i32_ty()),
        span,
        kind: TermKind::Lambda({
            let destination = b.ids.destinations.alloc((i32_ty()).clone());
            Lambda {
                params: vec![(a_sym, i32_ty())],
                body: Box::new(a_plus_cap),
                destination,
            }
        }),
    };

    let main_body = {
        let destination = b.ids.destinations.alloc((i32_ty()).clone());
        Term {
            id: b.next_id(),
            ty: i32_ty(),
            span,
            kind: TermKind::Produce {
                destination,
                operation: Producer::Call {
                    func: Box::new(Term {
                        id: b.next_id(),
                        ty: arrow(arrow(i32_ty(), i32_ty()), arrow(i32_ty(), i32_ty())),
                        span,
                        kind: TermKind::Var(VarRef::Symbol(hof_outer_sym)),
                    }),
                    args: vec![
                        capturing_lambda,
                        Term {
                            id: b.next_id(),
                            ty: i32_ty(),
                            span,
                            kind: TermKind::IntLit("5".to_string()),
                        },
                    ],
                },
            },
        }
    };

    let main_def = Term {
        id: b.next_id(),
        ty: arrow(i32_ty(), i32_ty()),
        span,
        kind: TermKind::Lambda({
            let destination = b.ids.destinations.alloc((i32_ty()).clone());
            Lambda {
                params: vec![(cap_sym, i32_ty())],
                body: Box::new(main_body),
                destination,
            }
        }),
    };

    let (symbols, term_ids) = b.finish();

    let program = Program::from_parts(
        vec![
            Def {
                data: (),
                name: hof_inner_sym,
                package: None,
                ty: hof_inner.ty.clone(),
                body: hof_inner,
                meta: DefMeta::Function,
                arity: 2,
                param_diets: vec![],
                return_diet: types::Diet::observing(),
            },
            Def {
                data: (),
                name: hof_outer_sym,
                package: None,
                ty: hof_outer.ty.clone(),
                body: hof_outer,
                meta: DefMeta::Function,
                arity: 2,
                param_diets: vec![],
                return_diet: types::Diet::observing(),
            },
            Def {
                data: (),
                name: main_sym,
                package: None,
                ty: main_def.ty.clone(),
                body: main_def,
                meta: DefMeta::Function,
                arity: 1,
                param_diets: vec![],
                return_diet: types::Diet::observing(),
            },
        ],
        symbols,
        term_ids,
        tlc::context::RewriteGlobal {
            known_defs: Default::default(),
            auto_storage_binding_ids: IdSource::new(),
        },
    );

    let result = defunctionalize(program);

    let def_names: Vec<&str> = result
        .defs
        .iter()
        .map(|d| result.symbols.get(d.name).expect("BUG: symbol not in table").as_str())
        .collect();
    eprintln!(
        "Defs after defunctionalization (passthrough test): {:?}",
        def_names
    );

    // Expected:
    // - hof_inner (original)
    // - hof_outer (original)
    // - main (original)
    // - _w_lambda_0 (lifted from main, captures cap)
    // - hof_outer$0 (specialized for _w_lambda_0)
    // - hof_inner$0 (specialized for _w_lambda_0, triggered by processing hof_outer$0's body)
    //
    // The key assertion: hof_inner MUST be specialized even though the original
    // hof_outer doesn't have a lambda - the specialized body hof_inner(_w_lambda_0, y)
    // contains a HOF call that needs specialization.

    let hof_outer_specialized = def_names.iter().any(|n| n.starts_with("hof_outer$"));
    assert!(
        hof_outer_specialized,
        "hof_outer should be specialized. Defs: {:?}",
        def_names
    );

    // THIS IS THE CRITICAL ASSERTION:
    // hof_inner must be specialized because hof_outer$0's body is: hof_inner(_w_lambda_0, y)
    // If we don't process hof_outer$0's body (fixpoint issue), hof_inner won't be specialized
    let hof_inner_specialized = def_names.iter().any(|n| n.starts_with("hof_inner$"));
    assert!(
        hof_inner_specialized,
        "hof_inner should be specialized (from processing hof_outer$0's body). Defs: {:?}",
        def_names
    );
}

#[test]
fn specialized_hof_preserves_consuming_data_param_diet() {
    // A user HOF `apply(f, a)` with a callback `f` and a consuming array
    // `a`. hof_specialize inlines the callback and drops `f`, leaving a
    // specialized def whose retained `a` parameter is still consuming — its
    // diet should stay consuming.
    let mut b = TestBuilder::new();
    let n_sym = b.sym("n");
    let f_sym = b.sym("f");
    let a_sym = b.sym("a");
    let apply_sym = b.sym("apply");
    let x_sym = b.sym("x");
    let main_sym = b.sym("main");

    let arr = array_ty(i32_ty());
    let i2i = arrow(i32_ty(), i32_ty());

    // callback: |n| n
    let callback = Term {
        id: b.next_id(),
        ty: i2i.clone(),
        span: b.span(),
        kind: TermKind::Lambda({
            let destination = b.ids.destinations.alloc((i32_ty()).clone());
            Lambda {
                params: vec![(n_sym, i32_ty())],
                body: Box::new(Term {
                    id: b.next_id(),
                    ty: i32_ty(),
                    span: b.span(),
                    kind: TermKind::Var(VarRef::Symbol(n_sym)),
                }),
                destination,
            }
        }),
    };

    // apply: |f, a| a[0]   (the consuming contract lives on the diet)
    let apply_ty = arrow(i2i.clone(), arrow(arr.clone(), i32_ty()));
    let apply_lam = Term {
        id: b.next_id(),
        ty: apply_ty.clone(),
        span: b.span(),
        kind: TermKind::Lambda({
            let destination = b.ids.destinations.alloc((i32_ty()).clone());
            Lambda {
                params: vec![(f_sym, i2i.clone()), (a_sym, arr.clone())],
                body: Box::new(Term {
                    id: b.next_id(),
                    ty: i32_ty(),
                    span: b.span(),
                    kind: TermKind::Index {
                        array: Box::new(Term {
                            id: b.next_id(),
                            ty: arr.clone(),
                            span: b.span(),
                            kind: TermKind::Var(VarRef::Symbol(a_sym)),
                        }),
                        index: Box::new(Term {
                            id: b.next_id(),
                            ty: i32_ty(),
                            span: b.span(),
                            kind: TermKind::IntLit("0".to_string()),
                        }),
                    },
                }),
                destination,
            }
        }),
    };

    // main: |x| apply(callback, x)
    let main_lam = Term {
        id: b.next_id(),
        ty: arrow(arr.clone(), i32_ty()),
        span: b.span(),
        kind: TermKind::Lambda({
            let destination = b.ids.destinations.alloc((i32_ty()).clone());
            Lambda {
                params: vec![(x_sym, arr.clone())],
                body: Box::new({
                    let destination = b.ids.destinations.alloc((i32_ty()).clone());
                    Term {
                        id: b.next_id(),
                        ty: i32_ty(),
                        span: b.span(),
                        kind: TermKind::Produce {
                            destination,
                            operation: Producer::Call {
                                func: Box::new(Term {
                                    id: b.next_id(),
                                    ty: apply_ty.clone(),
                                    span: b.span(),
                                    kind: TermKind::Var(VarRef::Symbol(apply_sym)),
                                }),
                                args: vec![
                                    callback,
                                    Term {
                                        id: b.next_id(),
                                        ty: arr.clone(),
                                        span: b.span(),
                                        kind: TermKind::Var(VarRef::Symbol(x_sym)),
                                    },
                                ],
                            },
                        },
                    }
                }),
                destination,
            }
        }),
    };

    let (symbols, term_ids) = b.finish();
    let program = Program::from_parts(
        vec![
            Def {
                data: (),
                name: apply_sym,
                package: None,
                ty: apply_ty,
                body: apply_lam,
                meta: DefMeta::Function,
                arity: 2,
                param_diets: vec![types::Diet::observing(), types::Diet::Leaf(true)],
                return_diet: types::Diet::observing(),
            },
            Def {
                data: (),
                name: main_sym,
                package: None,
                ty: main_lam.ty.clone(),
                body: main_lam,
                meta: DefMeta::Function,
                arity: 1,
                param_diets: vec![types::Diet::Leaf(true)],
                return_diet: types::Diet::observing(),
            },
        ],
        symbols,
        term_ids,
        tlc::context::RewriteGlobal {
            known_defs: Default::default(),
            auto_storage_binding_ids: IdSource::new(),
        },
    );

    let result = defunctionalize(program);

    // The specialized `apply` (callback removed) keeps only the array param.
    let specialized = result
        .defs
        .iter()
        .find(|d| matches!(d.meta, DefMeta::Function) && d.name != main_sym && d.arity == 1)
        .expect("a specialized apply def with the callback removed should exist");
    assert_eq!(
        specialized.param_diets,
        vec![types::Diet::Leaf(true)],
        "specialized HOF must keep its consumed array parameter's consuming diet",
    );
}

#[test]
fn specialized_hof_preserves_diet_order_and_return_with_captures() {
    let program = crate::test_pipeline::compile_thru_static_index(
        "def apply(left:[4]i32,f:i32 -> i32,a:*[4]i32) *[4]i32 =
         a with [0]=f(left[0])
         entry main(xs:*[4]i32,ys:[4]i32,bias:i32) [4]i32 =
         apply(ys,|x|x+bias,xs)",
    );
    let program = defunctionalize(program);
    let specialized = program
        .defs
        .iter()
        .find(|def| {
            program.symbols.get(def.name).is_some_and(|name| name.starts_with("apply$"))
                && !super::hof_specialize::extract_param_types(&def.ty)
                    .iter()
                    .any(super::hof_specialize::is_arrow_type)
        })
        .expect("specialized apply");
    assert_eq!(specialized.arity, 3);
    assert_eq!(
        specialized.param_diets,
        vec![
            types::Diet::observing(),
            types::Diet::Leaf(true),
            types::Diet::observing(),
        ],
    );
    assert_eq!(specialized.return_diet, types::Diet::Leaf(true));
}

#[test]
fn scalar_control_flow_sources_preserve_entry_parameters() {
    for (name,source) in [
        ("loops_with_accumulators_reach_both_backends", "entry sum(n:i32) i32=loop acc=0 for i<n do acc+i"),
        ("tuples_and_vectors_reach_both_backends", "entry pair(x:i32) (i32,i32)=(x+1,x*2)"),
        ("nested_loop_invariants_keep_outer_iteration_dependencies", "entry nested(xs:[]i32) []i32 = map(|x:i32| loop a=0 for i<4 do a+(loop b=0 for j<3 do b+x*i+j), xs)"),
        ("guarded_partial_arithmetic_keeps_its_control_dependency_inside_loops", "entry guarded(xs:[]i32) []i32 = map(|x:i32| loop a=0 for i<7 do a+(if x==0 then i else 120/x+i), xs)"),
        ("module_counted_loop_counters_have_distinct_types", "module S = { def run(x:i32) i32 = loop x=x for i<8 do x+i }
        entry main() (i32,i32) = (S.run(1),S.run(2))"),
        ("scalar_loop_reaches_the_existing_wgsl_backend", "entry main(n: i32) i32 = loop acc = 0 for i < n do acc + i"),
        ("array_and_while_loops_reach_wgsl", "entry main(xs: [4]i32, n: i32) (i32, i32) =
        let a = loop acc = 0 for x in xs do acc + x in
        let (b, _) = loop (acc, i) = (0, 0) while i < n do (acc + i, i + 1) in (a, b)"),
        ("conditional_expressions_inside_device_loops_reach_wgsl", "entry main(xs: []i32) []i32 = map(|x: i32| loop acc = 0 for i < x do if i % 2 == 0 then acc + i else acc, xs)"),
        ("branching_loop_tests_and_header_array_reads_reach_wgsl", "entry main(xs: [4]i32, limit: i32) i32 = loop acc = 0 while (if acc < limit then xs[acc % 4] > 0 else false) do acc + 1"),
        ("branching_loop_tests_and_header_array_reads_reach_wgsl", "entry main(xs: [4]i32) i32 = loop acc = 0 for i < xs[0] do acc + i"),
    ] {
        let program=crate::compile_thru_tlc(source).unwrap_or_else(|error|panic!("{name}: {error}"));
        let entries:Vec<_>=program.defs.iter().filter(|definition|matches!(definition.meta,DefMeta::EntryPoint(_))).collect();
        assert!(!entries.is_empty(),"{name}: entry was lost during TLC normalization");
        for entry in entries {
            let (_,parameters)=tlc::extract_lambda_params_ref(&entry.body);
            assert_eq!(parameters.len(),entry.arity,"{name}: normalized entry parameter arity");
        }
    }
}
