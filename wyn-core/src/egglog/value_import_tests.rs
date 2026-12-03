use super::{Import, TlcTerm};
use crate::ast::{BinaryOp, Span};
use crate::egglog::extract::Decode;
use crate::egglog::FUNDAMENTAL_TYPES;
use crate::op::BinaryOperator;
use crate::tlc::data::{ExplicitCapturesPayload, ExplicitClosurePayload};
use crate::tlc::{TermIdSource, TermKind, VarRef};
use crate::types::Type;
use crate::{types, LookupMap, SymbolId};
use egglog_engine::{EGraph, TermId, Write};
use std::sync::atomic::{AtomicI32, Ordering};
use wyn_base::Interner;

fn node(
    ids: &mut TermIdSource,
    kind: TermKind<ExplicitClosurePayload, ExplicitCapturesPayload>,
) -> TlcTerm {
    TlcTerm::fresh(ids, types::i32(), Span::generated(), kind)
}

fn binary(ids: &mut TermIdSource, op: BinaryOperator, a: TlcTerm, b: TlcTerm) -> TlcTerm {
    let ty = types::function(types::i32(), types::function(types::i32(), types::i32()));
    let func = TlcTerm::fresh(ids, ty, Span::generated(), TermKind::BinOp(BinaryOp { op }));
    node(
        ids,
        TermKind::App {
            func: func.into(),
            args: vec![a, b],
        },
    )
}

#[test]
fn local_uses_share_values_only_when_safe_to_defer_duplicate_and_eliminate() {
    let mut ids = TermIdSource::new();
    let sym = SymbolId(3);
    let mut graph = EGraph::default();
    graph.parse_and_run_program(None, include_str!("schema.egg")).unwrap();
    let mut types = Interner::new();
    graph
        .update(|sink| {
            let mut import = Import {
                sink,
                types: &mut types,
                locals: LookupMap::default(),
                benchmark_defaults: false,
            };
            for (i, op) in [BinaryOperator::Add, BinaryOperator::Divide].into_iter().enumerate() {
                let x = node(&mut ids, TermKind::Var(VarRef::Symbol(SymbolId(1))));
                let zero = node(&mut ids, TermKind::IntLit("0".into()));
                let rhs = binary(&mut ids, op, x, zero);
                let a = node(&mut ids, TermKind::Var(VarRef::Symbol(sym)));
                let b = node(&mut ids, TermKind::Var(VarRef::Symbol(sym)));
                let body = binary(&mut ids, BinaryOperator::Multiply, a, b);
                let term = node(
                    &mut ids,
                    TermKind::Let {
                        name: sym,
                        name_ty: types::i32(),
                        rhs: rhs.into(),
                        body: body.into(),
                    },
                );
                let (value, _) = import.term(&term).unwrap();
                let name = import.symbol(SymbolId(10 + i as u32)).unwrap();
                import.sink.set("DefinitionBody", name, value)?;
            }
            Ok(())
        })
        .unwrap();
    graph
        .parse_and_run_program(
            None,
            r#"
        (let $t (TyI32))
        (let $x (Var (Sym 1) $t))
        (let $zero (I32 0))
        (let $sum (Add $t $x $zero))
        (let $local (Var (Sym 3) $t))
        (check (= (DefinitionBody (Sym 10)) (Mul $t $sum $sum)))
        (check (= (DefinitionBody (Sym 11))
                  (Let (Sym 3) $t (Div $t $x $zero) (Mul $t $local $local))))
        "#,
        )
        .unwrap();
}

// Atomic entries are outside the SSA milestone. Give the external call its actual fetch-add
// semantics here to observe evaluation of the terms returned by the production extractor.
fn atomic_add(ids: &mut TermIdSource) -> TlcTerm {
    let ty = types::function(types::i32(), types::function(types::i32(), types::i32()));
    let func = TlcTerm::fresh(ids, ty, Span::generated(), TermKind::Extern("atomic_add".into()));
    let counter = node(ids, TermKind::Var(VarRef::Symbol(SymbolId(1))));
    let one = node(ids, TermKind::IntLit("1".into()));
    node(
        ids,
        TermKind::App {
            func: func.into(),
            args: vec![counter, one],
        },
    )
}

fn eval_atomic_operand(
    src: &Decode<'_>,
    expr: TermId,
    bound: Option<(SymbolId, i32)>,
    counter: &AtomicI32,
) -> i32 {
    match src.app(expr).unwrap() {
        ("Var", [sym, _]) => {
            let (name, value) = bound.unwrap();
            assert_eq!(src.symbol(*sym).unwrap(), name);
            value
        }
        ("App", [_, callee, args]) => {
            let ("Extern", [_, name]) = src.app(*callee).unwrap() else {
                panic!("expected external function")
            };
            assert_eq!(src.text(*name).unwrap(), "atomic_add");
            let [address, value] = src.vector(*args).unwrap() else {
                panic!("expected counter and increment")
            };
            let ("Var", [sym, _]) = src.app(*address).unwrap() else {
                panic!("expected counter")
            };
            assert_eq!(src.symbol(*sym).unwrap(), SymbolId(1));
            let ("I32", [n]) = src.app(*value).unwrap() else {
                panic!("expected i32 increment")
            };
            counter.fetch_add(src.number(*n).unwrap().try_into().unwrap(), Ordering::SeqCst)
        }
        other => panic!("unexpected operand {other:?}"),
    }
}

#[test]
fn shared_atomic_term_has_one_evaluation_per_call_occurrence() {
    let mut ids = TermIdSource::new();
    let pair_ty = types::tuple(vec![types::i32(); 2]);
    let x = SymbolId(2);
    let refs = (0..2).map(|_| node(&mut ids, TermKind::Var(VarRef::Symbol(x)))).collect();
    let body = TlcTerm::fresh(
        &mut ids,
        pair_ty.clone(),
        Span::generated(),
        TermKind::Tuple(refs),
    );
    let rhs = atomic_add(&mut ids);
    let once = TlcTerm::fresh(
        &mut ids,
        pair_ty.clone(),
        Span::generated(),
        TermKind::Let {
            name: x,
            name_ty: types::i32(),
            rhs: rhs.into(),
            body: body.into(),
        },
    );
    let calls = vec![atomic_add(&mut ids), atomic_add(&mut ids)];
    let twice = TlcTerm::fresh(&mut ids, pair_ty, Span::generated(), TermKind::Tuple(calls));

    let mut graph = EGraph::default();
    graph.parse_and_run_program(None, include_str!("schema.egg")).unwrap();
    let mut types = Interner::new();
    let roots = graph
        .update(|sink| {
            let mut import = Import {
                sink,
                types: &mut types,
                locals: LookupMap::default(),
                benchmark_defaults: false,
            };
            Ok([import.term(&once).unwrap().0, import.term(&twice).unwrap().0])
        })
        .unwrap();
    graph
        .parse_and_run_program(
            None,
            "(run-schedule (saturate value-types) (saturate scalar-folding))",
        )
        .unwrap();
    let types = types.into_arena();
    let sort = graph.get_sort_by_name("Expr").unwrap();
    for (root, expected, count) in [(roots[0], [0, 0], 1), (roots[1], [0, 1], 2)] {
        let (dag, root, _) = graph.extract_value(sort, root).unwrap();
        let src = Decode(&dag, &types);
        let counter = AtomicI32::new(0);
        let (tuple, bound) = match src.app(root).unwrap() {
            ("Let", [sym, _, rhs, body]) => (
                *body,
                Some((
                    src.symbol(*sym).unwrap(),
                    eval_atomic_operand(&src, *rhs, None, &counter),
                )),
            ),
            _ => (root, None),
        };
        let ("Tuple", [_, fields]) = src.app(tuple).unwrap() else {
            panic!("expected pair")
        };
        let [a, b] = src.vector(*fields).unwrap() else {
            panic!("expected two fields")
        };
        assert_eq!(a, b, "the two operand edges point to the same extracted DAG node");
        let result = [*a, *b].map(|id| eval_atomic_operand(&src, id, bound, &counter));
        assert_eq!(result, expected);
        assert_eq!(counter.into_inner(), count);
    }
}

#[test]
fn fundamental_types_round_trip_without_arena_slots() {
    let mut graph = EGraph::default();
    graph.parse_and_run_program(None, include_str!("schema.egg")).unwrap();
    let mut types = Interner::new();
    let values = graph
        .update(|sink| -> Result<_, egglog_engine::Error> {
            let mut import = Import {
                sink,
                types: &mut types,
                locals: LookupMap::default(),
                benchmark_defaults: false,
            };
            Ok(FUNDAMENTAL_TYPES
                .iter()
                .map(|(name, head)| {
                    let ty = Type::Constructed(name.clone(), Vec::new());
                    (import.ty(&ty).unwrap(), head, ty)
                })
                .collect::<Vec<_>>())
        })
        .unwrap();
    let arena = types.into_arena();
    assert!(arena.is_empty());
    let sort = graph.get_sort_by_name("Type").unwrap();
    for (value, head, ty) in values {
        let (dag, root, _) = graph.extract_value(sort, value).unwrap();
        let src = Decode(&dag, &arena);
        assert_eq!(src.app(root).unwrap(), (*head, &[][..]));
        assert_eq!(src.ty(root).unwrap(), ty);
    }
}
