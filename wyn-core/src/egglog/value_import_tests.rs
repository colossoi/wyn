use super::{Import, OpenRegion, TlcTerm};
use crate::ast::{BinaryOp, Span};
use crate::egglog::emit::scalar_body;
use crate::egglog::extract::{self, app, index, number, text, vector, Region};
use crate::egglog::region::plan_schedules;
use crate::egglog::FUNDAMENTAL_TYPES;
use crate::op::BinaryOperator;
use crate::tlc::data::{ExplicitCapturesPayload, ExplicitClosurePayload};
use crate::tlc::{TermIdSource, TermKind, VarRef};
use crate::types::Type;
use crate::{types, LookupMap, SymbolId};
use egglog_engine::{EGraph, TermDag, TermId, Write};
use std::sync::atomic::{AtomicI32, Ordering};
use wyn_base::Interner;

fn physical(graph: &mut EGraph, dag: &TermDag, root: TermId) -> LookupMap<TermId, Region> {
    plan_schedules(graph, dag, [root]).unwrap()
}

fn node(
    ids: &mut TermIdSource,
    kind: TermKind<ExplicitClosurePayload, ExplicitCapturesPayload>,
) -> TlcTerm {
    TlcTerm::fresh(ids, types::i32(), Span::generated(), kind)
}

// Atomic entries are outside the SSA milestone. Give the external call its actual fetch-add
// semantics here to observe evaluation of the terms returned by the production extractor.
fn atomic_add(ids: &mut TermIdSource) -> TlcTerm {
    let one = node(ids, TermKind::IntLit("1".into()));
    atomic_add_amount(ids, one)
}

fn atomic_add_amount(ids: &mut TermIdSource, amount: TlcTerm) -> TlcTerm {
    let ty = types::function(types::i32(), types::function(types::i32(), types::i32()));
    let func = TlcTerm::fresh(ids, ty, Span::generated(), TermKind::Extern("atomic_add".into()));
    let counter = node(ids, TermKind::Var(VarRef::Symbol(SymbolId(1))));
    node(
        ids,
        TermKind::App {
            func: func.into(),
            args: vec![counter, amount],
        },
    )
}

#[test]
fn required_atomic_order_survives_erasure_of_the_value_dependency() {
    let mut ids = TermIdSource::new();
    let a = atomic_add(&mut ids);
    let binary = |ids: &mut TermIdSource, op, left, right| {
        let ty = types::function(types::i32(), types::function(types::i32(), types::i32()));
        let func = TlcTerm::fresh(ids, ty, Span::generated(), TermKind::BinOp(BinaryOp { op }));
        node(
            ids,
            TermKind::App {
                func: func.into(),
                args: vec![left, right],
            },
        )
    };
    let zero = node(&mut ids, TermKind::IntLit("0".into()));
    let one = node(&mut ids, TermKind::IntLit("1".into()));
    let product = binary(&mut ids, BinaryOperator::Multiply, a, zero);
    let amount = binary(&mut ids, BinaryOperator::Add, product, one);
    let b = atomic_add_amount(&mut ids, amount);
    let mut graph = EGraph::default();
    graph.parse_and_run_program(None, super::super::phases::SCHEMA).unwrap();
    let mut types = Interner::new();
    let root = graph
        .update(|sink| {
            let mut import = Import {
                sink,
                types: &mut types,
                safety: Default::default(),
                locals: LookupMap::default(),
                repacked: LookupMap::default(),
                columns: LookupMap::default(),
                next_event: 0,
                definition_symbol: None,
                region: OpenRegion::default(),
            };
            let root = import.region(&b).unwrap().value;
            let symbol = import.symbol(SymbolId(3)).unwrap();
            import.sink.set("DefinitionBody", symbol, root)?;
            Ok(root)
        })
        .unwrap();
    graph
        .parse_and_run_program(
            None,
            r#"
        (rewrite (Mul (TyI32) x (I32 0)) (I32 0) :ruleset scalar-folding)
        (run-schedule (saturate scalar-folding))
        (check (= r (DefinitionBody (Sym 3))) (= r (RegionDef events orders (Result b 0) (set-empty)))
               (RunsLast r b) (MustPrecede a b) (set-contains orders (MustPrecede a b)))
    "#,
        )
        .unwrap();
    let (dag, term, _) = graph.extract_value(graph.get_sort_by_name("Region").unwrap(), root).unwrap();
    let physical = physical(&mut graph, &dag, term);

    let plan = &physical[&term];
    let [a, b] = plan.members.as_slice() else {
        panic!("expected both atomic evaluations")
    };
    let first = extract::Event::read(&dag, *a).unwrap();
    let second = extract::Event::read(&dag, *b).unwrap();
    let ("Result", [returned, _]) = app(&dag, plan.packed_result).unwrap() else {
        panic!("expected the second result")
    };
    assert_ne!(first.id, second.id);
    assert_eq!(second.id, *returned);
    assert_eq!(
        first.args, second.args,
        "the folded second increment is the same constant one"
    );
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
    graph.parse_and_run_program(None, super::super::phases::SCHEMA).unwrap();
    let mut types = Interner::new();
    let roots = graph
        .update(|sink| {
            let mut import = Import {
                sink,
                types: &mut types,
                safety: Default::default(),
                locals: LookupMap::default(),
                repacked: LookupMap::default(),
                columns: LookupMap::default(),
                next_event: 0,
                definition_symbol: None,
                region: OpenRegion::default(),
            };
            Ok([
                import.region(&once).unwrap().value,
                import.region(&twice).unwrap().value,
            ])
        })
        .unwrap();
    graph
        .parse_and_run_program(
            None,
            "(run-schedule (saturate value-types) (saturate scalar-folding))",
        )
        .unwrap();
    let sort = graph.get_sort_by_name("Region").unwrap().clone();
    for (root, expected, count) in [(roots[0], [0, 0], 1), (roots[1], [0, 1], 2)] {
        let (dag, root, _) = graph.extract_value(&sort, root).unwrap();
        let physical = physical(&mut graph, &dag, root);

        let counter = AtomicI32::new(0);
        let plan = &physical[&root];
        let mut values = LookupMap::default();
        for &member in &plan.members {
            let event = extract::Event::read(&dag, member).unwrap();
            let ("Call", [callee]) = app(&dag, event.op).unwrap() else {
                panic!("unknown test operation")
            };
            let ("Extern", [_, name]) = app(&dag, *callee).unwrap() else {
                panic!("unknown test callee")
            };
            assert_eq!(text(&dag, *name).unwrap(), "atomic_add");
            let [_, increment] = event.args else {
                panic!("expected atomic_add arguments")
            };
            let ("I32", [n]) = app(&dag, *increment).unwrap() else {
                panic!("expected increment")
            };
            let old = counter.fetch_add(number(&dag, *n).unwrap().try_into().unwrap(), Ordering::SeqCst);
            values.insert((event.id, 0), old);
        }
        let ("Tuple", [_, fields]) = app(&dag, plan.packed_result).unwrap() else {
            panic!("expected returned pair")
        };
        let result: Vec<_> = vector(&dag, *fields)
            .unwrap()
            .iter()
            .map(|field| {
                let ("Result", [id, slot]) = app(&dag, *field).unwrap() else {
                    panic!("expected atomic result")
                };
                values[&(*id, index(&dag, *slot).unwrap())]
            })
            .collect();
        assert_eq!(result, expected);
        assert_eq!(counter.into_inner(), count);
    }
}

#[test]
fn fundamental_types_round_trip_without_arena_slots() {
    let mut graph = EGraph::default();
    graph.parse_and_run_program(None, super::super::phases::SCHEMA).unwrap();
    let mut types = Interner::new();
    let values = graph
        .update(|sink| -> Result<_, egglog_engine::Error> {
            let mut import = Import {
                sink,
                types: &mut types,
                safety: Default::default(),
                locals: LookupMap::default(),
                repacked: LookupMap::default(),
                columns: LookupMap::default(),
                next_event: 0,
                definition_symbol: None,
                region: OpenRegion::default(),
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

        assert_eq!(crate::egglog::extract::app(&dag, root).unwrap(), (*head, &[][..]));
        assert_eq!(extract::ty(&dag, &arena, root).unwrap(), ty);
    }
}

#[test]
fn imported_scalar_literals_keep_integer_limits_and_float_bits() {
    use crate::op::primitive::{FloatValue, IntValue, PrimValue};
    use crate::types::TypeName;

    let mut graph = EGraph::default();
    graph.parse_and_run_program(None, super::super::phases::SCHEMA).unwrap();
    let mut types = Interner::new();
    let mut ids = TermIdSource::new();
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let mut literals = vec![
        (
            types::i32(),
            TermKind::IntLit(i32::MIN.to_string()),
            PrimValue::Int(IntValue::I32(i32::MIN)),
        ),
        (
            uint,
            TermKind::IntLit(u32::MAX.to_string()),
            PrimValue::Int(IntValue::I32(-1)),
        ),
    ];
    literals.extend(
        [0, 0x8000_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_1234].map(|bits| {
            (
                types::f32(),
                TermKind::FloatLit(f32::from_bits(bits)),
                PrimValue::Float(FloatValue::F32(bits)),
            )
        }),
    );
    let roots = graph
        .update(|sink| {
            let mut import = Import {
                sink,
                types: &mut types,
                safety: Default::default(),
                locals: LookupMap::default(),
                repacked: LookupMap::default(),
                columns: LookupMap::default(),
                next_event: 0,
                definition_symbol: None,
                region: OpenRegion::default(),
            };
            literals
                .into_iter()
                .map(|(ty, kind, expected)| {
                    let term = TlcTerm::fresh(&mut ids, ty.clone(), Span::generated(), kind);
                    Ok((import.region(&term).unwrap().value, expected))
                })
                .collect::<Result<Vec<_>, egglog_engine::Error>>()
        })
        .unwrap();
    let types = types.into_arena();
    let region_sort = graph.get_sort_by_name("Region").unwrap().clone();
    for (root, expected) in roots {
        let (dag, term, _) = graph.extract_value(&region_sort, root).unwrap();
        let body = scalar_body(&dag, &types, term, &[]).unwrap();
        assert_eq!(body.results[0].value, crate::gpumem::SubExp::Constant(expected));
    }
}

#[test]
fn protected_division_stays_in_the_taken_block() {
    use crate::gpumem::{BasicOp, Exp};
    use crate::op::primitive::{BinOp, IntType, PrimType};
    use egglog_engine::CommandOutput;

    let mut graph = EGraph::default();
    let output = graph
        .parse_and_run_program(
            None,
            concat!(
                include_str!("schema.egg"),
                r#"
        (let $guard-divisor (Param (Sym 1) (TyI32)))
        (let $guard-quotient (BinaryValue (TyI32) (Binary "/") (I32 12) $guard-divisor))
        (let $guard-value (Guard (Param (Sym 2) (TyBool)) $guard-quotient (I32 0)))
        (extract (RegionDef (set-empty) (set-empty) $guard-value (set-empty)))
        "#
            ),
        )
        .unwrap();
    let Some(CommandOutput::ExtractBest(dag, _, root)) = output.last() else {
        panic!("expected guarded region");
    };
    let body = scalar_body(
        dag,
        &Interner::new().into_arena(),
        *root,
        &[
            (SymbolId(1), PrimType::Int(IntType::I32)),
            (SymbolId(2), PrimType::Bool),
        ],
    )
    .unwrap();
    assert_eq!(body.stms.len(), 1);
    let Exp::Match { cases, default, .. } = &body.stms[0].exp else {
        panic!("expected a guarded operation")
    };
    assert_eq!(cases.len(), 1);
    assert!(default.stms.is_empty());
    let taken = &cases[0].body;
    assert_eq!(taken.stms.len(), 1);
    assert!(matches!(
        taken.stms[0].exp,
        Exp::BasicOp(BasicOp::BinOp(BinOp::SQuot(..) | BinOp::SDiv(..), ..))
    ));
}
