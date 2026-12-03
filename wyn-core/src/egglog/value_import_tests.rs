use super::{Import, OpenRegion, TlcTerm};
use crate::ast::Span;
use crate::egglog::extract::Decode;
use crate::egglog::FUNDAMENTAL_TYPES;
use crate::tlc::data::{ExplicitCapturesPayload, ExplicitClosurePayload};
use crate::tlc::{TermIdSource, TermKind, VarRef};
use crate::types::Type;
use crate::{types, LookupMap, SymbolId};
use egglog_engine::EGraph;
use std::sync::atomic::{AtomicI32, Ordering};
use wyn_base::Interner;

fn node(
    ids: &mut TermIdSource,
    kind: TermKind<ExplicitClosurePayload, ExplicitCapturesPayload>,
) -> TlcTerm {
    TlcTerm::fresh(ids, types::i32(), Span::generated(), kind)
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
                next_event: 0,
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
    let types = types.into_arena();
    let sort = graph.get_sort_by_name("Region").unwrap();
    for (root, expected, count) in [(roots[0], [0, 0], 1), (roots[1], [0, 1], 2)] {
        let (dag, root, _) = graph.extract_value(sort, root).unwrap();
        let src = Decode(&dag, &types, &graph);
        let counter = AtomicI32::new(0);
        let plan = src.schedule(root).unwrap();
        let mut values = LookupMap::default();
        for event in plan.events {
            let ("Call", [callee]) = src.app(event.op).unwrap() else {
                panic!("unknown test operation")
            };
            let ("Extern", [_, name]) = src.app(*callee).unwrap() else {
                panic!("unknown test callee")
            };
            assert_eq!(src.text(*name).unwrap(), "atomic_add");
            let [_, increment] = src.vector(event.args).unwrap() else {
                panic!("expected atomic_add arguments")
            };
            let ("I32", [n]) = src.app(*increment).unwrap() else {
                panic!("expected increment")
            };
            let old = counter.fetch_add(src.number(*n).unwrap().try_into().unwrap(), Ordering::SeqCst);
            values.insert((event.id, 0), old);
        }
        let ("Tuple", [_, fields]) = src.app(plan.result).unwrap() else {
            panic!("expected returned pair")
        };
        let result: Vec<_> = src
            .vector(*fields)
            .unwrap()
            .iter()
            .map(|field| {
                let ("Result", [id, slot]) = src.app(*field).unwrap() else {
                    panic!("expected atomic result")
                };
                values[&(*id, src.usize(*slot).unwrap())]
            })
            .collect();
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
                next_event: 0,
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
        let src = Decode(&dag, &arena, &graph);
        assert_eq!(src.app(root).unwrap(), (*head, &[][..]));
        assert_eq!(src.ty(root).unwrap(), ty);
    }
}
