use egglog_engine::EGraph;

#[test]
fn group_placement_accounts_for_order_and_nested_value_inputs() {
    let mut graph = EGraph::default();
    for source in [
        include_str!("schema.egg"),
        include_str!("loop_dependencies.egg"),
        include_str!("planning_bodies.egg"),
        include_str!("value_reads.egg"),
        include_str!("execution_groups.egg"),
        r#"
        (let $fixture-op (ConvertTo (TyI32)))
        (let $fixture-types (vec-of (TyI32)))
        (let $fixture-input (Eval (Ev 0) $fixture-op (vec-of (I32 1)) $fixture-types (set-empty)))
        (let $fixture-first (Eval (Ev 1) $fixture-op (vec-of (Result (Ev 0) 0)) $fixture-types (set-empty)))
        (let $fixture-outside (Eval (Ev 2) $fixture-op (vec-of (Add (TyI32) (Result (Ev 1) 0) (I32 1))) $fixture-types (set-empty)))
        (let $fixture-last (Eval (Ev 3) $fixture-op (vec-of (Result (Ev 0) 0)) $fixture-types (set-empty)))
        (let $fixture-events (set-of $fixture-input $fixture-first $fixture-outside $fixture-last))
        (let $fixture-shortcut (MustPrecede (Ev 1) (Ev 3)))
        (let $fixture-ready (MustPrecede (Ev 0) (Ev 1)))
        (let $fixture-members (set-of (Ev 1) (Ev 3)))

        ; The outside event may still execute after the contracted group.
        (let $fixture-legal (RegionDef $fixture-events (set-of $fixture-ready $fixture-shortcut) (Result (Ev 3) 0) (set-empty)))
        (GroupPlacement $fixture-legal $fixture-members (Ev 1))

        ; A possible value edge cannot prove that the shared input is ready.
        (let $fixture-value-only (RegionDef $fixture-events (set-of $fixture-shortcut) (Result (Ev 3) 0) (set-empty)))
        (GroupPlacement $fixture-value-only $fixture-members (Ev 1))

        ; The same shortcut also exists here, but placing the group first
        ; would move the last member across a required outside evaluation.
        (let $fixture-ordered (RegionDef $fixture-events (set-of $fixture-ready $fixture-shortcut (MustPrecede (Ev 2) (Ev 3))) (Result (Ev 3) 0) (set-empty)))
        (GroupPlacement $fixture-ordered $fixture-members (Ev 1))

        ; A result used inside a callback imposes the same dependency.
        (let $fixture-body (RegionDef (set-empty) (set-empty) (Result (Ev 2) 0) (set-empty)))
        (let $fixture-callback (Lambda (TyI32) (vec-empty) $fixture-body))
        (let $fixture-captured (Eval (Ev 4) (Screma (OuterLength (Result (Ev 0) 0)) (vec-of (Result (Ev 0) 0))
                 (vec-of (InvokeLane (FullDomain) $fixture-callback (vec-of (IndexedElement 0))))
                 (vec-empty) (vec-of (WriteEach (FullDomain) (FromLane (StepValue 0))))) (vec-empty) $fixture-types (set-empty)))
        (let $fixture-with-capture (RegionDef (set-of $fixture-input $fixture-first $fixture-outside $fixture-captured)
                                  (set-of $fixture-ready (MustPrecede (Ev 1) (Ev 4))) (Result (Ev 4) 0) (set-empty)))
        (GroupPlacement $fixture-with-capture (set-of (Ev 1) (Ev 4)) (Ev 1))

        ; Neither equivalent body supplies both ordering edges.
        (let $fixture-prefix (RegionDef $fixture-events (set-of $fixture-ready) (Result (Ev 1) 0) (set-empty)))
        (let $fixture-suffix (RegionDef $fixture-events (set-of $fixture-shortcut) (Result (Ev 1) 0) (set-empty)))
        (union $fixture-prefix $fixture-suffix)
        (GroupPlacement $fixture-prefix $fixture-members (Ev 1))
        (run-schedule (saturate loop-dependencies))
        "#,
        include_str!("active_dependencies.egg"),
        r#"
        (run-schedule (saturate active-dependencies) execution-group-demand (saturate planning-bodies)
                      (saturate (seq execution-group-legality value-reads)) execution-group-selection)
        (check (= true (PlanningBodyConflict $fixture-prefix)))
        (check (CanPlaceGroupAt $fixture-legal $fixture-members (Ev 1)))
        "#,
    ] {
        graph.parse_and_run_program(None, source).unwrap();
    }
    assert_eq!(graph.get_size("CanPlaceGroupAt"), 1);
}
