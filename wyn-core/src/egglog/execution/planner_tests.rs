use super::*;

#[test]
fn reducer_state_index_separates_operations_and_preserves_each_clause() {
    let mut graph = Graph::default();
    crate::egglog::memory::load(&mut graph).unwrap();
    graph.parse_and_run_program(None, r#"
        (set (ValueType (ValueId 0)) (ScalarInfo (ScalarElement (I32))))
        (set (ValueType (ValueId 1)) (ScalarInfo (ScalarElement (I32))))
        (ReducerState (OperationId 0) 0 0 (RegionId 0) (ValueNameRef (ValueId 0)) (ValueNameRef (ValueId 1)))
        (ReducerState (OperationId 0) 1 0 (RegionId 0) (ValueNameRef (ValueId 0)) (ValueNameRef (ValueId 1)))
        (ReducerState (OperationId 1) 0 -1 (RegionId 0) (ValueNameRef (ValueId 0)) (ValueNameRef (ValueId 1)))
    "#).unwrap();
    let query = Query(&graph);
    let first = query.constructor("OperationId", 0_i64).unwrap().unwrap();
    let second = query.constructor("OperationId", 1_i64).unwrap().unwrap();
    let states = index_reducer_states(query).unwrap();
    assert_eq!(states.len(), 2);
    assert_eq!(reducer_state_bytes(query, &states[&first]).unwrap(), 8);
    assert_eq!(reducer_state_bytes(query, &[]).unwrap(), 0);
    assert!(reducer_state_bytes(query, &states[&second])
        .unwrap_err()
        .to_string()
        .contains("negative reducer state slot"));
}

#[test]
fn loop_scan_candidates_require_direct_containment_and_static_positive_extent() {
    let cases = [
        ("direct", 1, 2, "InvocationLocal", "16", 1, true),
        ("nested loop", 9, 2, "InvocationLocal", "16", 1, false),
        ("nested scan", 1, 9, "InvocationLocal", "16", 1, false),
        (
            "device scan",
            1,
            2,
            "DeviceKernel (AutomaticGrid)",
            "16",
            1,
            false,
        ),
        ("empty", 1, 2, "InvocationLocal", "0", 1, false),
        ("negative", 1, 2, "InvocationLocal", "-1", 1, false),
        ("rank two", 1, 2, "InvocationLocal", "16", 2, false),
        ("dynamic", 1, 2, "InvocationLocal", "dynamic", 1, false),
    ];
    for (label, loop_region, scan_region, execution, size, rank, expected) in cases {
        let extent = if size == "dynamic" {
            String::new()
        } else {
            format!("(set (StaticIndex (IndexConstant 16)) {size})")
        };
        let mut graph = crate::egglog::test_graph::fixture(
            &[(0, Code::Parallel), (1, Code::WhileLoop), (2, Code::Parallel)],
            &format!(
                r#"
                (set (OperationExecution (OperationId 0)) (DeviceKernel (AutomaticGrid)))
                (set (FixtureRegion (OperationId 0)) (RegionId 0))
                (set (FixtureRegion (OperationId 1)) (RegionId {loop_region}))
                (set (FixtureRegion (OperationId 2)) (RegionId {scan_region}))
                (set (FixtureOrder (OperationId 0)) 0)
                (set (FixtureOrder (OperationId 1)) 0)
                (set (FixtureOrder (OperationId 2)) 0)
                (set (FixtureControlRegion (OperationId 0) 0) (RegionId 1))
                (set (FixtureControlRegion (OperationId 1) 0) (RegionId 2))
                (set (FixtureResultCount (OperationId 0)) 1)
                (set (FixtureResultKindOf (OperationId 0) 0) (Collected))
                (set (FixtureOperationDomain (OperationId 0)) (DomainId 0))
                (set (FixtureDomainRank (DomainId 0)) 1)
                (set (FixtureOperationDomain (OperationId 2)) (DomainId 2))
                (set (FixtureDomainRank (DomainId 2)) {rank})
                (set (FixtureDomainExtent (DomainId 2) 0) (IndexConstant 16))
                (set (OperationExecution (OperationId 2)) ({execution}))
                (set (FixtureOutput (OperationId 2) 0) (ValueNameRef (ValueId 0)))
                (set (FixtureOutput (OperationId 2) 1) (ValueNameRef (ValueId 1)))
                (set (FixtureOutputRole (OperationId 2) 0) (TotalOutput))
                (set (FixtureOutputRole (OperationId 2) 1) (PrefixOutput))
                (ResultOrigin (ValueNameRef (ValueId 0)) (OperationId 2) 0)
                (ResultOrigin (ValueNameRef (ValueId 1)) (OperationId 2) 1)
                {extent}
            "#
            ),
        )
        .unwrap();
        crate::egglog::planning::load_execution(&mut graph).unwrap();
        graph.parse_and_run_program(None, "(run-schedule (saturate execution-features))").unwrap();
        assert!(Query(&graph).first("WorkgroupLoopScan").unwrap().is_none());
        graph
            .parse_and_run_program(
                None,
                "(SelectedDispatch (OperationId 0)) (run-schedule (saturate execution-features))",
            )
            .unwrap();
        let query = Query(&graph);
        assert_eq!(
            query.first("WorkgroupLoopScan").unwrap().is_some(),
            expected,
            "{label}"
        );
        if expected {
            let candidate = query.first("WorkgroupLoopScan").unwrap().unwrap();
            assert_eq!(query.value_to_base::<i64>(candidate[4]), 16);
            assert!(query.flag("WorkgroupLoopSafe", candidate[0]).unwrap());
            graph.parse_and_run_program(None, "(set (KernelPredicated (OperationId 2)) true) (run-schedule (saturate execution-features))").unwrap();
            assert!(!Query(&graph).flag("WorkgroupLoopSafe", candidate[0]).unwrap());
        }
    }
}
