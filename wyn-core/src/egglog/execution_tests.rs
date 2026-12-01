use super::Planner;
use crate::egglog::dataflow::ir::{self, Code};
use crate::egglog::graph::Graph;
use crate::egglog::memory;
use crate::egglog::query::Query;

fn graph(grid: &str, rank: i64) -> Graph {
    let mut graph = Graph::default();
    memory::load(&mut graph).unwrap();
    graph.update(|mut sink| Ok(ir::operation(&mut sink, 0, Code::Parallel, &[]))).unwrap().unwrap();
    crate::egglog::test_graph::facts_with_positions(
        &mut graph,
        &format!(
            r#"
        (let name (FunctionId 0 "main"))
        (set (FixtureFunctionRoot name) (RegionId 0)) (set (FixtureEntryOrder name) 0)
        (set (FixtureRegion (OperationId 0)) (RegionId 0)) (set (FixtureOrder (OperationId 0)) 0)
        (set (OperationExecution (OperationId 0)) (DeviceKernel {grid}))
        (set (OperationWidth (OperationId 0)) 128)
        (set (FixtureOperationDomain (OperationId 0)) (DomainId 0)) (set (FixtureDomainRank (DomainId 0)) {rank})
    "#
        ),
    )
    .unwrap();
    graph
}

#[test]
fn emitted_dispatches_reference_the_authoritative_statements() {
    let mut graph = graph("(AutomaticGrid)", 1);
    let states = super::prepare_reducer_states(&mut graph).unwrap();
    let mut planner = Planner::default();
    let execution = planner.plan_dispatches(Query(&graph), &states).map(|()| planner.into_inner()).unwrap();
    let query = Query(&graph);
    let stages = execution.dispatches.keys().copied().collect::<Vec<_>>();
    assert_eq!(stages.len(), 1);
    let selected = query.required("OperationExecution", stages[0]).unwrap();
    let kernel = query.fields("DeviceKernel", selected).unwrap();
    assert!(query.enode("AutomaticGrid", kernel[0]).unwrap().is_some());
    let function = query.0.entries()[0].0;
    let root = query.0.function_root(function).unwrap();
    assert_eq!(query.operations(root).unwrap(), stages);
    let dispatch = execution.dispatch(stages[0]).unwrap();
    assert_eq!(dispatch.local_size, (128, 1, 1));
    assert!(
        dispatch.groups.is_none(),
        "derive group counts during SSA emission"
    );
    assert_eq!(
        dispatch.width.get(),
        dispatch.local_size.0 * dispatch.local_size.1 * dispatch.local_size.2
    );
}

#[test]
fn malformed_grids_are_rejected_during_interface_readout() {
    for (grid,expected) in [
        ("(AutomaticGrid)","automatic dispatch requires an iteration axis"),
        ("(Grid3D (vec-of (IndexConstant 1) (IndexConstant 1) (IndexConstant 1)) (vec-of (IndexConstant 0) (IndexConstant 1) (IndexConstant 1)))","invalid workgroup size"),
        ("(Grid3D (vec-of (IndexConstant 1) (IndexConstant 1) (IndexConstant 1)) (vec-of (IndexConstant 32)))","three dimensions"),
    ] {
        let mut graph=graph(grid,0);
        let states = super::prepare_reducer_states(&mut graph).unwrap();
        let mut planner = Planner::default();
        let Err(error)=planner.plan_dispatches(Query(&graph), &states).map(|()| planner.into_inner()) else {panic!("accepted {grid}");};
        assert!(error.to_string().contains(expected),"{error}");
    }
}

#[test]
fn direct_execution_facts_preserve_absence_flags_and_checked_widths() {
    let mut graph = Graph::default();
    memory::load(&mut graph).unwrap();
    crate::egglog::planning::load_execution(&mut graph).unwrap();
    graph.parse_and_run_program(None, r#"(let value (ValueId 42)) (FunctionId 0 "main")"#).unwrap();
    let query = Query(&graph);
    let value = query.constructor("ValueId", 42_i64).unwrap().unwrap();
    let function = query.constructor("FunctionId", (0_i64, "main")).unwrap().unwrap();
    assert_eq!(query.static_count(value).unwrap(), None);
    assert_eq!(query.outer_capacity(value).unwrap(), None);
    assert!(!query.return_only_collection(value).unwrap());
    assert!(!query.host_input_length(value).unwrap());
    assert_eq!(query.output_copy_width(function).unwrap(), None);

    graph
        .parse_and_run_program(
            None,
            r#"
        (set (LogicalOuterCount value) (IndexConstant 7))
        (set (StaticIndex (IndexConstant 7)) 7)
        (set (OuterCapacity value) 12)
        (set (ReturnOnlyCollection value) true)
        (HostInputLength value)
        (set (ParallelPublicationWidth (FunctionId 0 "main")) -1)
    "#,
        )
        .unwrap();
    let query = Query(&graph);
    assert_eq!(query.static_count(value).unwrap(), Some(7));
    assert_eq!(query.outer_capacity(value).unwrap(), Some(12));
    assert!(query.return_only_collection(value).unwrap());
    assert!(query.host_input_length(value).unwrap());
    assert!(query
        .output_copy_width(function)
        .unwrap_err()
        .to_string()
        .contains("invalid output copy workgroup size"));

    graph.parse_and_run_program(None, "(set (ReturnOnlyCollection value) false)").unwrap();
    assert!(!Query(&graph).return_only_collection(value).unwrap());
}
