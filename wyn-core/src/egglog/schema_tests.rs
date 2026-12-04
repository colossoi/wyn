use egglog_engine::EGraph;

#[test]
fn standalone_constant_folding() {
    use egglog_engine::CommandOutput;
    let mut graph = EGraph::default();
    let program = concat!(
        include_str!("schema.egg"),
        "\n",
        include_str!("tests/constant_folding.egg")
    );
    let output = graph.parse_and_run_program(None, program).unwrap();
    let Some(CommandOutput::ExtractBest(dag, _, term)) = output.last() else {
        panic!("expected an extracted entry");
    };
    assert_eq!(dag.to_string(*term), "(I32 5)");
}

#[test]
fn maps_require_lane_independent_callbacks() {
    let mut graph = EGraph::default();
    let program = concat!(
        include_str!("schema.egg"),
        "\n",
        include_str!("tests/parallel_maps.egg")
    );
    graph.parse_and_run_program(None, program).unwrap();
}
