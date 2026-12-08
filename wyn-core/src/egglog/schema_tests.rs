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
fn lane_independence_requires_every_callback_and_serial_iteration_accepts_either() {
    let mut graph = EGraph::default();
    let program = concat!(
        include_str!("schema.egg"),
        "\n",
        include_str!("physical_plan.egg"),
        include_str!("tests/parallel_maps.egg")
    );
    graph.parse_and_run_program(None, program).unwrap();
}

#[test]
fn map_row_shape_can_depend_on_a_capture_but_not_a_second_indexed_input() {
    let mut graph = EGraph::default();
    let program = concat!(
        include_str!("schema.egg"),
        "\n",
        include_str!("physical_plan.egg"),
        "\n",
        include_str!("loop_dependencies.egg"),
        include_str!("row_shapes.egg"),
        "\n",
        include_str!("tests/map_row_shape.egg")
    );
    graph.parse_and_run_program(None, program).unwrap();
}
