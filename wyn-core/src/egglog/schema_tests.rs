use egglog_engine::EGraph;

#[test]
fn host_row_layout_only_changes_the_exported_region() {
    let program = concat!(
        include_str!("schema.egg"),
        include_str!("collection_semantics.egg"),
        include_str!("loop_dependencies.egg"),
        include_str!("value_reads.egg"),
        include_str!("output_layout.egg"),
        include_str!("tests/output_layout.egg")
    );
    EGraph::default().parse_and_run_program(None, program).unwrap();
}

#[test]
fn standalone_constant_folding() {
    use egglog_engine::CommandOutput;
    let mut graph = EGraph::default();
    let program = concat!(
        include_str!("schema.egg"),
        include_str!("tests/constant_folding.egg")
    );
    let output = graph.parse_and_run_program(None, program).unwrap();
    let Some(CommandOutput::ExtractBest(dag, _, term)) = output.last() else {
        panic!("expected an extracted entry");
    };
    assert_eq!(dag.to_string(*term), "(I32 5)");
}

#[test]
fn lane_independence_requires_every_callback() {
    let mut graph = EGraph::default();
    let program = concat!(
        include_str!("schema.egg"),
        include_str!("collection_semantics.egg"),
        include_str!("lane_independence.egg"),
        include_str!("tests/parallel_maps.egg")
    );
    graph.parse_and_run_program(None, program).unwrap();
}

#[test]
fn map_row_shape_can_depend_on_a_capture_but_not_a_second_indexed_input() {
    let mut graph = EGraph::default();
    let program = concat!(
        include_str!("schema.egg"),
        include_str!("collection_semantics.egg"),
        include_str!("loop_dependencies.egg"),
        include_str!("row_shapes.egg"),
        include_str!("tests/map_row_shape.egg")
    );
    graph.parse_and_run_program(None, program).unwrap();
    assert!(graph.get_function("IterationSpace").is_none());
    assert!(graph.get_function("FixedValueStorage").is_none());
}

fn check_publication_facts(fixture: &str) {
    let program = concat!(
        include_str!("schema.egg"),
        include_str!("collection_semantics.egg"),
        include_str!("loop_dependencies.egg"),
        include_str!("row_shapes.egg"),
        include_str!("array_shapes.egg"),
        include_str!("integer_bounds.egg")
    );
    let mut graph = EGraph::default();
    for source in [
        program,
        include_str!("loop_parameters.egg"),
        super::phases::CANDIDATES,
        super::phases::STORAGE,
        fixture,
    ] {
        graph.parse_and_run_program(None, source).unwrap();
    }
}

#[test]
fn physical_loop_edges_use_the_selected_writer() {
    check_publication_facts(include_str!("tests/physical_merge.egg"));
}

#[test]
fn loop_scratch_requires_a_bounded_writer_even_with_equal_result_dimensions() {
    check_publication_facts(include_str!("tests/loop_scratch.egg"));
}

#[test]
fn allocations_bound_device_choices_and_split_publications() {
    check_publication_facts(include_str!("tests/allocation_axes.egg"));
}

#[test]
fn nested_storage_obeys_result_lifetime_and_requires_every_axis() {
    check_publication_facts(include_str!("tests/nested_storage.egg"));
}

#[test]
fn workgroup_cost_counts_all_stored_axes() {
    check_publication_facts(include_str!("tests/scratch_words.egg"));
}

#[test]
fn conditional_launch_requires_distinct_lengths_after_clamping() {
    check_publication_facts(include_str!("tests/conditional_launch.egg"));
}

#[test]
fn forwarding_an_entry_view_can_elide_only_its_own_dispatch() {
    check_publication_facts(concat!(
        include_str!("value_reads.egg"),
        include_str!("selected_regions.egg"),
        include_str!("entry_backing.egg"),
        include_str!("tests/entry_backing.egg")
    ));
}

#[test]
fn selected_workgroup_budget_spills_only_fields_that_do_not_fit() {
    let program = concat!(
        include_str!("selected_regions.egg"),
        include_str!("tests/selected_storage.egg")
    );
    EGraph::default().parse_and_run_program(None, program).unwrap();
}

#[test]
fn cooperative_schedule_selects_complete_pass_sequences() {
    let program = concat!(
        include_str!("selected_regions.egg"),
        r#"
        (WitnessCarry 10 1 3 0 256 1)
        (WitnessCarry 11 2 4 1 256 1)
        (WitnessCarry 12 3 5 0 256 17)
        (WitnessCarry 13 4 6 1 256 17)
        (run-schedule (saturate selected-launches))
        (check (= (CarryPasses 1 0) (TilePipeline (NoPartials) (vec-of (OneGroup (WholeTile))))))
        (check (= (CarryPasses 1 1) (TilePipeline (NoPartials) (vec-of (OneGroup (WholeTile))))))
        (check (= (CarryPasses 17 0) (TilePipeline (OnePartialPerGroup) (vec-of (GroupGrid (ChunkTotals)) (OneGroup (FoldTotals))))))
        (check (= (CarryPasses 17 1) (TilePipeline (OnePartialPerGroup) (vec-of (GroupGrid (ChunkTotals)) (OneGroup (PrefixTotals)) (GroupGrid (ScanWithGroupPrefix))))))
    "#
    );
    EGraph::default().parse_and_run_program(None, program).unwrap();
}

#[test]
fn loop_merge_operands_precede_storage_planning() {
    let mut graph = EGraph::default();
    graph.parse_and_run_program(None, super::phases::SCHEMA).unwrap();
    graph.parse_and_run_program(None, include_str!("tests/merge_parameters.egg")).unwrap();
    assert!(graph.get_function("LoopStorageFor").is_none());
}
