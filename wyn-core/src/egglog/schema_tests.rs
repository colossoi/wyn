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
fn soac_fusion_binds_each_consumer_input_to_its_producer_field() {
    let program = concat!(
        include_str!("schema.egg"),
        include_str!("collection_semantics.egg"),
        include_str!("loop_dependencies.egg"),
        include_str!("tests/dense_columns.egg")
    );
    let (input, checks) = program.split_once("; CHECKS").unwrap();
    let mut graph = EGraph::default();
    graph.parse_and_run_program(None, input).unwrap();
    super::fusion::run(&mut graph).unwrap();
    graph.parse_and_run_program(None, checks).unwrap();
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
        include_str!("loop_parameters.egg"),
        include_str!("integer_bounds.egg")
    );
    let mut graph = EGraph::default();
    for source in [
        program,
        include_str!("scalar_safety.egg"),
        super::phases::CANDIDATES,
        super::phases::STORAGE,
        fixture,
    ] {
        graph.parse_and_run_program(None, source).unwrap();
    }
}

#[test]
fn physical_loop_edges_use_the_selected_writer() {
    check_publication_facts(concat!(
        include_str!("double_buffer.egg"),
        include_str!("tests/physical_merge.egg")
    ));
}

fn schedule_fixture(source: &str) -> super::Program<super::Scheduled> {
    use super::*;
    let tlc = crate::compile_thru_tlc(source).unwrap();
    let imported = from_tlc(&tlc).unwrap();
    let placed = place(
        optimize(fuse(imported).unwrap()).unwrap(),
        crate::PipelineTopologyPolicy::AllowGenerated,
    )
    .unwrap();
    schedule(placed).unwrap()
}

#[test]
fn sinking_checks_execution_guards_and_discardability_independently() {
    let program = concat!(
        include_str!("schema.egg"),
        include_str!("scalar_safety.egg"),
        include_str!("loop_dependencies.egg"),
        include_str!("loop_guarded.egg"),
        include_str!("tests/guarded_loops.egg")
    );
    EGraph::default().parse_and_run_program(None, program).unwrap();
}

#[test]
fn certified_motion_preserves_nested_guards() {
    let program = concat!(
        include_str!("schema.egg"),
        include_str!("scalar_safety.egg"),
        include_str!("tests/certified_motion.egg")
    );
    EGraph::default().parse_and_run_program(None, program).unwrap();
}

#[test]
fn repeated_ranges_require_a_nonempty_domain() {
    for source in [
        "entry f(xs:[]i32,p:i32) []i32 = map(|x| x+length(iota(12/p)),xs)",
        "entry f(n:i32,p:i32) i32 = loop s=0 for _i<n do s+length(iota(12/p))",
    ] {
        let mut program = schedule_fixture(source);
        super::phases::plan_baseline_storage(&mut program).unwrap();
        program
            .graph
            .parse_and_run_program(
                None,
                r#"
            (check (ComputeEntryRegion name r)
                   (CheckRange r (Guard (BinaryValue (TyBool) (Binary ">") n (I32 0))
                        (BinaryValue (TyI32) (Binary "/") (I32 12) divisor) (I32 0))))
            (fail (check (ComputeEntryRegion name r) (CheckRange r (BinaryValue t (Binary "/") a b))))
        "#,
            )
            .unwrap();
    }
}

#[test]
fn callback_range_keeps_both_execution_guards() {
    let mut program = schedule_fixture(
        "entry f(xs:[]i32,flag:i32,p:i32) []i32 =
            map(|x| x+(if flag>0 then length(iota(12/p)) else 0),xs)",
    );
    super::phases::plan_baseline_storage(&mut program).unwrap();
    program
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (ComputeEntryRegion name r)
               (CheckRange r (Guard (BinaryValue (TyBool) (Binary ">") n (I32 0))
                  (Guard (BinaryValue (TyBool) (Binary ">") (Param flag t) (I32 0))
                         (BinaryValue t (Binary "/") (I32 12) (Param p t)) (I32 0)) (I32 0))))
    "#,
        )
        .unwrap();
}

#[test]
fn lane_dependent_ranges_stay_in_the_callback() {
    let mut program = schedule_fixture("entry f(xs:[]i32) []i32 = map(|x| x+length(iota(12/x)),xs)");
    super::phases::plan_baseline_storage(&mut program).unwrap();
    program
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (Certified body x (RangeSize scope)))
        (fail (check (ComputeEntryRegion name r) (CheckRange r h)))
    "#,
        )
        .unwrap();
}

#[test]
fn host_counts_require_a_proof_before_speculation() {
    let mut program = schedule_fixture("entry main(x:i32) i32=x");
    program
        .graph
        .parse_and_run_program(
            None,
            r#"
        (let $arg (Param (Sym 50001) (TyI32)))
        (HostParameter (Sym 50001))
        (let $masked (BinaryValue (TyI32) (Binary "&") $arg (I32 7)))
        (let $half (BinaryValue (TyI32) (Binary "/") $masked (I32 2)))
        (let $unknown (BinaryValue (TyI32) (Binary "/") (I32 12) $arg))
        (let $nested (Add (TyI32) $unknown (I32 1)))
        (let $shift (BinaryValue (TyI32) (Binary "<<") $arg (I32 99)))
        (let $cast (ScalarCast (TyI32) (F32 0)))
        (CountOperand $half) (CountOperand $nested) (CountOperand $shift) (CountOperand $cast)
        (run-schedule (saturate (seq value-types array-shapes scalar-planning integer-bounds)))
        (check (= h (EntryCount $half)))
        (check (= h (HostCount $nested)))
        (fail (check (= h (EntryCount $nested))))
        (check (= h (HostCount $shift)))
        (fail (check (= h (EntryCount $shift))))
        (check (= h (HostCount $cast)))
        (fail (check (= h (EntryCount $cast))))
    "#,
        )
        .unwrap();
}

#[test]
fn unconditional_unsigned_range_uploads_its_width() {
    let mut program = schedule_fixture("entry unsigned_range(n:u32) []u32=map(|i:u32|i+1u32,0u32..<n)");
    super::phases::plan_baseline_storage(&mut program).unwrap();
    program
        .graph
        .parse_and_run_program(None, "(check (= (HostSizedWidth h) (SelectedDomain op)))")
        .unwrap();
}

#[test]
fn inactive_branch_does_not_upload_an_unguarded_division() {
    // Uploads run unconditionally, even when only the other arm is taken.
    let mut program = schedule_fixture(
        "entry f(xs:[]i32,ys:[]i32,p:i32) i32 =
         let a = if p>0 then map(|x|x*x,iota(length(xs)/p)) else map(|y|y+1,ys)
         in length(a)+a[0]",
    );
    super::phases::plan_baseline_storage(&mut program).unwrap();
    program
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (BranchDestination (Choose a b) site))
        (check (= (HostSizedWidth (Guard c (BinaryValue t (Binary "/") n (Param p tp)) (I32 0)))
                  (SelectedDomain op)))
        (fail (check (= (HostSizedWidth (BinaryValue t (Binary "/") n (Param p tp)))
                        (SelectedDomain op))))
    "#,
        )
        .unwrap();
}

#[test]
fn mixed_conditional_selects_an_array_writer_and_an_independent_length() {
    let mut scheduled = schedule_fixture(include_str!(
        "../../../tests/compiler/cases/memory_ir_dead_elements.wyn"
    ));
    scheduled
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (SelectedEntryResult "computed_width" r rv outs)
               (WitnessMember r m id arity site)
               (WitnessSelectedOp m (OperationId (Choose a b)))
               (= axes (BranchShape (Choose a b) site 0)))
        (check (SelectedEntryResult "nested_pair" r rv outs)
               (WitnessMember r m id 4 site)
               (WitnessSelectedOp m (OperationId (Choose a b)))
               (BranchDestination (Choose a b) site))
        (check (SelectedEntryResult "index_swap" r rv outs)
               (WitnessMember r m id arity site)
               (WitnessSelectedOp m (OperationId (Choose a b)))
               (= false (NeedsBlock (Result (Ev site) 0)))
               (= false (NeedsBlock (Result (Ev site) 1))))
        (check (SelectedEntryResult "captured_index" r rv outs)
               (WitnessMember r m id arity site)
               (WitnessSelectedOp m (OperationId (Choose a b)))
               (= false (NeedsBlock (Result (Ev site) 0))))
        (check (SelectedEntryResult "indexed_width" r rv outs)
               (WitnessMember r m id arity site)
               (WitnessSelectedOp m (OperationId (Choose a b)))
               (= axes (BranchShape (Choose a b) site 0))
               (= (Guard c (InputElement xs 0) (InputElement ys 0)) (vec-get axes 0)))
        (check (SelectedEntryResult "divided_width" r rv outs)
               (WitnessMember r m id arity site)
               (WitnessSelectedOp m (OperationId (Choose a b)))
               (= axes (BranchShape (Choose a b) site 0)))
        (check (SelectedEntryResult "index_and_map" r rv outs)
               (WitnessMember r m id arity site)
               (WitnessSelectedOp m (OperationId (Choose a b)))
               (= true (NeedsBlock (Result (Ev site) 0))))
        (check (SelectedEntryResult "other_length" r (Add t v (Result (Ev site) 2)) outs)
               (WitnessMember r m id 3 site)
               (WitnessSelectedOp m (OperationId (Choose yes no)))
               (BranchDestination (Choose yes no) site)
               (RegularArrayType (TypeOf (Result (Ev site) 0))))
        (check (SelectedEntryResult "filtered_branch" r rv outs)
               (WitnessMember r m id 1 site)
               (WitnessSelectedOp m (OperationId (Choose a b)))
               (= axes (BranchShape (Choose a b) site 0)))
        (check (SelectedEntryResult "pair_branch" r rv outs)
               (WitnessMember r m id 4 site)
               (WitnessSelectedOp m (OperationId (Choose a b)))
               (= xs (BranchShape (Choose a b) site 0))
               (= ys (BranchShape (Choose a b) site 1)))
        (check (SelectedEntryResult "read_branch" r rv outs)
               (WitnessMember r m id 3 site)
               (WitnessSelectedOp m (OperationId (Choose a b)))
               (BranchDestination (Choose a b) site))
    "#,
        )
        .unwrap();
}

#[test]
fn fused_columns_are_selected_before_ssa() {
    let mut scheduled = schedule_fixture(include_str!(
        "../../../tests/compiler/cases/dense_column_fusion.wyn"
    ));
    scheduled
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (SelectedEntryResult "reversed" root result outs)
               (= (GridStride width 64) (WitnessStagePlan root))
               (= 1 (set-length (WitnessSites root)))
               (WitnessMember root member id 2 site)
               (SelectedEntryOutput "reversed" root 0 (Result (Ev site) 1) t)
               (SelectedEntryOutput "reversed" root 1 (Result (Ev site) 0) u))"#,
        )
        .unwrap();
    let first = "(RowField (StepValue 0) 0)";
    let second = "(RowField (StepValue 0) 1)";
    for (name, steps, results) in [
        ("chain", 3, vec!["(StepValue 2)"]),
        ("keep_column", 2, vec![second, "(StepValue 1)"]),
        ("one_column", 2, vec!["(RowField (StepValue 1) 1)"]),
        (
            "branches",
            4,
            vec!["(StepValue 3)", first, second, "(StepValue 1)", "(StepValue 2)"],
        ),
    ] {
        let count = results.len();
        let outputs = results
            .iter()
            .enumerate()
            .map(|(i, lane)| {
                format!(
                    r#"(SelectedEntryOutput "{name}" root {i} (Result (Ev site) slot{i}) ty{i})
                (= (vec-get pubs slot{i}) (WriteEach (FullDomain) (FromLane {lane})))"#
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        let check = format!(
            r#"(check (SelectedEntryResult "{name}" root result outs)
                (= (GridStride width 64) (WitnessStagePlan root))
                (= 1 (set-length (WitnessSites root)))
                (WitnessMember root member id arity site)
                (WitnessSelectedOp member (OperationId (Screma w inputs calls (vec-empty) pubs)))
                (= 1 (vec-length inputs)) (= {steps} (vec-length calls))
                (= {count} (vec-length pubs)) {outputs})"#
        );
        scheduled.graph.parse_and_run_program(None, &check).unwrap();
    }
}

#[test]
fn soac_subgraphs_preserve_scheduled_uses_and_order() {
    let mut scheduled = schedule_fixture(include_str!("../../../tests/compiler/cases/soac_subgraphs.wyn"));
    scheduled
        .graph
        .parse_and_run_program(
            None,
            r#"
        (relation SelectedTraversal (i64 i64 i64 i64))
        (rule ((WitnessMember r m id arity site) (WitnessSelectedOp m (OperationId (Screma w xs ss st ps))))
              ((SelectedTraversal r id (vec-length ss) (vec-length ps))))
        (run 1)
        (check (SelectedEntryResult "branches" r rv outs) (SelectedTraversal r a 4 2))
        (check (ComputeEntryRegion "branches" region)
               (FusionJoin region left right) (= 2 (set-length left)) (= 2 (set-length right))
               (FusionChoice region end (set-union left right) step))
        (check (SelectedEntryResult "late" r rv outs) (SelectedTraversal r a 2 2))
        (check (SelectedEntryResult "mixed" r rv outs) (SelectedTraversal r a 2 2)
               (= (GridStride w 64) (WitnessStagePlan r))
               (= 1 (set-length (WitnessSites r))) (WitnessMember r m a 2 site)
               (= 0 (OutputSlotFor r site i)) (= 1 (OutputSlotFor r site j)) (!= i j))
        (check (SelectedEntryResult "live_columns" r rv outs) (SelectedTraversal r a 2 2)
               (= (GridStride w 64) (WitnessStagePlan r))
               (= 1 (set-length (WitnessSites r))) (WitnessMember r m a 2 site)
               (= 0 (OutputSlotFor r site i)) (= 1 (OutputSlotFor r site j)) (!= i j))
        (check (SelectedEntryResult "repeated" r rv outs) (SelectedTraversal r a 2 2)
               (WitnessMember r m a 2 site) (= 0 (OutputSlotFor r site i))
               (SelectedEntryOutput "repeated" r 2 (Result (Ev site) i) t))
        (check (SelectedEntryResult "read_return" r rv outs) (SelectedTraversal r a 2 2))
        (check (SelectedEntryResult "suffix" r rv outs)
               (SelectedTraversal r a 1 1) (SelectedTraversal r bc 2 1)
               (WitnessEdge r a read) (WitnessEdge r read bc))
        (check (SelectedEntryResult "partial" r rv outs) (SelectedTraversal r a 3 1))
        (check (SelectedEntryResult "diamond" r rv outs) (= 1 (set-length (WitnessSites r)))
               (SelectedTraversal r a 4 1))
        (check (SelectedEntryResult "interleaved" r rv outs) (= 4 (set-length (WitnessSites r)))
               (SelectedTraversal r c 2 1) (SelectedTraversal r d 2 1) (WitnessEdge r c d)
               (WitnessMember r x i ai si) (WitnessRead x c 0)
               (WitnessMember r y j aj sj) (WitnessRead y d 0) (WitnessEdge r i j))
        (check (SelectedEntryResult "interior" r rv outs) (= 3 (set-length (WitnessSites r)))
               (SelectedTraversal r m 2 1) (WitnessEdge r before m) (WitnessEdge r m after))
        (check (SelectedEntryResult "retained" r rv outs) (= 2 (set-length (WitnessSites r)))
               (SelectedTraversal r m 2 2) (WitnessEdge r before m) (WitnessMember r member m 2 site)
               (= 0 (OutputSlotFor r site i)) (= 1 (OutputSlotFor r site j)))
        (check (SelectedEntryResult "observed" r rv outs) (= 4 (set-length (WitnessSites r)))
               (SelectedTraversal r a 1 1) (SelectedTraversal r b 1 1)
               (WitnessEdge r a read) (WitnessEdge r read b)
               (WitnessMember r use read arity site) (WitnessRead use a 0))
        (check (SelectedEntryResult "fold" r rv outs) (= 2 (set-length (WitnessSites r)))
               (WitnessMember r m id arity site) (WitnessEdge r before id)
               (WitnessSelectedOp m (OperationId (Screma w xs ss st (vec-of (FinalValue 0)))))
               (= 1 (vec-length ss)) (= 1 (vec-length st)))
    "#,
        )
        .unwrap();
}

#[test]
fn row_loop_storage_is_selected_before_ssa() {
    use super::*;
    let mut scheduled = schedule_fixture(include_str!(
        "../../../tests/compiler/cases/loop_buffer_selection.wyn"
    ));
    assert!(scheduled.graph.get_function("PhysicalLoopFor").is_none());
    assert!(!scheduled.stage.0.physical.host_repeats.is_empty());
    assert!(!scheduled.stage.0.physical.repeat_dispatches.is_empty());
    for name in ["previous_indexed", "previous_only", "after_previous"] {
        let check = format!(
            r#"(check (SelectedEntryResult "{name}" root rv outs)
            (= (CountedRepeat s trips idx acc body fields) (HostRepeatFor root loop-id))
            (= fields (vec-of (Merge a xs b) (Merge b ys mapped)))
            (RepeatDispatch (LoopRegionId body) w mapped (AxisLength b 0) 64)
            (= 1 (set-length (WitnessSites (LoopRegionId body)))))"#
        );
        scheduled.graph.parse_and_run_program(None, &check).unwrap();
    }
    scheduled
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (SelectedEntryResult "dependent_loops" root rv outs)
               (= (CountedRepeat s t idx acc body fields) (HostRepeatFor root a))
               (= (CountedRepeat r u j p b (vec-of (Merge k x v) (Merge l y w))) (HostRepeatFor root c))
               (!= a c) (= x (ReturnedField s 0)) (= y (ReturnedField s 1)))
        (check (SelectedEntryResult "independent_loops" root rv outs) (= one (HostRepeatFor root a)) (= two (HostRepeatFor root b)) (!= a b))
        (check (= (CountedRepeat s trips idx acc body fields) (HostRepeatFor root loop-id))
               (= fields (vec-of (Merge a xs u) (Merge b ys v)))
               (RepeatDispatch (LoopRegionId body) k u (AxisLength a 0) 64)
               (RepeatDispatch (LoopRegionId body) j v (AxisLength b 0) 64) (!= k j))
        (check (= (CountedRepeat s trips idx acc body fields) (HostRepeatFor root loop-id))
               (RepeatDispatch (LoopRegionId body) k u (AxisLength a 0) 64)
               (RepeatDispatch (LoopRegionId body) j v (AxisLength u 0) 64)
               (!= j k))
        (check (SelectedEntryResult "after_previous" root rv outs) (= (CountedRepeat s trips idx acc body fields) (HostRepeatFor root loop-id))
               (= fields (vec-of (Merge a xs b) (Merge b ys mapped)))
               (RepeatDispatch (LoopRegionId body) w mapped (AxisLength b 0) 64) (= x (ReturnedField s 0)) (RepeatDispatch root j result (AxisLength x 0) 64))
        (fail (check (SelectedEntryResult "read_after_writer" root rv outs) (= repeat (HostRepeatFor root site))))
        "#,
        )
        .unwrap();
    let repeats = scheduled.stage.0.physical.host_repeats.clone();
    phases::plan_baseline_storage(&mut scheduled).unwrap();
    assert_eq!(scheduled.stage.0.physical.host_repeats, repeats);
    let baseline = scheduled.graph.get_size("BaselineLoopFor");
    scheduled
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (ScheduledDeviceLoop root n) (MemoryBackedge n body p incoming seed back rank)
               (DeviceAllocation n body block cap) (ResultView n back (ViewAt block (SlotNumber 0) dims)))
        (check (ArrayField n p seed forwarded out arena) (ArrayField n forwarded s b o arena)
               (ResultView n forwarded (ViewAt arena (BlockOf forwarded) dims)))
        (check (ArrayField n a seed0 back out0 arena) (ArrayField n b seed1 back out1 arena) (!= a b)
               (= back (Result (Ev w) 0)) (= offset (ReturnedBlock n back))
               (ResultView n back (ViewAt arena offset dims)))
    "#,
        )
        .unwrap();
    scheduled
        .graph
        .parse_and_run_program(
            None,
            concat!(
                include_str!("double_buffer.egg"),
                "(run-schedule inspect-loop-views (saturate double-buffer) (saturate pack-hoisted-blocks) apply-double-buffer)"
            ),
        )
        .unwrap();
    extract::plan_storage(&mut scheduled.graph, &mut scheduled.stage.0).unwrap();
    let mut planned = scheduled;
    for name in ["step_rows", "step_rows_index", "step_rows_map"] {
        let check = format!(
            r#"(check (SelectedEntryResult "{name}" entry rv outs)
            (WitnessMember entry m id arity site) (WitnessSelectedOp m (OperationId (Screma w xs steps states pubs)))
            (= (InvokeLane gate f args) (vec-get steps 0)) (ShapeCallbackBody f ps body)
            (ActiveRegionMember body ev) (= ev (Eval (Ev n) op operands ts (set-empty)))
            (WitnessMember root (LoopEventId ev) eid arity n) (MemoryBackedge n inner p current seed result 1)
            (= (MemoryLoop p pools initial merges views writers copies commits) (PhysicalLoopFor root n))
            (= merges (set-of (Merge current (SlotNumber 0) spare) (Merge spare (SlotNumber 1) current)))
            (= commits (set-empty)))"#
        );
        planned.graph.parse_and_run_program(None, &check).unwrap();
    }

    assert_eq!(planned.graph.get_size("PhysicalLoopFor"), baseline);
    planned
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (SelectedEntryResult "step_both" root rv outs)
               (= (MemoryLoop tree original entry fixed views writers copies before) (BaselineLoopFor root n))
               (= (MemoryLoop tree pools entry merges views writers copies after) (PhysicalLoopFor root n))
               (= 2 (set-length before)) (= after (set-empty)))
        (check (SelectedEntryResult "grow_row" root rv outs)
               (= plan (BaselineLoopFor root n)) (= plan (PhysicalLoopFor root n))
               (= plan (MemoryLoop p pools entry merges views (set-of (WriteBlock w arena spare)) copies
                                   (set-of (CopyView (ResultDescriptor back) (ViewAt arena current axes)))))
               (MemoryBackedge n body p current seed back 1)
               (set-contains merges (Merge (AxisLength p 0) (AxisLength seed 0) (AxisLength back 0))))
        (check (SelectedEntryResult "read_after_writer" root rv outs)
               (= (MemoryLoop tree original entry fixed views writers copies before) (BaselineLoopFor root n))
               (= (MemoryLoop tree pools entry merges views writers copies after) (PhysicalLoopFor root n))
               (= 2 (set-length before)) (= after (set-empty)) (= 1 (set-length copies))
               (set-contains original (BlockArray arena leaf 2 stride bounds))
               (set-contains original (BlockArray (BodyBlock arena spare) leaf 1 stride bounds))
               (= pools (set-of (BlockArray arena leaf 4 stride bounds)))
               (MergeParameter n (vec-of 1) seed p back out) (= cur (BlockOf p))
               (set-contains fixed (Merge cur init cur)) (set-contains merges (Merge cur init spare))
               (set-contains merges (Merge spare other cur)))
        (check (= (MemoryLoop tree alloc entry merges views writers copies commits) (PhysicalLoopFor root s))
               (= 2 (set-length entry)) (= 0 (set-length writers)))
        (check (= (MemoryLoop tree pools entry merges views writers copies commits) (PhysicalLoopFor root s))
               (set-contains pools (BlockArray arena leaf 6 stride axes))
               (= 2 (set-length writers)) (= 1 (set-length copies))
               (MergeParameter s (vec-of 0) seed0 p0 result out0)
               (MergeParameter s (vec-of 2) seed2 p2 result out2))
        (check (= (MemoryLoop tree pools entry merges views writers copies commits) (PhysicalLoopFor root s))
               (= 1 (set-length writers))
               (set-contains copies (CopyView (ViewAt arena (ChooseWord cond l r) dims) dest)))
        (check (= (MemoryLoop p pools entry merges views (set-of (WriteInto w dest)) copies commits) (PhysicalLoopFor root n)) (MemoryBackedge n body p incoming seed back rank)
               (= back (Result (Ev slice) 0)) (FullSliceSite slice) (!= slice w))
        (check (= (MemoryLoop p pools entry merges views (set-of (WriteInto w dest)) copies commits) (PhysicalLoopFor root n)) (AllocatedAt reg block w action)
               (= rid (LoopRegionId reg)) (WitnessMember rid m id 1 w) (WitnessSelectedOp m (OperationId (Choose yes no))))
        (check (= (MemoryLoop p pools entry merges views (set-of (WriteInto w dest)) copies commits) (PhysicalLoopFor root n)) (ScheduledDeviceLoop root n)
               (= commits (set-empty)) (= pools (set-of (BlockArray arena leaf 2 stride axes))) (= dest (ViewAt arena spare axes))
               (= entry (set-of (CopyInto seed (ViewAt arena (SlotNumber 0) axes))))
               (= merges (set-of (Merge incoming (SlotNumber 0) spare) (Merge spare (SlotNumber 1) incoming)))
               (MemoryBackedge n body p incoming seed back rank) (DeviceAllocation n body block capacity)
               (ResultView n back (ViewAt block (SlotNumber 0) dims)))
    "#,
        )
        .unwrap();
}

#[test]
fn loop_scratch_requires_a_bounded_writer_even_with_equal_result_dimensions() {
    check_publication_facts(concat!(
        include_str!("selected_regions.egg"),
        include_str!("loop_allocations.egg"),
        include_str!("double_buffer.egg"),
        include_str!("tests/loop_scratch.egg")
    ));
}

#[test]
fn allocations_bound_device_choices_and_split_publications() {
    check_publication_facts(include_str!("tests/allocation_axes.egg"));
}

#[test]
fn allocation_bounds_require_both_loop_invariants() {
    let mut program = schedule_fixture(
        r#"
        entry f(limit:i32) []i32 =
          let (hi,lo) = loop (hi,lo) = (16i32,0i32) while lo < hi do
            (if lo < limit then hi+1 else hi,lo+1) in
          map(|i| i*i,iota(lo*2))
        "#,
    );
    program
        .graph
        .parse_and_run_program(
            None,
            r#"
            (check (OrderedCarry site x y) (MergeParameter site path seed x next result)
                   (BoundsDemand (GlobalBounds) result))
            (fail (check (OrderedCarry site x y) (MergeParameter site path seed x next result)
                         (Bounds (GlobalBounds) result lo hi)))
            "#,
        )
        .unwrap();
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
        include_str!("selected_entries.egg"),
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
    assert!(graph.get_function("PhysicalLoopFor").is_none());
}
