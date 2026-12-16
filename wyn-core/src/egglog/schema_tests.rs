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
fn single_array_repeat_has_one_host_merge() {
    let mut scheduled = schedule_fixture(
        "entry repeated(xs:[]i32,n:i32) []i32=loop ys=xs for i<n do map(|x|x+i,ys)
         entry twice(xs:[]i32) []i32=loop ys=xs for i<2 do map(|x|x+i,ys)",
    );
    scheduled
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (SelectedEntryResult "repeated" root out outs)
               (HostCode root) (HostLoop root s binders body counts) (StatementResult root s out) (LoopOperands root s trips p (vec-of (Merge p xs next)))
               (StatementResult (LoopRegionId body) w next) (DeviceOp (LoopRegionId body) w (AxisLength p 0) 64 false))
        (check (SelectedEntryResult "twice" root out outs)
               (HostCode root) (HostLoop root s binders body counts) (StatementResult root s out) (LoopOperands root s (I32 2) p fields))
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
    assert!(scheduled.stage.0.physical.schedules.values().any(|s| s
        .host
        .code
        .iter()
        .any(|(_, op)| matches!(op, extract::Instruction::Loop { .. }))));
    assert!(scheduled
        .stage
        .0
        .physical
        .schedules
        .values()
        .map(|s| &s.host)
        .any(|r| r.code.iter().any(|(_, op)| matches!(op, extract::Instruction::Kernel { .. }))));
    for name in ["previous_indexed", "previous_only", "after_previous"] {
        let check = format!(
            r#"(check (SelectedEntryResult "{name}" root rv outs)
            (HostCode root) (HostLoop root loop-id acc-binder body bound) (StatementResult root loop-id s) (LoopOperands root loop-id trips acc fields)
            (= fields (vec-of (Merge a xs b) (Merge b ys mapped)))
            (StatementResult (LoopRegionId body) w mapped) (DeviceOp (LoopRegionId body) w (AxisLength b 0) 64 false)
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
               (HostCode root) (HostLoop root a bindera body counta) (StatementResult root a s) (LoopOperands root a t acc fields)
               (HostCode root) (HostLoop root c binderc b countc) (StatementResult root c r) (LoopOperands root c u p (vec-of (Merge k x v) (Merge l y w)))
               (!= a c) (= x (ReturnedField s 0)) (= y (ReturnedField s 1)))
        (check (SelectedEntryResult "independent_loops" root rv outs) (HostCode root) (HostLoop root a i x n) (HostLoop root b j y t) (!= a b))
        (check (HostCode root) (HostLoop root loop-id acc-binder body bound) (StatementResult root loop-id s) (LoopOperands root loop-id trips acc fields)
               (= fields (vec-of (Merge a xs u) (Merge b ys v)))
               (StatementResult (LoopRegionId body) k u) (DeviceOp (LoopRegionId body) k (AxisLength a 0) 64 false)
               (StatementResult (LoopRegionId body) j v) (DeviceOp (LoopRegionId body) j (AxisLength b 0) 64 false) (!= k j))
        (check (HostCode root) (HostLoop root loop-id acc-binder body bound) (StatementResult root loop-id s) (LoopOperands root loop-id trips acc fields)
               (StatementResult (LoopRegionId body) k u) (DeviceOp (LoopRegionId body) k (AxisLength a 0) 64 false)
               (StatementResult (LoopRegionId body) j v) (DeviceOp (LoopRegionId body) j (AxisLength u 0) 64 false)
               (!= j k))
        (check (SelectedEntryResult "after_previous" root rv outs) (HostCode root) (HostLoop root loop-id acc-binder body bound) (StatementResult root loop-id s) (LoopOperands root loop-id trips acc fields)
               (= fields (vec-of (Merge a xs b) (Merge b ys mapped)))
               (StatementResult (LoopRegionId body) w mapped) (DeviceOp (LoopRegionId body) w (AxisLength b 0) 64 false) (= x (ReturnedField s 0)) (StatementResult root j result) (DeviceOp root j (AxisLength x 0) 64 false))
        (fail (check (SelectedEntryResult "read_after_writer" root rv outs) (HostCode root)))
        "#,
        )
        .unwrap();
    let repeats = scheduled
        .stage
        .0
        .physical
        .schedules
        .iter()
        .map(|(r, p)| (*r, p.host.code.len()))
        .collect::<Vec<_>>();
    phases::plan_baseline_storage(&mut scheduled).unwrap();
    for (r, loops) in repeats {
        assert_eq!(scheduled.stage.0.physical.schedules[&r].host.code.len(), loops);
    }
    let baseline = scheduled.graph.get_size("BaselineLoopFor");
    scheduled
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (ScheduledDeviceLoop root n) (MemoryBackedge n body p incoming seed back rank)
               (DeviceAllocation n body block cap) (ResultView n back (ArrayIn (PoolSlot block (SlotNumber 0)) (LMAD (I32 0) dims pitches))))
        (check (ArrayField n p seed forwarded out arena) (ArrayField n forwarded s b o arena)
               (ResultView n forwarded (ArrayIn (PoolSlot arena (BlockOf forwarded)) (LMAD (I32 0) dims pitches))))
        (check (ArrayField n a seed0 back out0 arena) (ArrayField n b seed1 back out1 arena) (!= a b)
               (= back (Result (Ev w) 0)) (= offset (ReturnedBlock n back))
               (ResultView n back (ArrayIn (PoolSlot arena offset) (LMAD (I32 0) dims pitches))))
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
               (= plan (MemoryLoop p pools entry merges views (set-of (WriteBlock w (ArrayIn (PoolSlot arena spare) (LMAD (I32 0) lengths pitches)))) copies
                                   (set-of (CopyView (ArrayIn (BlockOf back) (LMAD (I32 0) lengths pitches)) (ArrayIn (PoolSlot arena current) (LMAD (I32 0) axes pitches))))))
               (MemoryBackedge n body p current seed back 1)
               (set-contains merges (Merge (AxisLength p 0) (AxisLength seed 0) (AxisLength back 0))))
        (check (SelectedEntryResult "read_after_writer" root rv outs)
               (= (MemoryLoop tree original entry fixed views writers copies before) (BaselineLoopFor root n))
               (= (MemoryLoop tree pools entry merges views writers copies after) (PhysicalLoopFor root n))
               (= 2 (set-length before)) (= after (set-empty)) (= 1 (set-length copies))
               (set-contains original (Alloc arena (Device) (SlotCapacity leaf 2 stride bounds)))
               (set-contains original (Alloc (PoolSlot arena spare) (Device) (SlotCapacity leaf 1 stride bounds)))
               (= pools (set-of (Alloc arena (Device) (SlotCapacity leaf 4 stride bounds))))
               (MergeParameter n (vec-of 1) seed p back out) (= cur (BlockOf p))
               (set-contains fixed (Merge cur init cur)) (set-contains merges (Merge cur init spare))
               (set-contains merges (Merge spare other cur)))
        (check (= (MemoryLoop tree alloc entry merges views writers copies commits) (PhysicalLoopFor root s))
               (= 2 (set-length entry)) (= 0 (set-length writers)))
        (check (= (MemoryLoop tree pools entry merges views writers copies commits) (PhysicalLoopFor root s))
               (set-contains pools (Alloc arena (Device) (SlotCapacity leaf 6 stride axes)))
               (= 2 (set-length writers)) (= 1 (set-length copies))
               (MergeParameter s (vec-of 0) seed0 p0 result out0)
               (MergeParameter s (vec-of 2) seed2 p2 result out2))
        (check (= (MemoryLoop tree pools entry merges views writers copies commits) (PhysicalLoopFor root s))
               (= 1 (set-length writers))
               (set-contains copies (CopyView (ArrayIn (PoolSlot arena (ChooseWord cond l r)) (LMAD (I32 0) dims pitches)) dest)))
        (check (= (MemoryLoop p pools entry merges views (set-of (WriteInto w dest)) copies commits) (PhysicalLoopFor root n)) (MemoryBackedge n body p incoming seed back rank)
               (= back (Result (Ev slice) 0)) (FullSliceSite slice) (!= slice w))
        (check (= (MemoryLoop p pools entry merges views (set-of (WriteInto w dest)) copies commits) (PhysicalLoopFor root n)) (AllocatedAt reg block w action)
               (= rid (LoopRegionId reg)) (WitnessMember rid m id 1 w) (WitnessSelectedOp m (OperationId (Choose yes no))))
        (check (= (MemoryLoop p pools entry merges views (set-of (WriteInto w dest)) copies commits) (PhysicalLoopFor root n)) (ScheduledDeviceLoop root n)
               (= commits (set-empty)) (= pools (set-of (Alloc arena (Device) (SlotCapacity leaf 2 stride axes)))) (= dest (ArrayIn (PoolSlot arena spare) (LMAD (I32 0) axes pitches)))
               (= entry (set-of (CopyInto seed (ArrayIn (PoolSlot arena (SlotNumber 0)) (LMAD (I32 0) axes pitches)))))
               (= merges (set-of (Merge incoming (SlotNumber 0) spare) (Merge spare (SlotNumber 1) incoming)))
               (MemoryBackedge n body p incoming seed back rank) (DeviceAllocation n body block capacity)
               (ResultView n back (ArrayIn (PoolSlot block (SlotNumber 0)) (LMAD (I32 0) dims pitches))))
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
fn update_of_a_branch_slice_uses_the_bound_and_the_live_length() {
    let source = include_str!("../../../tests/compiler/cases/runtime_array_branches_updated_slice.wyn");
    for (program_text, bound, shape) in [
        (
            source.to_owned(),
            "(Sub (TyI32) host start)",
            "(EvaluateAxes axes)",
        ),
        (
            source.replace("length(xs)>10", "xs[0]>10"),
            "host",
            "(LiveWithBounds (vec-of host))",
        ),
    ] {
        let mut program = schedule_fixture(&program_text);
        super::phases::plan_baseline_storage(&mut program).unwrap();
        program
            .graph
            .parse_and_run_program(
                None,
                &format!(
                    r#"
            (check (= ev (Eval id (ApplyWrites w xs steps dest act) args ts certs))
                   (ViewOp dest op base) (RowChoice base c a b)
                   (= host (HostAxisBound base 0))
                   (= {bound} (HostAxisBound dest 0))
                   (= {shape} (AllocationShape dest)))
        "#
                ),
            )
            .unwrap();
    }
}

#[test]
fn branch_uses_the_destination_layout_after_copying_a_strided_arm() {
    let mut program = schedule_fixture(
        "entry probe(p: bool, x:i32) i32 =
         let m = if p then transpose([[x,2,3],[4,5,6]]) else [[x,2],[3,4],[5,6]] in m[1][1]",
    );
    super::phases::plan_baseline_storage(&mut program).unwrap();
    program
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (JoinEdges s 0 a b 2) (LayoutSource a (Permute axes) source)
               (BranchStorage op s 0 dst false)
               (= (CommonLayout s 0) (RowMajor (FreshAxes 2))))
    "#,
        )
        .unwrap();
}

#[test]
fn reshape_preserves_offset_and_nonunit_stride_or_materializes() {
    check_publication_facts(
        r#"
        (let $a (Param (Sym 1) (TypeRef 0)))
        (let $b (Param (Sym 2) (TypeRef 0)))
        (let $x (Result (Ev 3) 0))
        (let $y (Result (Ev 4) 0))
        (let $n (AxisLength $a 0))
        (let $m (AxisLength $a 1))
        (let $step (IntLit (TyU32) "3"))
        (let $start (IntLit (TyU32) "7"))
        (let $ns (vec-of $n $m))
        (let $out (vec-of (BoundedExtent (Mul (TyU32) $n $m) (CapacityProduct $ns))))
        (set (BindingOf $a) (ArrayIn (BlockOf $a)
            (LMAD $start $ns (vec-of (Mul (TyU32) $m $step) $step))))
        (set (BindingOf $b) (ArrayIn (BlockOf $b)
            (LMAD $start $ns (vec-of (Mul (TyU32) $m $zero-stride) $zero-stride))))
        (LayoutSource $x (Collapse 2) $a)
        (LayoutSource $y (Collapse 2) $b)
        (run-schedule (saturate (seq layout-views layout-strides)))
        (check (= (BindingOf $x) (ArrayIn (BlockOf $a) (LMAD $start $out (vec-of $step)))))
        (fail (check (= src (CopyTo 3 (BlockOf $x)))))
        (check (= (BindingOf $y) (ArrayIn (BlockOf $y) (LMAD (I32 0) $out (vec-of $unit-stride))))
               (Declared (Alloc (BlockOf $y) (Device) (ViewCellsCapacity $b)))
               (= (CopyTo 4 (BlockOf $y)) (CopyInto $b dst)))
    "#,
    );
}

#[test]
fn reshape_of_a_permutation_can_fill_the_entry_output() {
    let scheduled = schedule_fixture(
        "entry f(xs:[][3]i32) []i32 = flatten(transpose(xs))
         entry pair(xs:[][3]i32) (i32,[]i32) = (1,flatten(transpose(xs)))
         entry plain(xs:[][3]i32) []i32 = flatten(xs)
         entry restored(xs:[][3]i32) [][3]i32 = transpose(transpose(xs))
         entry restored_update(xs:[]i32) []i32 = map(|x|
            let a = [[x,2,3],[4,5,6]] in
            let b = transpose(transpose(a)) with [1]=[x,7,8] in b[1][0], xs)
         entry twice(xs:[][3]i32) []i32 = flatten(transpose(transpose(xs)))
         entry nested(xs:[][2][3]i32) [][6]i32 = map(|tile| flatten(transpose(tile)),xs)
         entry used(xs:[][3]i32) []i32 = map(|x|2*x,flatten(transpose(xs)))
         entry undo(xs:[][3]i32) []i32 = map(|x|2*x,flatten(transpose(transpose(xs))))
         entry fixed(xs:[2][3]i32) [6]i32 = flatten(transpose(xs))
         entry update(xs:[][3]i32) []i32 = let col = transpose(xs)[1] in col with [1]=10
         entry column(xs:[][3]i32) []i32 = transpose(xs)[1]
         entry slice(xs:[][3]i32) []i32 = flatten(transpose(xs)[1..3])
         entry both(xs:[][3]i32) ([3][]i32,[]i32) =
            let ys = transpose(xs) in (ys,map(|i| i+1,flatten(transpose(ys))))
         def columns(tile:[2][3]i32) [6]i32 = flatten(transpose(tile))
         entry mixed(xs:[][2][3]i32, ys:[2][2][3]i32) ([][6]i32,[2][6]i32) =
            (map(columns,xs),map(columns,ys))",
    );
    let mut program = super::phases::prepare_interfaces(scheduled).unwrap();
    program
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (LayoutSource result (Collapse 2) view)
               (LayoutSource view (Permute axes) input)
               (= (I32 3) (ArrayDimension view 0))
               (= n (ArrayDimension input 0)) (= n (ArrayDimension view 1))
               (= (Mul (TyI32) (I32 3) n) (ArrayDimension result 0)))
        (check (SelectedEntryOutput "f" r 0 (Result (Ev site) 0) t)
               (WitnessReturnedWriter r id) (WitnessMember r m id 1 site)
               (LayoutSource (Result (Ev site) 0) (Collapse 2) (Result (Ev p) 0))
               (WitnessBorrow r p)
               (= block (BlockOf (Result (Ev site) 0))) (= (CopyInto (Result (Ev p) 0) dst) (CopyTo site block))
               (Declared (Alloc block (Device) (ViewCellsCapacity (Result (Ev p) 0))))
               (= (ArrayIn block (LMAD (I32 0) dims (vec-of $unit-stride))) (ArrayBindingFor op site 0))
               (= 0 (OutputSlotFor r site 0)))
        (check (SelectedEntryOutput "pair" r 1 (Result (Ev site) 0) t)
               (WitnessOutputPlacement r site 0 1))
        (check (EntryAlias "plain" 0 set slot))
        (check (EntryViewsOnly "plain"))
        (check (EntryViewsOnly "twice"))
        (check (EntryViewsOnly "restored"))
        (check (= (ReplacePrivate (CopyInto (Result (Ev v) 0) dst) index item) (PrivateInitFor s))
               (= a (IdentityView v))
               (= (BindingOf a) (BindingOf (Result (Ev v) 0)))
               (= dst (ArrayIn block layout)) (Declared (Alloc block (Private) cap)))
        (fail (check (Declared (Alloc block (Private) cap)) (Declared (Alloc block (Device) size))))
        (check (LayoutSource (Result (Ev n) 0) (Permute axes) a)
               (= (ArrayIn (BlockOf a) (LMAD (I32 0) (vec-of (AxisLength a 1) (AxisLength a 0))
                    (vec-of $unit-stride (Mul (TyU32) (AxisLength a 1) $unit-stride)))) (ArrayBindingFor op n 0)))
        (check (SelectedEntryResult "used" r v outs)
               (= (CopyInto a dst) (CopyTo s (BlockOf (Result (Ev s) 0)))) (WitnessBuffer r s 0))
        (check (SelectedEntryResult "undo" r v outs)
               (= (ArrayIn (BlockOf a) (LMAD (I32 0) ns (vec-of $unit-stride))) (ArrayBindingFor op s 0)) (WitnessBorrow r s))
        (check (SelectedEntryResult "fixed" r v outs) (WitnessBorrow r s))
        (check (SelectedEntryOutput "update" r 0 (Result (Ev s) 0) t)
               (WitnessMember r m id 1 s)
               (WitnessSelectedOp m (OperationId (ApplyWrites w xs steps col act)))
               (ViewOp col (IndexAt) a)
               (= (ArrayIn (BlockOf base) (LMAD off ns ss)) (BindingOf col)))
        (check (SelectedEntryOutput "column" r 0 (Result (Ev s) 0) t)
               (= (ArrayIn (BlockOf a) (LMAD (Add (TyU32) zero (Mul (TyU32) (ScalarCast (TyU32) (I32 1)) $unit-stride))
                    (vec-of (AxisLength a 0)) (vec-of (Mul (TyU32) (AxisLength a 1) $unit-stride)))) (ArrayBindingFor (IndexAt) s 0)))
        (check (SelectedEntryOutput "slice" r 0 (Result (Ev s) 0) t)
               (= (CopyInto (Result (Ev n) 0) dst) (CopyTo s (BlockOf (Result (Ev s) 0))))
               (= (ArrayIn (BlockOf a) (LMAD (Add (TyU32) zero delta) dims strides)) (ArrayBindingFor sub n 0)))
        (check (SelectedEntryOutput "both" r 0 (Result (Ev s) 0) t)
               (WitnessBorrow r s) (= (ArrayIn (BlockOf a) (LMAD (I32 0) ns ss)) (ArrayBindingFor op s 0)))
        (check (= 2 (set-length (ArrayUses a)))
               (LayoutSource (Result (Ev n) 0) (Permute axes) a)
               (= (ArrayIn (BlockOf a) (LMAD (I32 0) ns ss)) (ArrayBindingFor op n 0))
               (= (BorrowArray) (RegionActionFor r (ChangeLayout (Permute axes)) n (IntoDestination))))
    "#,
        )
        .unwrap();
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
fn private_loop_fields_and_accumulators_share_the_copy_plan() {
    check_publication_facts(concat!(
        include_str!("tests/merge_parameters.egg"),
        r#"
        (let $owned (TypeRef 10))
        (set (FixedValueStorage $arr) $owned)
        (let $f (Var (Sym 12) (TypeRef 11)))
        (ShapeCallbackBody $f (vec-of (Bind (Sym 11) $arr)) $body)
        (let $step (CarryStep (FullDomain) $b $f (vec-empty) (IndexedElement 0)))
        (FixedCarryField 4 (vec-of 0 0) 3)
        (FixedCarryField 2 (vec-of 1) 3)
        (RangeLoop 2 (vec-of 1))
        (run-schedule range-shapes (saturate private-layouts) (saturate private-bounds))
        (check (= (LoopFieldLayout 4 (vec-of 0 0)) (CopyAs $owned))
               (= (AccumulatorStorage $step) (CopyAs $owned))
               (= (LoopFieldLayout 2 (vec-of 1)) (SeedStorage)))
        "#,
    ));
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

#[test]
fn segmented_schedule_separates_rows_from_collective_width() {
    let mut p = schedule_fixture(
        "entry short_rows(xs:[][4]i32) [][4]i32=map(|row|scan((+),0,row),xs)
    entry updated(xs:[][17]i32) []i32=map(|row|let ys=row with [0]=0 in reduce((+),0,ys),xs)
    entry ranges(xs:[4]i32,n:i32) []i32=map(|x|reduce((+),0,map(|y|x+y,iota(n))),xs)
    entry pairs(xs:[][17]i32) [](i32,i32)=map(|row|reduce(|a,b|(a.0+b.0,a.1+b.1),(0,0),map(|x|(x,x*x),row)),xs)
    entry siblings(xs:[][513]i32) ([]i32,[][513]i32)=(map(|row|reduce((+),0,row),xs),map(|row|scan((+),0,row),xs))
    entry nested(xs:[][3][17]i32) [][3]i32=map(|rows|map(|row|reduce((+),0,row),rows),xs)",
    );
    p.graph
        .parse_and_run_program(
            None,
            r#"(check (SelectedEntryResult "short_rows" root result outs)
            (= (GridStride w 128) (WitnessStagePlan root)))"#,
        )
        .unwrap();
    for name in ["nested", "ranges", "siblings", "pairs", "updated"] {
        p.graph
            .parse_and_run_program(
                None,
                &format!(
                    r#"(check (SelectedEntryResult "{name}" root result outs)
              (= inner (RowFold root site)) (= (Segmented w 256) (WitnessStagePlan root)))"#
                ),
            )
            .unwrap();
    }
}

#[test]
fn private_row_writers_use_outer_parallelism() {
    let mut p = schedule_fixture("entry scatter_rows(xs:[]i32) [][4]i32=map(|x|scatter(replicate(4,0i32),[x%4],[x]),xs)
    entry scatter_loop_rows(xs:[]i32) [][4]i32=map(|x|loop a=replicate(4,0i32) for i<3 do scatter(a,[i],[x+i]),xs)");
    for name in ["scatter_rows", "scatter_loop_rows"] {
        p.graph
            .parse_and_run_program(
                None,
                &format!(
                    r#"(check (SelectedEntryResult "{name}" root result outs)
            (= (GridStride w 64) (WitnessStagePlan root)))"#
                ),
            )
            .unwrap();
    }
}

#[test]
fn fold_formals_share_the_seed_capacity() {
    let mut program = schedule_fixture(
        "entry main(xs:[]i32) []i32 =
          let flags = map(|x|map(|b|if x==b then 1 else 0,iota(16)),xs) in
          reduce(|a,b|map2((+),a,b),replicate(16,0i32),flags)",
    );
    super::phases::plan_baseline_storage(&mut program).unwrap();
    program
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (= state (CarryStep gate seed f xs item)) (ShapeCallbackBody f ps body)
               (= (Bind x a) (vec-get ps 0)) (= (Bind y b) (vec-get ps 1))
               (= 16 (FixedAxisCapacity (Param x a) 0))
               (= 16 (FixedAxisCapacity (Param y b) 0))
               (ActiveRegionMember body (Eval (Ev site) op args ts cs))
               (LocalExecution op site))"#,
        )
        .unwrap();
}

#[test]
fn authored_grid_preserves_axes_and_partial_count() {
    use super::*;
    let mut tlc =
        crate::compile_thru_tlc(include_str!("../../../tests/compiler/library/dispatch_grid.wyn")).unwrap();
    for def in &mut tlc.defs {
        if let crate::tlc::DefMeta::EntryPoint(entry) = &mut def.meta {
            entry.declaration.compute_dispatch =
                Some(crate::interface::ComputeDispatchGrid { x: 2, y: 3, z: 4 });
        }
    }
    let optimized = optimize(fuse(from_tlc(&tlc).unwrap()).unwrap()).unwrap();
    let mut p = schedule(place(optimized, crate::PipelineTopologyPolicy::AllowGenerated).unwrap()).unwrap();
    for name in ["mapped", "reduced", "scanned"] {
        p.graph
            .parse_and_run_program(
                None,
                &format!(
                    r#"(check (SelectedEntryResult "{name}" r result outs)
          (WitnessFixedGrid r 2 3 4 24))"#
                ),
            )
            .unwrap();
    }
}

#[test]
fn collective_width_respects_shared_state_budget() {
    let mut p = schedule_fixture(include_str!(
        "../../../tests/compiler/cases/memory_ir_collective_widths.wyn"
    ));
    for (words, lanes) in [(8, 256), (9, 128), (32, 64), (65, 32)] {
        p.graph
            .parse_and_run_program(None, &format!("(check (= (WorkgroupLanes {words}) {lanes}))"))
            .unwrap();
    }
}

#[test]
fn entry_range_uses_the_live_width_for_the_shader() {
    let mut p = schedule_fixture("entry pixels(w:i32,h:i32) []i32=map(|x|x+1,iota(w*h))");
    p.graph.parse_and_run_program(None, r#"(GeneratedResultKernel "pixels")"#).unwrap();
    super::phases::plan_baseline_storage(&mut p).unwrap();
    p.graph
        .parse_and_run_program(
            None,
            r#"(check (= (LinearWidth (ExplicitWidth n)) (SelectedDomain op))
           (= h (HostCount n)) (= h (PublicationCapacity op)))"#,
        )
        .unwrap();
}

#[test]
fn counted_axis_reserves_seed_and_index_without_fixing_live_width() {
    let mut p = schedule_fixture(
        "entry rows(n:i32) [][]i32 = loop _rows=[iota(3),iota(3)] for i<n do [iota(i),iota(i)]",
    );
    super::phases::plan_baseline_storage(&mut p).unwrap();
    p.graph
        .parse_and_run_program(
            None,
            r#"
      (check (IndexedAxis s 1 trips) (= h (EntryCount trips))
             (= (MaxAxisCapacity (I32 3) h) (HostAxisBound (Result (Ev s) 0) 1)))
      (fail (check (IndexedAxis s d trips) (InvariantAxis s d)))"#,
        )
        .unwrap();
}

#[test]
fn conditional_private_update_keeps_the_value_handle() {
    let mut p = schedule_fixture(include_str!(
        "../../../tests/compiler/cases/local_storage_20_0.wyn"
    ));
    super::phases::plan_baseline_storage(&mut p).unwrap();
    p.graph
        .parse_and_run_program(
            None,
            r#"(check
        (= (JoinArray (ValueHandle) updated original words) (JoinFor s 0))
        (PrivateOrigin updated original) (BranchStorage op s 0 dst true))"#,
        )
        .unwrap();
}

#[test]
fn indexed_reductions_require_independent_in_place_writers() {
    let mut p = schedule_fixture(
        "entry indexed(dest:*[3]i32,xs:[5]i32) [3]i32=reduce_by_index(dest,(+),0i32,map(|x|x%3,xs),xs)
         entry combine(dest:*[3]i32,xs:[5]i32) [3]i32=reduce_by_index(dest,|a,b|a+b,0i32,map(|x|x%3,xs),xs)
         entry product(dest:*[3]i32,xs:[5]i32) [3]i32=reduce_by_index(dest,|a,b|a*b,1i32,map(|x|x%3,xs),xs)
         entry ordered(dest:*[3]i32,xs:[5]i32) [3]i32=reduce_by_index(dest,|a,b|a-b,0i32,map(|x|x%3,xs),xs)"
    );
    super::phases::plan_baseline_storage(&mut p).unwrap();
    p.graph
        .parse_and_run_program(
            None,
            r#"
      (check (SelectedEntryResult "indexed" r v outs) (IndexedGrid r w 64) (AtomicLaunch r n "+"))
      (check (SelectedEntryResult "combine" r v outs) (IndexedGrid r w 64) (AtomicLaunch r n "+"))
      (check (SelectedEntryResult "product" r v outs) (IndexedGrid r w 64) (AtomicLaunch r n "*"))
      (fail (check (SelectedEntryResult "ordered" r v outs) (IndexedGrid r w lanes)))
    "#,
        )
        .unwrap();
}

#[test]
fn shared_map_feeds_independently_named_fold_states() {
    let mut p = schedule_fixture(
        "entry folds(xs:[][5]i32) []i32=map(|row|
           let ys=map(|x|x+1,row) in
           reduce((+),0,ys)+reduce((*),1,ys)+reduce(|a,b|a|b,0,ys),xs)",
    );
    p.graph
        .parse_and_run_program(
            None,
            r#"
        (check (WitnessMember r m site 3 n)
               (WitnessSelectedOp m (OperationId (Screma w xs steps states pubs)))
               (= 1 (vec-length steps)) (= 3 (vec-length states))
               (vec-contains pubs (FinalValue 0)) (vec-contains pubs (FinalValue 1))
               (vec-contains pubs (FinalValue 2)))
    "#,
        )
        .unwrap();
}

#[test]
fn parallel_scatter_requires_distinct_keys() {
    let mut p = schedule_fixture(
        "entry write(dest:*[128]i32, shape:(i32,i32)) [128]i32 =
           let indices=iota(shape.0*shape.1) in scatter(dest,indices,map(|i|i+1,indices))
         entry collide(dest:*[128]i32, n:i32) [128]i32 =
           let indices=iota(n) in scatter(dest,map(|i|i%2,indices),indices)",
    );
    super::phases::plan_baseline_storage(&mut p).unwrap();
    p.graph
        .parse_and_run_program(
            None,
            r#"
        (check (SelectedEntryResult "write" r v outs) (IndexedGrid r w 64))
        (fail (check (SelectedEntryResult "collide" r v outs) (IndexedGrid r w lanes)))
    "#,
        )
        .unwrap();
}

fn check_placement(source: &str, check: &str, reads: usize) {
    let mut p = schedule_fixture(source);
    p.graph
        .parse_and_run_program(
            None,
            &format!("(check (SelectedEntryResult name r rv outs) (HostCode r) {check})"),
        )
        .unwrap_or_else(|e| panic!("{source}: {e}"));
    assert_eq!(
        p.stage.0.physical.schedules.values().map(|s| &s.host).map(|p| p.reads.len()).sum::<usize>(),
        reads
    );
}

#[test]
fn independent_device_results_need_no_host_reads() {
    check_placement(
        "entry main(xs:[]i32,ys:[]i32) (i32,i32)=(reduce((+),0,xs),reduce((+),0,ys))",
        "(StatementResult r a x) (DeviceOp r a n lanes true) (StatementResult r b y) (DeviceOp r b m other true) (!= a b)",
        0,
    );
}

#[test]
fn branch_writers_return_independent_blocks() {
    let mut p = schedule_fixture(
        // A common domain selects a host branch. Distinct domains can
        // instead select a single kernel with a conditional launch size.
        "entry main(b:bool,xs:[]i32) []i32 =
           if b then map(|x|x+1,xs) else map(|y|y*2,xs)",
    );
    super::phases::plan_baseline_storage(&mut p).unwrap();
    p.graph
        .parse_and_run_program(
            None,
            "
        (check (HostCode r) (HostBranch r s test x y v)
               (= (ArrayIn left l) (BindingOf x))
               (= (ArrayIn right m) (BindingOf y)) (!= left right)
               (Declared (Alloc left (Device) a)) (Declared (Alloc right (Device) b)))",
        )
        .unwrap();
}

#[test]
fn captured_reductions_share_a_cut_in_a_nested_loop() {
    let mut p = schedule_fixture(
        "entry main(xs:[]i32,ys:[]i32,k:i32) []i32 =
           let a=reduce((+),0,xs) let b=reduce((+),0,ys) in
           loop x=xs for i<k do loop y=x for j<a+b do map(|v|v+j,y)",
    );
    p.graph
        .parse_and_run_program(
            None,
            "
        (check (NestedBody r s child) (HostCode child)
               (ScalarKernel child j n) (ReadOnHost child n)
               (LoopOperands child j n state fields))",
        )
        .unwrap();
}

#[test]
fn shared_fold_allocations() {
    let p = schedule_fixture(include_str!(
        "../../../tests/compiler/cases/shared_fold_components.wyn"
    ));
    super::phases::prepare_interfaces(p).unwrap();
}

#[test]
fn scalar_merge_combines_device_results_at_body_exit() {
    check_placement(
        "entry main(xs:[]i32,ys:[]i32,n:i32) ([]i32,i32) =
           loop (x,k)=(xs,0) for i<n do
              (map(|v|v+i+k,x), reduce((+),0,x)+reduce((+),0,ys))",
        "(NestedBody r s child) (ScalarMergeOperand r s p t a b)
         (ScalarKernel child s b) (ReadOnHost child b)",
        1,
    );
}

#[test]
fn independent_loop_precedes_a_sequential_device_consumer() {
    check_placement(
        "entry main(xs:[]i32,n:i32) []i32 =
           let a=loop x=xs for i<n do map(|v|v+i,x) in filter(|v|v>0,a)",
        "(LoopStatement r s n state fields a) (EntryKernel r) (= false (Separate r j))",
        0,
    );
}

#[test]
fn combine_reductions_before_reading_a_loop_bound() {
    check_placement(
        "entry main(xs:[]i32,ys:[]i32) []i32=let n=reduce((+),0,xs)+reduce((+),0,ys) in loop a=xs for i<n do map(|x|x+i,a)",
        "(ScalarKernel r s n) (ReadOnHost r n) (LoopOperands r k n state fields)",
        1,
    );
}

#[test]
fn host_regions_compose_device_bound() {
    check_placement(
        include_str!(
            "../../../tests/compiler/library/runtime_array_joins_wait_for_producers_in_branch_arms.wyn"
        ),
        "(StatementResult r w count) (DeviceOp r w width lanes true) (ReadOnHost r count) (LoopOperands r s count state fields)",
        1,
    );
}
#[test]
fn host_regions_compose_independent_fold() {
    check_placement(
        include_str!("../../../tests/compiler/library/successive_host_loops.wyn"),
        "(LoopOperands r a k p (vec-of (Merge p xs next))) (StageInput r a xs 8)
          (StatementResult r a first) (LoopOperands r b k q (vec-of (Merge q first back)))
          (StatementResult r w result) (DeviceOp r w width lanes true) (SelectedEntryOutput name r 1 result t)",
        0,
    );
}
#[test]
fn host_regions_compose_nested() {
    check_placement(
        "entry main(xs:[]i32,k:i32) []i32=loop a=xs for i<k do loop b=a for j<2 do map(|x|x+j,b)",
        "(HostLoop r s a outer n) (= child (LoopRegionId outer)) (HostCode child)
          (HostLoop child w b inner m) (HostCode (LoopRegionId inner))",
        0,
    );
}

#[test]
#[ignore = "AccumulateAt currently records OtherUse on the seed instead of the reducer"]
fn indexed_reduction_prevents_specializing_a_shared_fold_operator() {
    check_publication_facts(
        r#"
        (let reducer (Var (Sym 1) (TypeRef 1)))
        (let seed (Param (Sym 2) (TypeRef 2)))
        (let other (Param (Sym 3) (TypeRef 2)))
        (let fold (CarryStep (FullDomain) seed reducer (vec-empty) (IndexedElement 0)))
        (let update (AccumulateAt (IndexedElement 0) (IndexedElement 1) other reducer (vec-empty)))
        (run-schedule (saturate select-iteration))
        (check (= uses (FoldInputs reducer)) (set-contains uses (CombineWith seed)))
        (check (= uses (FoldInputs reducer)) (set-contains uses (OtherUse)))
        "#,
    );
}

#[test]
#[ignore = "Map lifting currently separates virtual columns from the scan"]
fn virtual_columns_stay_in_the_scan_producer() {
    let mut p = schedule_fixture(
        "entry composed() [](i32,i32) =
           scan(|a,b|(a.0*b.0,a.1*b.0+b.1),(1,0),
                map(|i|(if i%5==0 then 0 else 1,i),iota(1025)))",
    );
    p.graph
        .parse_and_run_program(
            None,
            r#"
        (check (WitnessMember r m site arity n)
               (WitnessSelectedOp m (OperationId (Screma w xs steps states pubs)))
               (= 1 (vec-length steps)) (= 1 (vec-length states))
               (WitnessOrderedTiles r width lanes groups passes))
    "#,
        )
        .unwrap();
}

#[test]
fn growing_repeat_uses_the_current_extent() {
    let mut scheduled = schedule_fixture(
        "entry repeated(xs:[]i32,n:i32) []i32=loop ys=map(|x|x,xs) for i<n do map(|j|if j<length(ys) then ys[j]+1 else i,iota(length(ys)+1))",
    );
    scheduled
        .graph
        .parse_and_run_program(
            None,
            r#"
        (check (HostCode root) (HostLoop root s acc body count) (LoopOperands root s trips p (vec-of (Merge p seed next)))
               (StatementResult root w seed) (KernelWidth root w op (AxisLength xs 0)) (DeviceOp root w width 64 false)
               (StatementResult (LoopRegionId body) n next) (DeviceOp (LoopRegionId body) n (Add (TyI32) (AxisLength p 0) (I32 1)) 64 false))
    "#,
        )
        .unwrap();
}

#[test]
fn repeat_orders_prefixes_within_a_workgroup() {
    let mut p = schedule_fixture(
        "entry prefix_rows(xs:[][16]i32) [][16]i32=loop ys=xs for i<2 do scan(|a,b|map(|(x,y)|x+y,zip(a,b)),replicate(16,0i32),ys)",
    );
    p.graph
        .parse_and_run_program(
            None,
            r#"
        (check (HostCode root) (HostLoop root s acc body count) (LoopOperands root s trips p fields)
               (= rid (LoopRegionId body)) (WitnessMember rid m id 1 w)
               (WitnessSelectedOp m (OperationId op)) (CarryPublications op w pubs 1 words 1)
               (StatementResult rid w result))
    "#,
        )
        .unwrap();
}

#[test]
#[ignore = "Fixed replacement chains still use a memory loop"]
fn local_updates_keep_small_loop_state_private() {
    let mut p = schedule_fixture(
        "entry update_pairs(input: [32]vec4f32, pairs: []vec2i32) [32]vec4f32 =
        loop positions = map(|p| p,input) for k < length(pairs) do
          let a = pairs[k].x in
          let b = pairs[k].y in
          let next = positions with [a] = positions[a] + 1.0 in
          next with [b] = positions[b] - 1.0",
    );
    super::phases::plan_baseline_storage(&mut p).unwrap();
    p.graph
        .parse_and_run_program(
            None,
            r#"
        (check (LoopState s binder body seed back) (= (CopyAs t) (LoopFieldLayout s (vec-empty))))
        (fail (check (= plan (BaselineLoopFor root s))))
    "#,
        )
        .unwrap();
}

#[test]
fn while_schedule_carries_a_host_scalar() {
    let mut p = schedule_fixture("entry repeated(xs:[]i32,n:i32) ([]i32,i32)=loop (ys,i)=(map(|x|x,xs),0) while i<n do (map(|x|x+1,ys),i+1)");
    p.graph.parse_and_run_program(None, r#"
        (check (HostCode root) (LoopOperands root s limit acc fields) (StatementResult root s out) (= (Merge counter (I32 0) step) (vec-get fields 1)) (ScalarMergeOperand root s counter (TyI32) init next)
               (SelectedEntryOutput name root 1 x ty) (= x (ReturnedField out 1)))
    "#).unwrap();
}

#[test]
#[ignore = "A device result cannot yet size a subsequent range dispatch"]
fn range_from_reduction() {
    let mut p = schedule_fixture("entry indices(xs:[]u32) []u32=0u32..<reduce((+),0u32,xs)");
    p.graph
        .parse_and_run_program(
            None,
            r#"
        (check (SelectedEntryResult "indices" root result outs)
               (= result (RangeValue t (vec-of start (Sub (TyU32) (Result (Ev w) 0) start))))
               (HostCode root) (StatementResult root w producer) (StatementResult root j result) (!= j w))
    "#,
        )
        .unwrap();
}

#[test]
#[ignore = "Private storage still requires a bound for the virtual inner axis"]
fn range_rows_need_only_outer_storage() {
    use super::*;
    let mut p = schedule_fixture(include_str!(
        "../../../tests/compiler/cases/memory_ir_loop_carries.wyn"
    ));
    phases::plan_baseline_storage(&mut p).unwrap();
    p.graph
        .parse_and_run_program(
            None,
            r#"
        (check (LocalExecution op s) (= op (ApplyWrites d xs steps dest action))
               (CollectionRank (TypeOf dest) 2)
               (= (FixedCapacity (vec-of (I32 2)) (vec-of (I32 2))) (PrivateCapacity op s 0)))
    "#,
        )
        .unwrap();
}
