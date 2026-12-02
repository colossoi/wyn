# DPS migration WIP status

Paused at the user's request on 2026-12-01. This is an incomplete implementation checkpoint, not a merge-ready change. The scope and completion criteria in [DPS_COMPILER_PLAN.md](DPS_COMPILER_PLAN.md) remain unchanged: full destination passing from AST-to-TLC onward, no compatibility mode, and internal resource identities separated from interface coordinates.

Worktree: `/tmp/wyn-dps-ssa`
Branch: `codex/dps-ssa`
Previous committed checkpoint: `c467af23` (SSA destination/binding cleanup).

## Implemented in this checkpoint

- Added typed logical destination roots with structural projections, shared by TLC and egglog. Cloning preserves shared roots. Destination types specialize with TLC producer types, including branch/call extents.
- Introduced TLC destination-producing calls, products, array literals, branches, and SOAC paths, and updated the affected traversals, specialization, closures, ownership, and stage extraction code. Scalar computations retain register values.
- Replaced function return-slot metadata in egglog with region/operation destination attachments. Internal calls have no value outputs; they receive a destination. Added explicit initialization and reads and destination-backed aggregate references.
- Removed return-type adapters, reverse type reconstruction, pure aggregate constructor paths, late SSA destination inference, result packing/reconstruction helpers, and the lowering initializer cache. Some operation families and analysis consumers are still unmigrated (below).
- Added a compiler resource arena. Resource-bearing types, storage accesses, host scalar expressions, and shader operands use internal IDs. Entry descriptor maps resolve IDs at emission. Replaced the binding-coordinate storage-length intrinsic with a resource-ID operation.
- Added SSA PlaceView for views of local places, with backend emission and conservative borrowed-place reuse handling. Whole function result roots survive final result publication.
- Added scalar initialization forwarding with control-flow/write invalidation. Read CSE compares accessed resources rather than rejecting every region containing destination initialization. Tests cover forwarding invalidation and same-resource write interference.
- Native indexed binary reducer recognition now matches arithmetic followed by initialization of the callback destination. Removed obsolete scalar value-returning call folding and redundant scalar-addition proof machinery.
- Migrated a number of native graph fixtures and source tests to the new contracts.

## Validation at pause

Core unit test binary builds successfully:

```sh
CARGO_TARGET_DIR=/home/jonah/wyn/target cargo test -p wyn-core --lib --no-run --message-format=json
```

The latest core run used `scripts/test_units.py`'s `run_harness` and the existing timing exceptions: **1,192 passed, 72 failed, 13 ignored; zero unlisted timing candidates**. This is a core-only migration recheck, not the enforced full workspace unit gate. Earlier in the migration the same core suite had 157 failures.

Local logs (intentionally not committed):

- `tmp/dps-replacement-test-build-30.jsonl` and `.log`
- `tmp/dps-core-units-10.log`
- `tmp/dps-core-units-10-results.json`

Formatting was applied and `git diff --check` passes. Full workspace, integration, standalone, SPIR-V, and WGSL gates have **not** run for this migration. Existing full-gate reports do not validate this checkpoint. No test process remains running at the pause.

## Major unfinished work

1. **Destination-native physical storage planning.** Logical dynamic-array destinations still reach SSA as composite/abstract arrays while collection emission produces device views. This causes unsupported physical conversions. Plan physical layouts/storage for whole roots and their projections before emission; do not patch this with casts or reconstruct aggregate roots from field groups. Reuse/provenance through result destinations remains incomplete.
2. **SOACs, loops, fusion, and proof consumers.** Several paths still depend on operation result slots or region yields. Migrate callback completion, shapes, reducer state, aggregate loop carries, fusion edits, and motion/replay legality to destinations. Result initialization is now an explicit effect; existing blanket purity/read-only tests are not sufficient for all these transformations. Native scalar reducer recognition is migrated, but broader collective behavior is not finished.
3. **Resource identity through final host assembly.** The compiler arena and host frame graph still allocate independently. Add the explicit assembly remap/shared ownership required by the plan, including scalar reads, result shapes, joins, and carries. Do not infer identity from matching descriptor coordinates.
4. **Resource backing and interface finalization.** Migrate source resource-view backing relationships in `resolve_resources.rs`; source arena backing records are not populated end-to-end. Finish push-constant layout/interface realization and the common finalized interface contract. Audit remaining ABI-coordinate users.
5. **Initialization, lifetime, and publication.** Complete definite initialization and overlap validation, view escape/lifetime handling, aggregate/phi backing propagation, and destination liveness across intermediate dispatch boundaries. Final result flushing preserves a whole root, but that does not cover all dispatch flushes.
6. **Remaining fixtures and gates.** Some failures are stale return/yield fixtures, others are real optimization/lowering regressions. Do not disable failing tests or broaden timing exceptions. Complete the migration, run the mandated unit/integration runners and full-gate logging/reporting workflow, and review before declaring completion.

## Size at pause

Against `c467af23`, egglog production files are **+1,916 / -1,880 = net +36 lines**, including newly added production files. Counting uses `wyn-core/src/egglog`, excluding `tests/`, `*_tests.rs`, `tests.rs`, `test_graph.rs`, and `test_support.rs`. This has not yet met the requested net-deletion objective. The whole checkpoint also adds destination/resource infrastructure outside egglog and migrates tests.

## Failing core tests at pause

These names are copied from the latest harness result to make resumption independent of local log retention.

- `egglog::analysis::tests::logical_values_and_storage_reads_have_distinct_effects`
- `egglog::analysis::tests::loop_and_reducer_metadata_is_computed_by_its_consumers`
- `egglog::dataflow::ir::tests::cloned_parameters_preserve_the_callers_value_type`
- `egglog::dataflow::tests::branch_projections_require_the_same_forwarded_input`
- `egglog::execution::planner::tests::reducer_state_index_separates_operations_and_preserves_each_clause`
- `egglog::fusion::tests::accumulator_sinking_batches_independent_producers`
- `egglog::fusion::tests::adjacent_accumulators_keep_distinct_capabilities_in_one_batch`
- `egglog::fusion::tests::compact_consumers_preserve_an_unrelated_scan_and_guard_partial_callbacks`
- `egglog::fusion::tests::guarded_compaction_streams_a_map_into_a_reduce_in_one_batch`
- `egglog::fusion::tests::motion_preserves_array_storage_inside_repeated_regions`
- `egglog::fusion::tests::compact_length_uses_a_count_without_a_collection`
- `egglog::fusion::tests::one_fusion_publication_contracts_independent_bodies_and_pointwise_chains`
- `egglog::fusion::tests::scatter_fuses_across_copy_and_repeated_shape_calculations`
- `egglog::memory::tests::allocation_bounds_do_not_assume_integer_sums_cannot_overflow`
- `egglog::memory::tests::different_parameter_names_do_not_prove_disjoint_memory`
- `egglog::memory::tests::fusion_keeps_the_reducer_with_its_result`
- `egglog::memory::tests::fusion_forwards_pointwise_reads_and_retains_both_results`
- `egglog::pipeline_tests::host_preparation_preserves_the_authoritative_memory_program`
- `egglog::pipeline_tests::fused_maps_preserve_captured_inputs`
- `egglog::memory::tests::logical_import_preserves_storage_products_and_rectangular_rows`
- `egglog::pipeline_tests::scalar_admission_uses_ir_literal_edits`
- `egglog::planning::tests::accumulator_state_order_is_read_from_the_plan`
- `egglog::planning::tests::calibrated_costs_select_among_the_same_legal_map_executions`
- `egglog::planning::tests::every_collective_callback_must_be_available_before_distribution`
- `egglog::planning::tests::collective_width_tracks_materialized_accumulator_size`
- `egglog::planning::tests::dependent_or_partial_regions_stay_inside_parallel_callbacks`
- `egglog::planning::tests::conditional_distribution_preserves_empty_and_partial_evaluation`
- `egglog::planning::tests::fused_outputs_traverse_independent_rectangular_domains`
- `egglog::planning::tests::fusion_compares_logical_shapes_of_independent_inputs`
- `egglog::planning::tests::invariant_array_regions_are_evaluated_outside_parallel_callbacks`
- `egglog::planning::tests::invariant_fusion_moves_all_members_together`
- `egglog::planning::tests::invariant_memory_computations_move_out_of_loops_and_stay_guarded_by_branches`
- `egglog::planning::tests::invariant_reductions_and_scans_move_with_their_memory_results`
- `egglog::planning::tests::loop_placement_accounts_for_iteration_work_before_storage`
- `egglog::planning::tests::product_loops_track_array_component_length_proofs`
- `egglog::planning::tests::nested_collectives_are_costed_as_part_of_the_lane_body`
- `egglog::planning::tests::nested_loop_work_uses_constant_trip_counts`
- `egglog::planning::tests::rectangular_candidates_retain_expensive_but_legal_recomputation`
- `egglog::planning::tests::flat_and_ranked_collectives_share_dimension_metadata`
- `egglog::planning::tests::ranked_inputs_keep_their_independent_coordinate_mappings`
- `egglog::planning::tests::rectangular_maps_expand_launch_without_expanding_row_capacity`
- `egglog::planning::tests::rectangular_maps_select_arbitrary_rank_and_preserve_sequential_prefixes`
- `egglog::planning::tests::rectangular_planning_and_emission_use_fused_structure`
- `egglog::planning::tests::rectangular_runtime_dimensions_must_be_uniform_across_outer_coordinates`
- `egglog::planning::tests::kernel_policies_distinguish_compaction_atomics_and_native_scans`
- `egglog::planning::tests::scan_epilogues_require_pointwise_reads_and_completed_captures`
- `egglog::planning::tests::retained_fusion_outputs_block_motion_when_any_member_depends_on_the_iteration`
- `egglog::planning::tests::result_tree_counts_are_available_to_fusion_choices`
- `egglog::planning::tests::segmented_collectives_select_workgroups_for_each_outer_coordinate`
- `egglog::planning::tests::whole_row_fusion_preserves_conflicting_callback_effects`
- `egglog::planning::tests::subgroup_addition_is_opt_in_and_uses_small_segments`
- `egglog::to_ssa::tests::bounded_filter_output_does_not_use_its_packed_backing_as_a_length`
- `egglog::to_ssa::tests::collective_phase_accesses_exclude_unused_inputs_and_producer_captures`
- `egglog::to_ssa::tests::fused_intermediate_element_types_do_not_restrict_final_reuse`
- `egglog::to_ssa::tests::fused_outputs_reuse_distinct_consumed_inputs`
- `egglog::to_ssa::tests::fused_map_chain_keeps_permission_to_reuse_its_external_input`
- `egglog::to_ssa::tests::input_length_uses_do_not_require_a_separate_dispatch`
- `egglog::to_ssa::tests::independent_writers_cannot_both_reuse_one_input`
- `egglog::to_ssa::tests::in_place_results_keep_the_host_input_binding_and_upload_role`
- `egglog::to_ssa::tests::multi_input_map_can_reuse_its_nonprimary_unique_input`
- `egglog::to_ssa::tests::independent_entries_keep_their_own_dispatches_and_results`
- `egglog::to_ssa::tests::length_observers_do_not_block_content_reuse`
- `egglog::to_ssa::tests::reads_before_consuming_updates_remain_materialized`
- `egglog::to_ssa::tests::runtime_collective_scratch_matches_its_bounded_chunk_grid`
- `egglog::to_ssa::tests::reuse_requires_ownership_pointwise_access_and_no_live_alias`
- `egglog::to_ssa::tests::scalar_projection_setup_is_evaluated_inside_its_map`
- `egglog::to_ssa::tests::sliced_fused_map_normalizes`
- `egglog::to_ssa::tests::tuple_of_views_uses_the_tlc_component_bindings`
- `ssa::optimize::tests::branch_clamp_reuses_normalization_and_dependent_projection`
- `ssa::optimize::tests::division_and_remainder_used_by_a_condition_are_reused_in_both_arms`
- `ssa::optimize::tests::division_and_remainder_are_reused_from_enclosing_loop_scopes`
- `ssa::optimize::tests::division_reuse_respects_loop_dominance_and_carried_values`
