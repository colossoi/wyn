//! Rules are registered by phase. This is the production execution order.
use super::{
    cost, extract, optimization, Fused, HostPrepared, Imported, InterfacesPrepared, OptimizeError,
    Optimized, Placed, Program, ScalarOptimization, Scheduled,
};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::PipelineTopologyPolicy;
use egglog_engine::Write;
use wyn_base::timing;

pub(super) const SCHEMA: &str = concat!(
    include_str!("schema.egg"),
    include_str!("scalar_safety.egg"),
    include_str!("collection_semantics.egg"),
    include_str!("loop_parameters.egg")
);
pub(super) const IMPORT_TYPES: &str = "(run-schedule (saturate value-types))";

pub fn fuse(mut program: Program<Imported>) -> Result<Program<Fused>, OptimizeError> {
    program.graph.parse_and_run_program(
        None,
        concat!(
            include_str!("input_updates.egg"),
            include_str!("loop_dependencies.egg"),
            include_str!("row_shapes.egg"),
            include_str!("array_shapes.egg"),
            "(run-schedule (saturate collection-semantics) (saturate input-updates)
                       (saturate loop-dependencies) (saturate row-shapes)
                       (saturate collection-semantics) (saturate row-shapes)
                       (saturate (seq array-shapes row-shapes)))"
        ),
    )?;
    for (fact, message) in [
        ("UnequalRowExtents", "array literal rows must have the same shape"),
        (
            "VaryingRows",
            "map callback results must have the same array shape",
        ),
    ] {
        if program.graph.get_size(fact) != 0 {
            return Err(OptimizeError::Output(message.into()));
        }
    }
    timing::time("egglog / SOAC fusion", || super::fusion::run(&mut program.graph))?;
    Ok(program.advance(|_| Fused))
}

pub fn optimize(program: Program<Fused>) -> Result<Program<Optimized>, OptimizeError> {
    optimize_with_policy(program, ScalarOptimization::Full)
}

pub fn optimize_with_policy(
    mut program: Program<Fused>,
    policy: ScalarOptimization,
) -> Result<Program<Optimized>, OptimizeError> {
    timing::time("egglog / scalar folding", || {
        program.graph.parse_and_run_program(None, "(run-schedule (saturate scalar-folding))")
    })?;
    timing::time("egglog / optimization loop", || {
        optimization::run(
            &mut program,
            &[
                "loop-local",
                "loop-equivalence",
                "loop-dependencies",
                "loop-liveness",
                "loop-candidates",
                "loop-fusion",
                "loop-revisit",
                "guarded-loop-analysis",
                "guarded-loop-check",
                "guarded-loop-select",
                "guarded-loop-apply",
            ],
        )
    })?;
    if policy == ScalarOptimization::Basic {
        program.graph.parse_and_run_program(
            None,
            concat!(
                include_str!("scalar_outline.egg"),
                "(run-schedule (saturate scalar-outline))"
            ),
        )?;
    }
    program.graph.parse_and_run_program(
        None,
        concat!(
            include_str!("active_dependencies.egg"),
            "(run-schedule (saturate loop-dependencies) (saturate active-dependencies))"
        ),
    )?;
    Ok(program.advance(|_| Optimized))
}

pub fn place(
    program: Program<Optimized>,
    topology: PipelineTopologyPolicy,
) -> Result<Program<Placed>, OptimizeError> {
    place_with_cost_model(program, topology, cost::CostModel::default())
}
pub fn place_with_cost_model(
    mut program: Program<Optimized>,
    topology: PipelineTopologyPolicy,
    costs: cost::CostModel,
) -> Result<Program<Placed>, OptimizeError> {
    costs.validate().map_err(|message| OptimizeError::Output(message.into()))?;
    if topology == PipelineTopologyPolicy::AllowGenerated {
        program.graph.parse_and_run_program(None, "(GeneratedStages)")?;
    }
    program.graph.parse_and_run_program(None, include_str!("value_reads.egg"))?;
    if program.graph.get_size("EntryOutputLayout") != 0 {
        program.graph.parse_and_run_program(
            None,
            concat!(
                include_str!("output_layout.egg"),
                "(run-schedule (saturate output-layout) original-row-steps
                           (saturate (seq output-layout value-reads)) choose-field-writers place-backed-fields copy-fields
                           (saturate output-layout) copy-rows (saturate output-layout)
                           (saturate (seq value-types loop-dependencies active-dependencies)))"
            ),
        )?;
    }
    Ok(program.advance(|_| Placed))
}

pub(super) const CANDIDATES: &str = concat!(
    include_str!("iteration_domains.egg"),
    "(unstable-combined-ruleset scalar-planning publication-shapes scalar-safety result-slots)",
    include_str!("publication_shapes.egg"),
    include_str!("lane_independence.egg"),
    include_str!("execution_candidates.egg")
);
pub(super) const ORDER_EVENTS: &str =
    "(run-schedule (saturate selected-region-uses) (saturate selected-region-order))";
pub(super) const SELECT_LAUNCH: &str = concat!(
    include_str!("launch_witnesses.egg"),
    include_str!("selected_entries.egg"),
    include_str!("host_scalar.egg"),
    include_str!("kernels.egg"),
    "(run-schedule selected-writer-ranks selected-writer-numbers selected-writers (saturate selected-entries) (saturate selected-launches) (saturate serial-stages) (saturate selected-loop-bodies) (saturate selected-loop-fields)
        (saturate (seq kernel-extraction host-planning value-types array-shapes publication-shapes))
        (saturate kernel-partition) (saturate kernel-bindings) (saturate loop-dependencies)
        (saturate (seq kernel-uses value-reads)) (saturate scalar-graph) (saturate migrate)
        (saturate (seq transfer-uses kernel-uses value-reads)))");

pub fn schedule(program: Program<Placed>) -> Result<Program<Scheduled>, OptimizeError> {
    schedule_with_cost_model(program, false, cost::CostModel::default())
}
pub fn schedule_with_cost_model(
    mut program: Program<Placed>,
    _subgroups: bool,
    costs: cost::CostModel,
) -> Result<Program<Scheduled>, OptimizeError> {
    costs.validate().map_err(|message| OptimizeError::Output(message.into()))?;
    for source in [include_str!("integer_bounds.egg"), CANDIDATES] {
        program.graph.parse_and_run_program(None, source)?;
    }
    populate_fixed_storage(&mut program)?;
    program.graph.parse_and_run_program(None, "(run-schedule (saturate select-iteration) (saturate destination-boundaries)
                       (saturate (seq value-types collection-semantics row-shapes array-shapes scalar-planning))
                       (saturate ranked-domains) (saturate scalar-planning)
                       (saturate (seq value-types axis-bounds scalar-planning integer-bounds)) (saturate branch-uses) (saturate execution-candidates)
                       (saturate callback-independence) (saturate (seq lane-independence integer-bounds)))")?;
    let selected = timing::time("egglog / select schedule", || {
        extract::select_schedule(&mut program.graph, costs.resident_workgroups)
    })?;
    Ok(program.advance(|_| Scheduled(selected)))
}

pub(super) const STORAGE: &str = concat!(
    include_str!("allocation_shapes.egg"),
    include_str!("array_layouts.egg"),
    include_str!("private_layouts.egg"),
    include_str!("region_storage.egg"),
    include_str!("merge_storage.egg"),
    include_str!("control_layouts.egg")
);
pub(super) const SELECT_STORAGE: &str =
    "(run-schedule layout-slots input-slots storage-costs zero-costs (saturate selected-storage))";

pub(super) fn plan_baseline_storage(program: &mut Program<Scheduled>) -> Result<(), OptimizeError> {
    program.graph.parse_and_run_program(None, STORAGE)?;
    program.graph.parse_and_run_program(
        None,
        "(run-schedule (saturate port-storage) (saturate storage-facts) (saturate shape-vectors) complete-shapes
        (saturate layout-roots) (saturate (seq layout-views layout-strides)) layout-formals
        (saturate (seq layout-views layout-strides)) (saturate layout-actions)
        (saturate allocation-sources) (saturate (seq loop-memory layout-strides)) fixed-loop-axes (saturate (seq number-loop-members layout-strides))
        (saturate loop-bounds) (saturate rewrite-memory-loops) (saturate loop-allocation) (saturate (seq size-loop-slots rewrite-memory-loops)) (saturate (seq publish-memory-loops allocation-sources))
        (saturate allocation-sources) range-shapes preferred-shape-source (saturate other-shape-source)
        bounded-allocation (saturate other-shape-source))",
    )?;
    program.graph.parse_and_run_program(
        None,
        "(run-schedule (saturate private-layouts) (saturate (seq private-bounds layout-strides)) writer-allocations (saturate private-inits)
        (saturate join-edges) (saturate join-words) (saturate join-bindings)
        fixed-capacities view-widths shader-widths host-widths domain-fallback domain-capacities
        private-results (saturate buffer-results) (saturate copy-back-loops))",
    )?;
    program.graph.parse_and_run_program(
        None,
        concat!(
            include_str!("host_captures.egg"),
            "(run-schedule (saturate (seq host-planning value-reads)) capture-defaults host-captures)"
        ),
    )?;
    program.graph.parse_and_run_program(
        None,
        concat!(
            include_str!("entry_backing.egg"),
            "(run-schedule (saturate metadata-reads) (saturate (seq entry-storage value-reads)) entry-interference (saturate backing-candidates) (saturate assign-entry-storage) (saturate preserve-entry-outputs))"
        ),
    )?;
    program.graph.parse_and_run_program(
        None,
        concat!(
            include_str!("loop_allocations.egg"),
            "(run-schedule (saturate (seq select-updates loop-memory layout-strides)) (saturate (seq row-loop-allocations loop-memory layout-strides)))"
        ),
    )?;
    Ok(())
}

pub fn prepare_interfaces(
    mut program: Program<Scheduled>,
) -> Result<Program<InterfacesPrepared>, OptimizeError> {
    plan_baseline_storage(&mut program)?;
    program.graph.parse_and_run_program(
        None,
        concat!(
            include_str!("double_buffer.egg"),
            "(run-schedule inspect-loop-views (saturate double-buffer) (saturate pack-hoisted-blocks) apply-double-buffer lane-bindings)"
        ),
    )?;
    extract::plan_storage(&mut program.graph, &mut program.stage.0)?;
    Ok(program.advance(|stage| InterfacesPrepared(stage.0)))
}

pub fn prepare_host(
    mut program: Program<InterfacesPrepared>,
) -> Result<Program<HostPrepared>, OptimizeError> {
    program.graph.parse_and_run_program(
        None,
        concat!(
            include_str!("partial_reuse.egg"),
            "(run-schedule (saturate nested-activations) (saturate partial-reuse))"
        ),
    )?;
    extract::read_partial_reuse(&program.graph, &mut program.stage.0)?;
    Ok(program.advance(|stage| HostPrepared(stage.0)))
}

fn populate_fixed_storage(program: &mut Program<Placed>) -> Result<(), OptimizeError> {
    let types = &mut program.types;
    program.graph.update(|mut db| {
        for id in 0..types.len() as u32 {
            let ty = types::strip_existentials(types.resolve(id));
            if ty.is_array() || ty.is_vec() || matches!(ty, Type::Constructed(TypeName::Tuple(_), _)) {
                if let Some(physical) = fixed_value_storage(ty) {
                    let value = db.add("TypeRef", i64::from(id))?;
                    if let Some(bytes) = crate::ssa::layout::storage_elem_stride(&physical) {
                        db.add("StorageWords", (value, i64::from(bytes.div_ceil(4))))?;
                    }
                    let physical = db.add("TypeRef", i64::from(types.intern(&physical)))?;
                    db.set("FixedValueStorage", value, physical)?;
                }
            }
        }
        Ok(())
    })?;
    Ok(())
}

// A private value owns its cells. A dynamic axis needs a separate capacity proof.
fn fixed_value_storage(ty: &Type) -> Option<Type> {
    let ty = types::strip_existentials(ty);
    if ty.is_array() {
        let n = types::fixed_collection_size(ty)?;
        let elem = fixed_value_storage(&types::collection_element(ty)?)?;
        return Some(types::sized_array(n, elem));
    }
    if let Type::Constructed(name @ TypeName::Tuple(_), fields) = ty {
        return Some(Type::Constructed(
            name.clone(),
            fields.iter().map(fixed_value_storage).collect::<Option<_>>()?,
        ));
    }
    Some(ty.clone())
}
