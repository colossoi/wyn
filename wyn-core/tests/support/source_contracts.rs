//! Source-to-artifact integration contracts that need structured assertions.
use super::pipeline;
use wyn_core::{CodegenTarget, PipelineTopologyPolicy};

fn compile_thru_ssa(source: &str) -> wyn_core::error::Result<wyn_core::ssa::stage::Elaborated> {
    let source = pipeline::source(source);
    Ok(pipeline::lower_with_options(
        &source,
        CodegenTarget::Portable,
        wyn_core::egglog::ScalarOptimization::Full,
        PipelineTopologyPolicy::AllowGenerated,
    ))
}
fn compile_to_spirv_output(source: &str) -> wyn_core::error::Result<wyn_core::Lowered> {
    wyn_core::lower_ssa_to_spirv(compile_thru_ssa(source)?)
}

mod source_pipeline {
    #[test]
    fn memory_rewrites_reach_both_backends() {
        shaders(
            "entry reduce_once(xs:[]i32) [4]i32=map(|p|reduce((+),0i32,xs),iota(4))
                 entry scan_once(xs:[]i32,j:i32) [4]i32=map(|p|scan((+),0i32,xs)[j],iota(4))
                 entry branch(xs:[]i32,b:bool) i32=if b then reduce((+),0i32,xs) else 0i32
                 entry loop_once(xs:[]i32,n:i32) i32=loop x=0i32 for i<n do x+reduce((+),0i32,xs)
                 entry slices(xs:[]i32) [2]i32=map(|x|x+1,xs[1..7][2..4])",
        );
    }

    #[test]
    fn view_transfers_preserve_nested_array_ranks() {
        for source in [
            "entry chosen(xs:[100][3]i32,flag:i32) [100][3]i32 =
         if flag>0 then xs else map(|row|map(|x|x+1,row),xs)",
            include_str!("../../../tests/compiler/library/ranked_view_copies.wyn"),
        ] {
            shaders(source);
        }
    }

    #[test]
    fn dispatch_branch_scalar_projections_do_not_copy_array_siblings() {
        let ssa = compile_thru_ssa(include_str!(
            "../../../tests/compiler/library/dispatch_loop_products.wyn"
        ))
        .unwrap();
        let output = wyn_core::lower_ssa_to_wgsl_with_program(ssa.clone()).unwrap();
        wyn_core::lower_ssa_to_spirv(ssa).unwrap();
        let module = naga::front::wgsl::parse_str(&output.wgsl).unwrap();
        super::super::validate(module.clone());
        let interface = &output.program.interface;
        let loops = interface
            .dispatch_loops
            .iter()
            .filter_map(|loop_| {
                let wyn_core::host::Pipeline::Compute(pipeline) = &interface.pipelines[loop_.pipeline]
                else {
                    return None;
                };
                (pipeline.stages[loop_.setup].owner == "projected").then_some((loop_, pipeline))
            })
            .collect::<Vec<_>>();
        let [(loop_, pipeline)] = loops.as_slice() else {
            panic!("projected must retain one distributed loop");
        };
        assert!(!loop_.body.is_empty());
        for &stage in &loop_.body {
            let shader = &pipeline.stages[stage].entry_point;
            let step = module.entry_points.iter().find(|entry| &entry.name == shader).unwrap();
            assert!(
                step.function.local_variables.iter().all(|(_, variable)| {
                    !matches!(module.types[variable.ty].inner, naga::TypeInner::Array { .. })
                }),
                "{shader} must not materialize the carried array"
            );
        }
    }

    #[test]
    #[ignore = "general cooperative shared-array lowering is not currently implemented"]
    fn cooperative_branch_results_stay_shared_across_calls_and_updates() {
        let module = shaders(include_str!(
            "../../../fluid-simulation/test/repro_shared_branch_transfer.wyn"
        ));
        assert!(module.entry_points.iter().any(|entry| entry.workgroup_size[0] > 1));
        assert!(module.global_variables.iter().any(|(_, v)| v.space == naga::AddressSpace::WorkGroup));
        for function in
            module.functions.iter().map(|(_, f)| f).chain(module.entry_points.iter().map(|e| &e.function))
        {
            assert!(
                function.local_variables.iter().all(|(_, variable)| {
                    !matches!(module.types[variable.ty].inner, naga::TypeInner::Array { .. })
                }),
                "cooperative array results must not be copied into per-lane arrays"
            );
        }
    }

    #[test]
    fn simultaneous_loop_transfers_reach_both_backends() {
        shaders(include_str!(
            "../../../fluid-simulation/test/repro_shared_loop_swap.wyn"
        ));
    }

    #[test]
    fn memory_transfers_preserve_empty_arrays_and_projected_fields() {
        shaders(include_str!(
            "../../../tests/compiler/cases/loop_local_tuple_collectives.wyn"
        ));
        shaders("entry empty(flag:bool) [0]i32 = if flag then replicate(0,1i32) else replicate(0,2i32)");
        shaders(
            "entry empty_count(n:i32) i32=length(if n>0 then replicate(0,0i32) else replicate(2,7i32))",
        );
    }

    use super::*;
    use naga::{Expression, Statement};
    use wyn_core::{lower_ssa_to_spirv, lower_ssa_to_wgsl};
    fn placement_shaders(source: &str, inspect: impl FnMut(&naga::Module)) {
        super::super::placement_shaders(source, inspect);
    }
    fn shaders(source: &str) -> naga::Module {
        let program = compile_thru_ssa(source).unwrap_or_else(|error| panic!("{error}\n{source}"));
        let wgsl = lower_ssa_to_wgsl(program.clone()).unwrap_or_else(|error| panic!("{error}\n{source}"));
        let module = naga::front::wgsl::parse_str(&wgsl)
            .unwrap_or_else(|error| panic!("{}\n{wgsl}", error.emit_to_string(&wgsl)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{error:?}\n{wgsl}"));
        let binary = lower_ssa_to_spirv(program).unwrap_or_else(|error| panic!("{error}\n{source}"));
        wspirv::dr::load_words(&binary.spirv).expect("valid SPIR-V encoding");
        module
    }
    fn storage_loads(function: &naga::Function, global: naga::Handle<naga::GlobalVariable>) -> usize {
        function
            .expressions
            .iter()
            .filter(|(_, expression)| {
                let Expression::Load { pointer } = expression else {
                    return false;
                };
                let mut pointer = *pointer;
                loop {
                    match function.expressions[pointer] {
                        Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                            pointer = base
                        }
                        Expression::GlobalVariable(value) => return value == global,
                        _ => return false,
                    }
                }
            })
            .count()
    }
    fn guarded_loops(block: &naga::Block, depth: usize) -> Vec<usize> {
        block
            .iter()
            .flat_map(|statement| match statement {
                Statement::If { accept, reject, .. } => {
                    let mut loops = guarded_loops(accept, depth + 1);
                    loops.extend(guarded_loops(reject, depth + 1));
                    loops
                }
                Statement::Loop { body, .. } => {
                    let mut loops = vec![depth];
                    loops.extend(guarded_loops(body, depth));
                    loops
                }
                Statement::Block(block) => guarded_loops(block, depth),
                _ => Vec::new(),
            })
            .collect()
    }
    fn visit_loop_depths(block: &naga::Block, depth: usize, visit: &mut impl FnMut(&Statement, usize)) {
        for statement in block.iter() {
            visit(statement, depth);
            match statement {
                Statement::Loop { body, continuing, .. } => {
                    visit_loop_depths(body, depth + 1, visit);
                    visit_loop_depths(continuing, depth + 1, visit);
                }
                Statement::If { accept, reject, .. } => {
                    visit_loop_depths(accept, depth, visit);
                    visit_loop_depths(reject, depth, visit);
                }
                Statement::Block(block) => visit_loop_depths(block, depth, visit),
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        visit_loop_depths(&case.body, depth, visit);
                    }
                }
                _ => {}
            }
        }
    }
    #[test]
    fn fused_collectives_share_producer_elements() {
        let module = shaders(include_str!(
            "../../../tests/compiler/library/fused_collectives_share_producer_elements.wyn"
        ));
        let input = module
            .global_variables
            .iter()
            .find(|(_, v)| v.binding.as_ref().is_some_and(|b| b.group == 0 && b.binding == 0))
            .unwrap()
            .0;
        assert_eq!(
            module.entry_points.iter().map(|entry| storage_loads(&entry.function, input)).sum::<usize>(),
            1,
            "one input load feeds both reductions across all dispatches"
        );
    }
    #[test]
    fn radix_scratch_initializer_has_no_array_allocation() {
        let source = format!(
            "{}\n entry main(xs: []i32) []i32 = radix_sort_step(xs, |i:i32,x:i32| (x >> i) & 1, 0)",
            include_str!("../../../pkg/sort/src/radix_sort.wyn")
        );
        let compiled =
            wyn_core::lower_ssa_to_wgsl_with_program(compile_thru_ssa(&source).unwrap()).unwrap();
        let entry = &compiled.program.entries[0];
        let arrays = entry.allocations().filter(|allocation| matches!(allocation,
        wyn_core::host::Allocation::Buffer { bytes, .. } if !matches!(bytes, wyn_core::host::Expr::Integer(_))
    )).count();
        let [result] = entry.results.as_slice() else {
            panic!("one sorted output");
        };
        assert_ne!(entry.inputs.first(), Some(result), "the input must remain intact");
        assert!(entry.allocations().any(|allocation| allocation.resource() == *result));
        assert_eq!(
            compiled
                .program
                .interface
                .frame_graph
                .passes
                .iter()
                .filter(|pass| pass.writes.iter().any(|access| access.resource == result.0))
                .count(),
            1,
            "write the sorted output directly"
        );
        assert!(
            arrays <= 10,
            "{arrays} variable allocations exceed the component-wise scan baseline\n{:?}",
            entry.allocations().collect::<Vec<_>>()
        );
    }
    #[test]
    fn radix_host_loop_dispatches_three_phases_per_pass() {
        let source = format!(
            "{}\n entry main(xs: []i32) []i32 = radix_sort(32, i32.get_bit, xs)",
            include_str!("../../../pkg/sort/src/radix_sort.wyn")
        );
        let compiled =
            wyn_core::lower_ssa_to_wgsl_with_program(compile_thru_ssa(&source).unwrap()).unwrap();
        let [entry] = compiled.program.entries.as_slice() else {
            panic!("expected one host entry");
        };
        let loops: Vec<_> = entry
            .operations
            .iter()
            .filter_map(|operation| match operation {
                wyn_core::host::Operation::Loop { body, .. } => Some(body),
                _ => None,
            })
            .collect();
        let [body] = loops.as_slice() else {
            panic!("expected one host loop");
        };
        assert_eq!(
            body.iter()
                .filter(|operation| matches!(operation, wyn_core::host::Operation::Dispatch { .. }))
                .count(),
            3
        );
    }
    #[test]
    fn record_update_resource_fields_resolve_before_shader_emission() {
        placement_shaders(
        include_str!("../../../tests/compiler/library/record_update_resource_fields_resolve_before_shader_emission.wyn"),
        |_| {},
    );
    }
    #[test]
    fn selected_record_expansion_is_used_as_a_helper_argument() {
        // The redundant differences survive early TLC simplification and keep
        // repack above the early inlining threshold; egglog reduces them to zero.
        let module = shaders(include_str!(
            "../../../tests/compiler/library/selected_record_expansion_is_used_as_a_helper_argument.wyn"
        ));
        assert!(
            module.functions.iter().all(|(_, function)| {
                !function.name.as_deref().is_some_and(|name| name.contains("repack"))
            }),
            "the expanded record must not leave a callable repacking helper"
        );
    }
    #[test]
    fn shared_branch_producers_keep_one_guarded_loop() {
        let source = include_str!("../../../testfiles/regressions/shared_branch_producer.wyn");
        for (consumer, loops) in [
            ("if y > 1.0 then color else color * 0.8", 1),
            (
                "if y > 1.0 then (if y > 2.0 then color else @[0.0,0.0,0.0,0.0])
             else (if y < 0.0 then color * 0.8 else @[0.0,0.0,0.0,0.0])",
                1,
            ),
        ] {
            let source = source.replace("if y > 1.0 then color else color * 0.8", consumer);
            let module = shaders(&source);
            let fragment = &module
                .entry_points
                .iter()
                .find(|e| e.stage == naga::ShaderStage::Fragment)
                .unwrap()
                .function;
            let depths = guarded_loops(&fragment.body, 0);
            assert_eq!(depths.len(), loops, "{source}");
            assert!(
                depths.iter().all(|&depth| depth > 0),
                "producer escaped its x guard: {source}"
            );
        }
    }
    #[test]
    fn enclosing_producer_is_shared_across_nested_consumer_guards() {
        let source = include_str!("../../../testfiles/regressions/shared_branch_producer.wyn").replace(
            "if y > 1.0 then color else color * 0.8",
            "if y > 1.0 then color else if y < 0.0 then @[0.0,0.0,0.0,0.0] else color * 0.8",
        );
        let module = shaders(&source);
        let fragment =
            &module.entry_points.iter().find(|e| e.stage == naga::ShaderStage::Fragment).unwrap().function;
        let depths = guarded_loops(&fragment.body, 0);
        assert_eq!(depths.len(), 1);
        assert!(depths[0] > 0, "producer must retain its own guard");
    }
    #[test]
    fn resource_records_passed_to_helpers_reach_both_backends() {
        placement_shaders(
        include_str!("../../../tests/compiler/library/enclosing_producer_is_shared_across_nested_consumer_guards.wyn"),
        |_| {},
    );
    }
    #[test]
    fn scans_and_reductions_use_one_shared_bank_per_phase() {
        let reduce = shaders(include_str!(
            "../../../tests/compiler/library/resource_records_passed_to_helpers_reach_both_backends.wyn"
        ));
        let scan = shaders(include_str!(
            "../../../tests/compiler/library/scans_and_reductions_use_one_shared_bank_per_phase.wyn"
        ));
        let shared = |module: &naga::Module| {
            module.global_variables.iter().filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup).count()
        };
        assert!(shared(&reduce) > 0);
        assert_eq!(
            shared(&reduce),
            shared(&scan),
            "scans reuse their bank after a read barrier"
        );
    }
    #[test]
    fn local_map_captures_are_computed_before_the_element_loop() {
        // Keep these traversals above the small-loop expansion limit.
        let module = shaders(include_str!(
            "../../../tests/compiler/library/local_map_captures_are_computed_before_the_element_loop.wyn"
        ));
        let [entry] = module.entry_points.as_slice() else {
            panic!("one traversal entry");
        };
        let expressions = &entry.function.expressions;
        let mut element_loops = 0;
        visit_loop_depths(&entry.function.body, 0, &mut |statement, _| {
            let Statement::Loop { body, .. } = statement else {
                return;
            };
            let writes_element = body.iter().any(|statement| match statement {
                Statement::Emit(range) => range.clone().any(|expression| {
                    matches!(expressions[expression],
                        Expression::Binary { op: naga::BinaryOperator::Modulo, right, .. }
                        if matches!(expressions[right], Expression::Literal(naga::Literal::I32(32))))
                }),
                _ => false,
            });
            if writes_element {
                element_loops += 1;
                visit_loop_depths(body, 0, &mut |statement, _| {
                    assert!(
                        !matches!(statement, Statement::Loop { .. } | Statement::ControlBarrier(_)),
                        "captured scan must execute outside the output element loop"
                    );
                });
            }
        });
        assert_eq!(element_loops, 1, "fixture retains the mapped element traversal");
    }
    #[test]
    fn batched_traversal_has_shared_state_and_no_partial_lane_barriers() {
        fn inspect(block: &naga::Block, conditional: bool) -> usize {
            let mut barriers = 0;
            for statement in block.iter() {
                match statement {
                    Statement::ControlBarrier(_) | Statement::WorkGroupUniformLoad { .. } => {
                        assert!(!conditional, "traversal barrier inside a partial-lane branch");
                        barriers += 1;
                    }
                    Statement::If { accept, reject, .. } => {
                        barriers += inspect(accept, true) + inspect(reject, true);
                    }
                    Statement::Loop { body, continuing, .. } => {
                        barriers += inspect(body, conditional) + inspect(continuing, conditional);
                    }
                    Statement::Block(block) => barriers += inspect(block, conditional),
                    _ => {}
                }
            }
            barriers
        }
        let module = shaders(include_str!(
            "../../../fluid-simulation/test/batched_traversal.wyn"
        ));
        assert!(module.global_variables.iter().any(|(_, v)| v.space == naga::AddressSpace::WorkGroup));
        let mut barriers = 0;
        for function in
            module.functions.iter().map(|(_, f)| f).chain(module.entry_points.iter().map(|e| &e.function))
        {
            barriers += inspect(&function.body, false);
        }
        assert!(barriers > 2, "traversal must execute cooperative collectives");
        assert_eq!(
            module.entry_points.len(),
            1,
            "traversal should stay in one kernel"
        );
        assert!(
            module.entry_points[0].workgroup_size[0] > 1,
            "queries need a parallel workgroup"
        );
    }
    #[test]
    fn scan_driven_while_uses_shared_storage_within_the_portable_budget() {
        for (width, shared) in [(8, true), (2048, false)] {
            let source = format!(
                "entry prefix_loop(xs:[][{width}]i32) []i32 =
                    map(|row|
                        let (prefix, _remaining) = loop (prefix, remaining) = (row, row[0])
                            while remaining > 0 do
                                let next = scan((+), 0i32, prefix) in
                                (next, if next[{last}] > 0 then remaining - 1 else 0) in
                        prefix[{last}], xs)",
                last = width - 1,
            );
            let module = shaders(&source);
            assert_eq!(
                module.global_variables.iter().any(|(_, v)| v.space == naga::AddressSpace::WorkGroup),
                shared,
                "shared storage for a {width}-element loop carry",
            );
        }
    }
    #[test]
    fn ranked_bucket_scatter_inside_map_reaches_both_backends() {
        shaders(include_str!("../../../tests/compiler/library/batched_traversal_has_shared_state_and_no_partial_lane_barriers.wyn"));
    }
    #[test]
    fn nested_updates_capture_destinations_and_cross_control_boundaries() {
        shaders(include_str!(
            "../../../tests/compiler/library/nested_update_destinations.wyn"
        ));
    }
    #[test]
    fn independent_scalar_results_do_not_share_a_host_resource() {
        let source = include_str!("../../../testfiles/scalar_epilogues.wyn");
        let output = wyn_core::lower_ssa_to_wgsl_with_program(compile_thru_ssa(source).unwrap()).unwrap();
        let mut resources = std::collections::BTreeMap::new();
        for pipeline in &output.program.interface.pipelines {
            let wyn_core::host::Pipeline::Compute(pipeline) = pipeline else {
                continue;
            };
            for binding in &pipeline.bindings {
                if let wyn_core::host::Binding::StorageBuffer {
                    set,
                    binding,
                    resource: Some(name),
                    access,
                    usage,
                    members,
                    ..
                } = binding
                {
                    use wyn_core::host::{Access, BufferUsage};
                    assert!(!name.is_empty());
                    let parameter_layout = (*access == Access::ReadOnly
                        && *usage == BufferUsage::Input
                        && !members.is_empty())
                    .then(|| members.iter().map(|m| (&m.name, m.offset, m.size)).collect::<Vec<_>>());
                    if let Some((previous, layout)) =
                        resources.insert(name, ((*set, *binding), parameter_layout.clone()))
                    {
                        assert!(
                            previous == (*set, *binding)
                                || (layout.is_some() && layout == parameter_layout),
                            "only matching read-only parameter blocks may share a host identity"
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn runtime_array_metadata_shares_storage_and_fits_binding_limits() {
        for (source, limit, metadata_words) in [
            (
                include_str!("../../../testfiles/regressions/runtime_array_three_outputs.wyn"),
                8,
                0,
            ),
            (
                include_str!("../../../testfiles/regressions/runtime_array_four_inputs.wyn"),
                6,
                4,
            ),
        ] {
            let output =
                wyn_core::lower_ssa_to_wgsl_with_program(compile_thru_ssa(source).unwrap()).unwrap();
            let [wyn_core::host::Pipeline::Compute(pipeline)] =
                output.program.interface.pipelines.as_slice()
            else {
                panic!("compute pipeline");
            };
            for stage in &pipeline.stages {
                let storage_bindings = pipeline
                    .bindings
                    .iter()
                    .enumerate()
                    .filter(|(index, binding)| {
                        matches!(binding, wyn_core::host::Binding::StorageBuffer { .. })
                            && stage.uses.access(*index).is_some()
                    })
                    .count();
                assert!(
                    storage_bindings <= limit,
                    "binding limit exceeded: {storage_bindings} > {limit}"
                );
            }
            let lengths: Vec<_> = output
                .program
                .interface
                .scalar_tasks
                .iter()
                .filter(|task| matches!(task.value, wyn_core::host::ScalarExpr::BufferLength { .. }))
                .collect();
            assert_eq!(
                lengths.len(),
                metadata_words,
                "zipped shader inputs share metadata while host-sized views use host lengths"
            );
            for task in &lengths {
                assert_eq!(task.destination, lengths[0].destination);
                assert_eq!(task.offset % 4, 0);
            }
        }
    }
    #[test]
    fn camera_field_math_is_shared_across_indexing() {
        for (ty, angle) in [("{angle:f32}", "camera.angle"), ("vec2f32", "camera.x")] {
            // Keep the calculation per-element so host capture cannot remove it
            // from the shader whose sharing this regression checks.
            let source = format!(
                "entry main(xs:[]i32,camera:{ty}) []f32 = map(|x|
             let q=f32.sin({angle}+f32(x))
             let values=[x,x+1] in f32(values[i32(f32.abs(q))%2])+q,xs)"
            );
            let module = shaders(&source);
            let sines = module
                .functions
                .iter()
                .map(|(_, f)| f)
                .chain(module.entry_points.iter().map(|e| &e.function))
                .flat_map(|f| f.expressions.iter())
                .filter(|(_, expression)| {
                    matches!(
                        expression,
                        Expression::Math {
                            fun: naga::MathFunction::Sin,
                            ..
                        }
                    )
                })
                .count();
            assert_eq!(sines, 1, "{source}");
        }
    }
}

mod source_host {
    use super::*;
    use wyn_core::host::Pipeline;
    use wyn_core::{host, LoweredWgsl};
    fn pipeline(source: &str) -> LoweredWgsl {
        wyn_core::lower_ssa_to_wgsl_with_program(compile_thru_ssa(source).unwrap()).unwrap()
    }
    fn compile(source: &str) -> naga::Module {
        let source = pipeline::source(source);
        let ssa = pipeline::lower_with_options(
            &source,
            CodegenTarget::Wgsl,
            wyn_core::egglog::ScalarOptimization::Full,
            PipelineTopologyPolicy::AllowGenerated,
        );
        let text = wyn_core::lower_ssa_to_wgsl(ssa).unwrap();
        let module = naga::front::wgsl::parse_str(&text).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        module
    }
    #[test]
    fn loop_local_scratch_annotation_is_consumed_before_codegen() {
        let source = include_str!("../../../tests/compiler/library/loop_local_scratch_annotation_is_consumed_before_codegen_additional.wyn");
        let program = compile_thru_ssa(source).unwrap();
        wyn_core::lower_ssa_to_spirv(program.clone()).unwrap();
        wyn_core::lower_ssa_to_wgsl(program).unwrap();
    }
    #[test]
    fn loop_local_zip_preserves_nested_input_elements() {
        let source = include_str!(
            "../../../tests/compiler/library/loop_local_scratch_annotation_is_consumed_before_codegen.wyn"
        );
        let program = compile_thru_ssa(source).unwrap();
        wyn_core::lower_ssa_to_spirv(program.clone()).unwrap();
        wyn_core::lower_ssa_to_wgsl(program).unwrap();
    }
    #[test]
    fn scalar_output_epilogues_lower_without_a_finish_entry() {
        let module = compile(include_str!("../../../testfiles/scalar_epilogues.wyn"));
        assert_eq!(module.entry_points.len(), 2);
        assert!(module.entry_points.iter().all(|entry| !entry.name.ends_with("finish")));
    }
    #[test]
    fn filter_count_draw_record_is_published_by_compaction() {
        let module = compile(include_str!(
            "../../../tests/compiler/library/scalar_output_epilogues_lower_without_a_finish_entry.wyn"
        ));
        assert_eq!(module.entry_points.len(), 1);
    }
    #[test]
    fn filter_post_map_record_outputs_reach_wgsl() {
        let output = pipeline(include_str!("../../../testfiles/rust_host_filter_post.wyn"));
        crate::validate(naga::front::wgsl::parse_str(&output.wgsl).unwrap());
        assert!(output.wgsl.contains("workgroupBarrier()"), "cooperative filter");
        let [count, records] = output.program.interface.source_results.as_slice() else {
            panic!("filter count and record array");
        };
        assert_eq!(count.layout, host::ResultLayout::Scalar(host::ResultScalar::I32));
        let host::ResultLayout::Array {
            element,
            stride: 8,
            length: None,
        } = &records.layout
        else {
            panic!("runtime-length array of eight-byte records: {:?}", records.layout);
        };
        let host::ResultLayout::Record { fields, size: 8 } = element.as_ref() else {
            panic!("eight-byte record: {element:?}");
        };
        assert_eq!(
            fields.iter().map(|field| (field.name.as_str(), field.offset)).collect::<Vec<_>>(),
            [("value", 0), ("weighted", 4)]
        );
    }
    #[test]
    fn filter_element_read_epilogue_lowers_in_a_separate_dispatch() {
        let module = compile(include_str!(
            "../../../tests/compiler/library/filter_post_map_record_outputs_reach_wgsl.wyn"
        ));
        assert!(module.entry_points.len() >= 2);
    }
    #[test]
    fn runtime_input_lengths_and_output_allocations_share_the_published_bindings() {
        use host::{Binding, Pipeline};
        let output = pipeline(include_str!("../../../tests/compiler/library/filter_element_read_epilogue_lowers_in_a_separate_dispatch.wyn"));
        let module = naga::front::wgsl::parse_str(&output.wgsl).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        assert!(!module.entry_points.iter().any(|e| e
            .function
            .expressions
            .iter()
            .any(|(_, x)| matches!(x, naga::Expression::ArrayLength(_)))));
        let source = output
            .program
            .interface
            .scalar_tasks
            .iter()
            .find_map(|task| match &task.value {
                host::ScalarExpr::BufferLength { source, stride: 4 } => Some(source),
                _ => None,
            })
            .expect("logical input length is supplied by the host");
        let [Pipeline::Compute(p)] = output.program.interface.pipelines.as_slice() else {
            panic!("compute pipeline")
        };
        assert_eq!(p.stages.len(), 1);
        assert_eq!(p.stages[0].owner, "main");
        let result = &output.program.interface.source_results[0];
        let mut capacity = p
            .bindings
            .iter()
            .find_map(|binding| match binding {
                Binding::StorageBuffer {
                    set,
                    binding,
                    length: Some(length),
                    ..
                } if (*set, *binding) == (result.set, result.binding) => Some(length.clone()),
                _ => None,
            })
            .expect("published output has a computed capacity");
        let mut reads = Vec::new();
        capacity.reads_mut(&mut |source, _| reads.push(source.clone()));
        assert_eq!(
            reads.as_slice(),
            &[source.clone()],
            "capacity uses the same source buffer"
        );
        assert!(p.bindings.iter().any(
        |b| matches!(b, Binding::StorageBuffer { members, .. } if members.iter().any(|m| m.name == "bias"))
    ));
        assert!(p.bindings.iter().all(|b| !matches!(b, Binding::PushConstant { .. })));
    }
    #[test]
    fn reduction_publication_has_scratch_writers_readers_and_a_source_result() {
        use host::{Binding, BufferLen, Pipeline};
        let output = pipeline(include_str!("../../../tests/compiler/library/runtime_input_lengths_and_output_allocations_share_the_published_bindings.wyn"));
        let [Pipeline::Compute(p)] = output.program.interface.pipelines.as_slice() else {
            panic!("compute pipeline")
        };
        let [chunks, combine] = p.stages.as_slice() else {
            panic!("chunk reduction followed by combination and publication");
        };
        let host::DispatchSize::Computed { groups, .. } = &chunks.dispatch_size else {
            panic!("collective chunk grid must be bounded");
        };
        let group_count: i64 = groups.iter().map(|count| count.constant().unwrap().unwrap()).product();
        assert!(group_count > 1);
        let scratch = *chunks.writes.iter().find(|binding| combine.reads.contains(binding)).unwrap();
        let Binding::StorageBuffer {
            length: Some(length), ..
        } = &p.bindings[scratch]
        else {
            panic!("scratch storage with a known capacity");
        };
        let capacity = match length {
            BufferLen::Computed { bytes } => bytes.constant().unwrap().unwrap(),
            length => length.resolve_bytes(|_, _| None).unwrap() as i64,
        };
        assert_eq!(capacity, group_count * 4);
        assert!(!combine.writes.contains(&scratch));
        let [result] = output.program.interface.source_results.as_slice() else {
            panic!("one scalar result");
        };
        assert!(combine
            .writes
            .iter()
            .any(|&binding| p.bindings[binding].slot() == Some((result.set, result.binding))));
        assert!(combine.dependencies.contains(&(0, 0)));
        assert_eq!(output.program.interface.frame_graph.passes.len(), 2);
        assert!(output.program.interface.frame_graph.topological_order().is_ok());
    }
    #[test]
    fn scalar_results_after_collectives_are_executed_and_published() {
        let output = pipeline(include_str!("../../../tests/compiler/library/reduction_publication_has_scratch_writers_readers_and_a_source_result.wyn"));
        let [result] = output.program.interface.source_results.as_slice() else {
            panic!("one scalar result");
        };
        let Pipeline::Compute(p) = &output.program.interface.pipelines[result.pipeline_index] else {
            panic!("compute pipeline");
        };
        let [_, publication] = p.stages.as_slice() else {
            panic!("chunk reduction followed by scalar publication");
        };
        assert!(publication
            .writes
            .iter()
            .any(|&binding| p.bindings[binding].slot() == Some((result.set, result.binding))));
        let module = naga::front::wgsl::parse_str(&output.wgsl).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        let combine =
            module.entry_points.iter().find(|entry| entry.name == publication.entry_point).unwrap();
        let expressions = &combine.function.expressions;
        assert!(expressions.iter().any(|(_, expr)| matches!(expr,
            naga::Expression::Binary { op: naga::BinaryOperator::Multiply, right, .. }
                if matches!(expressions[*right], naga::Expression::Literal(naga::Literal::I32(3))))));
    }
    #[test]
    fn computed_graphics_captures_share_the_producer_binding() {
        let program = pipeline(include_str!("../../../testfiles/playground/conway.wyn")).program;
        let [result] = program.interface.source_results.as_slice() else {
            panic!("one computed board");
        };
        let board = program.slot_resource(result.pipeline_index, result.set, result.binding).unwrap();
        assert!(program.interface.pipelines.iter().enumerate().any(|(index, p)| {
            let Pipeline::Graphics(p) = p else { return false };
            p.stages.iter().any(|stage| {
                stage
                    .reads
                    .iter()
                    .any(|&binding| program.binding_resource(index, binding).unwrap() == board)
            })
        }));
    }
    #[test]
    fn host_sized_outputs_publish_uniform_dependencies_and_storage_stride() {
        use host::{Binding, BufferLen, Expr, ScalarSource};
        let source = include_str!("../../../testfiles/regressions/uniform_output_size.wyn")
            .replace("{ resolution: vec3f32 }", "{ padding: f32, resolution: vec3f32 }")
            .replace("([]f32,", "([]vec3f32,")
            .replace(
                "target_load(rendered, @[i % width, i / width], 0u32)",
                "@[f32(i), 0.0, 0.0]",
            );
        let output = pipeline(&source);
        let result = &output.program.interface.source_results[0];
        let Pipeline::Compute(pipeline) = &output.program.interface.pipelines[result.pipeline_index] else {
            panic!("compute")
        };
        let bytes = pipeline
            .bindings
            .iter()
            .find_map(|binding| match binding {
                Binding::StorageBuffer {
                    set,
                    binding,
                    length: Some(BufferLen::Computed { bytes }),
                    ..
                } if (*set, *binding) == (result.set, result.binding) => Some(bytes),
                _ => None,
            })
            .expect("generated output allocation");
        let bytes = match bytes {
            Expr::Max(payload, minimum) if minimum.constant().unwrap() == Some(16) => payload.as_ref(),
            bytes => bytes,
        };
        let Expr::Multiply(_, stride) = bytes else {
            panic!("physical stride in {bytes:?}")
        };
        assert_eq!(**stride, Expr::Integer(16));
        let mut reads = Vec::new();
        bytes.clone().reads_mut(&mut |source, offset| {
            assert!(matches!(source, ScalarSource::Binding { .. }));
            reads.push(*offset);
        });
        // Project the two needed components before emitting parameter reads. Keep
        // std140 offsets and do not touch padding or the unused resolution.z.
        assert_eq!(reads, [16, 20]);
        let whl = output.program.to_whl("uniform.wgsl", host::ShaderFormat::Wgsl).unwrap();
        assert!(whl.contains("wyn-f32-to-i32"));
    }
}

mod source_host_output {
    use super::*;
    use std::collections::BTreeSet;
    use wyn_core::host::{
        Allocation, Binding, Expr, FrameGraph, Operation, Pipeline, Program, ScalarSource, ShaderFormat,
    };
    use wyn_core::lower_ssa_to_wgsl_with_program;
    fn compile(source: &str) -> Program {
        lower_ssa_to_wgsl_with_program(compile_thru_ssa(source).unwrap()).unwrap().program
    }
    fn assert_dependency(graph: &FrameGraph, before: usize, after: usize) {
        let mut pending = graph.passes[after].depends_on.clone();
        let mut visited = BTreeSet::new();
        while let Some(index) = pending.pop() {
            if index == before {
                return;
            }
            if visited.insert(index) {
                pending.extend(&graph.passes[index].depends_on);
            }
        }
        panic!(
            "{} must depend on {}",
            graph.passes[after].name, graph.passes[before].name
        );
    }
    fn check_whl(source: &str) {
        let mut depth = 0i32;
        let mut string = false;
        let mut escaped = false;
        let mut comment = false;
        for c in source.chars() {
            if comment {
                if c == '\n' {
                    comment = false;
                }
                continue;
            }
            if string {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    string = false;
                }
                continue;
            }
            match c {
                ';' => comment = true,
                '"' => string = true,
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    assert!(depth >= 0, "unexpected closing parenthesis in {source}");
                }
                _ => {}
            }
        }
        assert!(!string && depth == 0, "unbalanced WHL: {source}");
    }
    #[test]
    fn runtime_array_joins_wait_for_producers_in_branch_arms() {
        let program = compile(include_str!(
            "../../../tests/compiler/library/runtime_array_joins_wait_for_producers_in_branch_arms_additional.wyn"
        ));
        let graph = &program.interface.frame_graph;
        let [result] = program.entries[0].results.as_slice() else {
            panic!("one returned array");
        };
        let entry = &program.entries[0];
        let branch = entry.operations.iter().find(|operation| {
            matches!(operation, Operation::Choose { outputs, .. } if outputs.contains(result))
        }).expect("the selected branch writes the returned buffer");
        let Operation::Choose { yes, no, .. } = branch else {
            unreachable!()
        };
        for arm in [yes, no] {
            assert!(
                arm.iter().any(|op| match op {
                    Operation::Dispatch { pipeline, stage, .. } => graph.passes.iter().any(|pass| {
                        pass.pipeline_index == *pipeline
                            && pass.stage_index == *stage
                            && pass.writes.iter().any(|access| access.resource == result.0)
                    }),
                    Operation::Choose { outputs, .. } => outputs.contains(result),
                    _ => false,
                }),
                "each arm publishes the shared result"
            );
        }
        assert_eq!(
            entry.allocations().filter(|allocation| allocation.resource() == *result).count(),
            1
        );
        assert!(entry.operations.iter().all(|op| !matches!(op, Operation::JoinBuffer { .. })));
    }
    #[test]
    fn device_computed_trip_counts_are_published_before_the_loop() {
        let program = compile(include_str!(
            "../../../tests/compiler/library/runtime_array_joins_wait_for_producers_in_branch_arms.wyn"
        ));
        let whl = program.to_whl("device_count", ShaderFormat::Wgsl).unwrap();
        assert!(whl.contains("gpu-read-scalar"), "{whl}");
        assert_eq!(
            program.entries[0].operations.iter().filter(|op| matches!(op, Operation::Loop { .. })).count(),
            1
        );
    }
    #[test]
    fn publication_waits_for_all_reduction_results() {
        let program = compile(include_str!(
            "../../../tests/compiler/library/device_computed_trip_counts_are_published_before_the_loop.wyn"
        ));
        let [first, second] = program.entries[0].results.as_slice() else {
            panic!("two reduction results");
        };
        let graph = &program.interface.frame_graph;
        let publication = graph
            .passes
            .iter()
            .position(|pass| {
                [first, second]
                    .iter()
                    .all(|result| pass.writes.iter().any(|access| access.resource == result.0))
            })
            .expect("both results are published together");
        let scratch = &graph.passes[publication].reads;
        assert_eq!(scratch.len(), 2);
        for read in scratch {
            let producer = graph
                .passes
                .iter()
                .enumerate()
                .find_map(|(index, pass)| {
                    (index != publication && pass.writes.contains(read)).then_some(index)
                })
                .expect("each reduction has a scratch writer");
            assert_dependency(graph, producer, publication);
        }
    }
    #[test]
    fn host_program_preserves_compute_phases_and_returns_source_results() {
        let program = compile(include_str!(
            "../../../tests/compiler/library/finish_dispatch_waits_for_all_reduction_results.wyn"
        ));
        let [entry] = program.entries.as_slice() else {
            panic!("one host entry");
        };
        let stages = program
            .interface
            .pipelines
            .iter()
            .map(|p| match p {
                Pipeline::Compute(c) => c.stages.len(),
                Pipeline::Graphics(_) => 0,
            })
            .sum::<usize>();
        assert_eq!(
            entry.operations.iter().filter(|op| matches!(op, Operation::Dispatch { .. })).count(),
            stages
        );
        assert_eq!(entry.results.len(), 1);
        assert!(entry.operations.iter().all(|o| matches!(
            o,
            Operation::Dispatch { .. } | Operation::Scalar { .. } | Operation::Allocate(_)
        )));
        let whl = program.to_whl("scan.wgsl", ShaderFormat::Wgsl).unwrap();
        check_whl(&whl);
        assert_eq!(whl.matches("(gpu-dispatch ").count(), stages);
        assert!(whl.contains("(gpu-alloc "));
        assert!(whl.contains("(gpu-free "));
        assert!(whl.contains(":source-name \"main\""));
    }
    #[test]
    fn rust_recording_api_batches_scan_passes_and_scratch_clears() {
        let program = compile(include_str!("../../../tests/compiler/library/host_program_preserves_compute_phases_and_returns_source_results.wyn"));
        let rust = program.to_rust_wgpu("scan.wgsl", ShaderFormat::Wgsl).unwrap();
        let (wrapper, recording) = rust.split_once("pub fn encode_main(").unwrap();
        assert_eq!(wrapper.matches("queue.submit(").count(), 1);
        assert_eq!(wrapper.matches("create_command_encoder(").count(), 1);
        assert!(!recording.contains("queue.submit("));
        assert!(!recording.contains("create_command_encoder("));
        assert!(recording.contains("encoder.clear_buffer("));
        assert_eq!(recording.matches("pass.dispatch_workgroups(").count(), 3);
    }
    #[test]
    fn integer_capacity_expressions_reach_both_hosts() {
        let program = compile(include_str!(
            "../../../tests/compiler/library/rust_recording_api_batches_scan_passes_and_scratch_clears.wyn"
        ));
        let [entry] = program.entries.as_slice() else {
            panic!("one host entry");
        };
        assert!(entry.allocations().any(
        |a| matches!(a,Allocation::Buffer{bytes,..} if bytes.to_whl().unwrap().contains("host-read-scalar"))
    ));
        let whl = program.to_whl("sizes.wgsl", ShaderFormat::Wgsl).unwrap();
        check_whl(&whl);
        assert!(whl.contains("(wyn-i32-add "), "{whl}");
        assert!(whl.contains("(wyn-i32-mul "), "{whl}");
        assert!(!whl.contains("4294967296"));
        let rust = program.to_rust_wgpu("sizes.wgsl", ShaderFormat::Wgsl).unwrap();
        assert!(rust.contains(".wrapping_add("));
        assert!(rust.contains(".wrapping_mul("));
        assert!(rust.contains("n: &ParameterBuffer"));
        let compact: String = rust.split_whitespace().collect();
        assert!(!rust.contains("n_host: &[u8]"));
        assert!(compact.contains("n.upload(device,encoder)"));
        assert!(compact.contains("support::scalar_bytes(resource_"));
        assert!(!rust.contains("read_host_scalar"));
        assert!(!rust.contains("read_gpu_word"));
        assert!(rust.contains("pub fn encode_main("));
    }
    #[test]
    fn published_shader_names_identify_source_phases_and_stay_consistent() {
        let source = include_str!(
            "../../../tests/compiler/library/integer_capacity_expressions_reach_both_hosts.wyn"
        );
        let ssa = compile_thru_ssa(source).unwrap();
        let names: BTreeSet<_> = ssa.entry_points.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names.len(), ssa.entry_points.len());
        assert_eq!(names.len(), 2, "partial reduction and combine");
        assert!(names.iter().all(|n| n.starts_with("totals_")), "{names:?}");
        let compiled = lower_ssa_to_wgsl_with_program(ssa).unwrap();
        let module = naga::front::wgsl::parse_str(&compiled.wgsl).unwrap();
        let shader_names: BTreeSet<_> = module.entry_points.iter().map(|e| e.name.as_str()).collect();
        for pipeline in &compiled.program.interface.pipelines {
            let Pipeline::Compute(pipeline) = pipeline else {
                panic!("compute pipeline")
            };
            for stage in &pipeline.stages {
                assert_eq!(stage.owner, "totals");
                assert!(shader_names.contains(stage.entry_point.as_str()));
            }
        }
        let graph = &compiled.program.interface.frame_graph;
        let [partials, combine] = graph.passes.as_slice() else {
            panic!("two reduction phases");
        };
        assert!(partials.writes.iter().any(|partial| combine.reads.contains(partial)));
        assert_dependency(graph, 0, 1);
        let source_results = &compiled.program.interface.source_results;
        assert_eq!(
            source_results.iter().map(|result| result.name.as_str()).collect::<Vec<_>>(),
            ["result_0", "result_1"]
        );
        let whl = compiled.program.to_whl("totals.wgsl", ShaderFormat::Wgsl).unwrap();
        let rust = compiled.program.to_rust_wgpu("totals.wgsl", ShaderFormat::Wgsl).unwrap();
        for name in shader_names {
            assert!(
                whl.contains(name) && rust.contains(name),
                "hosts reference {name}"
            );
        }
        for artifact in [&compiled.wgsl, &whl, &rust] {
            for prefix in ["egg_kernel", "egg_resource", "egg_helper"] {
                assert!(!artifact.contains(prefix), "unexpected generated name {prefix}");
            }
        }
    }
    #[test]
    fn rust_allocates_graphics_intermediates_from_host_scalar_expressions() {
        let program = compile(
        include_str!("../../../tests/compiler/library/published_shader_names_identify_source_phases_and_stay_consistent.wyn"),
    );
        let entry = &program.entries[0];
        assert!(program.interface.source_results.is_empty());
        assert!(entry.allocations().any(|a| matches!(a, Allocation::Buffer { .. })));
        let rust = program.to_rust_wgpu("scratch.wgsl", ShaderFormat::Wgsl).unwrap();
        assert!(rust.contains("count: &ParameterBuffer"));
        assert!(entry.inputs.iter().all(|id| {
            program.interface.frame_graph.resources[id.0].bindings.iter().all(|binding| {
                !matches!(
                    program.bindings(binding.pipeline_index)[binding.binding_index],
                    Binding::StorageBuffer {
                        usage: wyn_core::host::BufferUsage::Output
                            | wyn_core::host::BufferUsage::Intermediate,
                        ..
                    }
                )
            })
        }));
        assert!(!rust.contains("count_host: &[u8]"));
        assert!(!rust.contains("read_gpu_word"));
    }
    #[test]
    fn graphics_capture_uses_the_produced_buffer_after_its_writer() {
        let ssa = compile_thru_ssa(include_str!("../../../testfiles/playground/conway.wyn")).unwrap();
        let output = lower_ssa_to_wgsl_with_program(ssa).unwrap();
        let shader = naga::front::wgsl::parse_str(&output.wgsl).unwrap();
        let program = output.program;
        let [entry] = program.entries.as_slice() else {
            panic!("one graphics host entry");
        };
        let result = entry.results[0];
        assert!(
            !entry.inputs.contains(&result),
            "computed capture is allocated by the host function"
        );
        let draw = entry.operations.iter().position(|op| matches!(op, Operation::Draw { .. })).unwrap();
        let producer = entry
            .operations
            .iter()
            .position(|op| {
                let Operation::Dispatch { pipeline, stage, .. } = op else {
                    return false;
                };
                let Pipeline::Compute(compute) = &program.interface.pipelines[*pipeline] else {
                    return false;
                };
                compute.stages[*stage]
                    .uses
                    .writes
                    .iter()
                    .any(|&binding| program.binding_resource(*pipeline, binding).unwrap() == result)
            })
            .unwrap();
        assert!(producer < draw, "graphics waits for its captured buffer");
        let whl = program.to_whl("conway.wgsl", ShaderFormat::Wgsl).unwrap();
        check_whl(&whl);
        assert!(whl.contains("define-gpu-graphics"));
        assert!(whl.contains("gpu-draw"));
        let rust = program.to_rust_wgpu("conway.wgsl", ShaderFormat::Wgsl).unwrap();
        assert!(rust.contains("create_render_pipeline"));
        assert!(rust.contains("begin_render_pass"));
        assert!(rust.contains("OutputResource::Texture(Texture::clone("));
        assert!(!rust.contains("read_buffers"));
        for pipeline in &program.interface.pipelines {
            if let Pipeline::Graphics(graphics) = pipeline {
                for stage in &graphics.stages {
                    assert_eq!(stage.owner, entry.name);
                    assert!(shader.entry_points.iter().any(|entry| entry.name == stage.entry_point));
                }
            }
        }
    }
    #[test]
    fn scatter_reuses_only_exclusive_destinations() {
        let program = compile(
            r#"
            entry observing(xs: []i32) []i32 =
                scatter(xs, [0], [7])
            entry observing_after(xs: []i32) i32 =
                let ys = scatter(xs, [0], [7]) in ys[0] + xs[0]
            entry live_alias(xs: *[]i32) i32 =
                let alias = xs in let ys = scatter(xs, [0], [7]) in ys[0] + alias[0]
            entry overlapping_input(xs: *[]i32) []i32 =
                scatter(xs, xs, xs)
            entry exclusive(xs: *[]i32) []i32 =
                scatter(xs, [0], [7])
            "#,
        );
        for (name, reuses_input) in [
            ("observing", false),
            ("observing_after", false),
            ("live_alias", false),
            ("overlapping_input", false),
            ("exclusive", true),
        ] {
            let entry = program.entries.iter().find(|entry| entry.name == name).expect("source entry");
            assert_eq!(entry.inputs.len(), 1, "{name} input buffers");
            let input = entry.inputs.first().expect("one input buffer");
            let mut reads_input = false;
            let mut writes_input = false;
            for operation in &entry.operations {
                let Operation::Dispatch { pipeline, stage, .. } = operation else {
                    continue;
                };
                let Pipeline::Compute(compute) = &program.interface.pipelines[*pipeline] else {
                    panic!("compute dispatch");
                };
                let uses = &compute.stages[*stage].uses;
                let is_input = |&binding| program.binding_resource(*pipeline, binding).unwrap() == *input;
                reads_input |= uses.reads.iter().any(is_input);
                writes_input |= uses.writes.iter().any(is_input);
            }
            assert!(reads_input || writes_input, "{name} must access the input buffer");
            assert_eq!(writes_input, reuses_input, "{name} destination reuse");
        }
    }

    #[test]
    fn graphics_aliases_preserve_host_buffer_identity() {
        // The exhaustive spellings stop at stage extraction. These two in-process
        // compilations check the final allocation and scheduling contract as well.
        for (prefix, input, computed) in [
            ("", "values", false),
            (
                "let produced = map(|v| v + @[1.0, 0.0, 0.0, 0.0], values)",
                "produced",
                true,
            ),
        ] {
            let program = compile(&format!(
            "entry reproduce(values: []vec4f32, target: render_target<vec4f32>) render_target<vec4f32> =
               {prefix}
               let first = ({input}, target) let (unpacked, _) = first
               let second = {{ data = (unpacked, values), tag = 2i32 }}
               let alias = second.data.0
               let fragments = rasterize_triangles(direct_draw(3u32, 1u32),
                 |_, _, _| vertex_output(alias[0], ())) in
               shade(target, fragments, |_, _, _, _, _| alias[0])"
        ));
            let [entry] = program.entries.as_slice() else {
                panic!("one source entry")
            };
            assert_eq!(entry.inputs.len(), 2, "generated buffers must remain internal");
            assert_eq!(entry.results.len(), 1, "only the render target is returned");
            assert!(entry.inputs.contains(&entry.results[0]), "borrowed render target");
            let input = *entry.inputs.iter().find(|id| **id != entry.results[0]).unwrap();
            if !computed {
                assert!(
                    entry.allocations().next().is_none(),
                    "direct capture borrows its buffer"
                );
                assert!(entry.operations.iter().all(|op| matches!(op, Operation::Draw { .. })));
            }
            let draws = entry
                .operations
                .iter()
                .enumerate()
                .filter_map(|(index, op)| match op {
                    Operation::Draw { pipeline, .. } => Some((index, *pipeline)),
                    _ => None,
                })
                .collect::<Vec<_>>();
            let [(draw, pipeline)] = draws.as_slice() else {
                panic!("one draw")
            };
            let Pipeline::Graphics(graphics) = &program.interface.pipelines[*pipeline] else {
                panic!("graphics pipeline")
            };
            assert_eq!(graphics.stages.len(), 2);
            let mut captured = None;
            for stage in &graphics.stages {
                let buffers = stage
                    .uses
                    .reads
                    .iter()
                    .filter(|&&binding| matches!(graphics.bindings[binding], Binding::StorageBuffer { .. }))
                    .map(|&binding| program.binding_resource(*pipeline, binding).unwrap())
                    .collect::<Vec<_>>();
                let [buffer] = buffers.as_slice() else {
                    panic!("one {:?} capture, computed={computed}", stage.stage);
                };
                assert_eq!(
                    *captured.get_or_insert(*buffer),
                    *buffer,
                    "shared graphics capture"
                );
            }
            let captured = captured.unwrap();
            if computed {
                assert!(!entry.inputs.contains(&captured));
                let Some(bytes) = entry.allocations().find_map(|allocation| match allocation {
                    Allocation::Buffer { resource, bytes } if *resource == captured => Some(bytes),
                    _ => None,
                }) else {
                    panic!("computed capture needs a backing allocation");
                };
                let mut sizes_from_input = false;
                bytes.clone().reads_mut(&mut |source, _| {
                    assert_eq!(*source, ScalarSource::Resource(input));
                    sizes_from_input = true;
                });
                assert!(
                    sizes_from_input,
                    "computed capture capacity uses the input extent"
                );
                assert!(
                    entry.operations[..*draw].iter().any(|op| {
                        let Operation::Dispatch { pipeline, stage, .. } = op else {
                            return false;
                        };
                        let Pipeline::Compute(compute) = &program.interface.pipelines[*pipeline] else {
                            return false;
                        };
                        compute.stages[*stage].uses.writes.iter().any(|&binding| {
                            program.binding_resource(*pipeline, binding).unwrap() == captured
                        })
                    }),
                    "the captured buffer must be produced before the draw"
                );
            } else {
                assert_eq!(captured, input, "direct capture keeps the input binding");
            }
        }
    }
    #[test]
    fn texture_readers_finish_before_the_target_is_overwritten() {
        let program = compile(include_str!(
            "../../../tests/compiler/library/graphics_aliases_preserve_host_buffer_identity.wyn"
        ));
        let entry = &program.entries[0];
        let [sampled, target] = entry.results.as_slice() else {
            panic!("sampled values and updated target")
        };
        let graph = &program.interface.frame_graph;
        let draw = |operation| {
            graph
                .passes
                .iter()
                .position(|pass| {
                    matches!(
                        &program.interface.pipelines[pass.pipeline_index],
                        Pipeline::Graphics(graphics) if graphics.source_operation == Some(operation)
                    )
                })
                .unwrap()
        };
        let reader = graph
            .passes
            .iter()
            .position(|pass| pass.writes.iter().any(|access| access.resource == sampled.0))
            .unwrap();
        assert!(graph.passes[reader].reads.iter().any(|access| access.resource == target.0));
        for writer in [draw(0), draw(1)] {
            assert!(graph.passes[writer].writes.iter().any(|access| access.resource == target.0));
        }
        assert_dependency(graph, draw(0), reader);
        assert_dependency(graph, reader, draw(1));
    }
}

mod source_spirv {
    #[test]
    fn fixed_array_output_constructs_only_the_indexed_value() {
        use std::collections::HashSet;
        use wspirv::spirv::Op;

        let module = wspirv::dr::load_words(
            compile_to_spirv(
                "entry repro(xs: []i32) ([]i32, [1]i32) =
              let n = xs[0] in (map(|x| x + n, xs), [n])",
            )
            .unwrap(),
        )
        .unwrap();
        let arrays: HashSet<_> = module
            .types_global_values
            .iter()
            .filter(|inst| inst.class.opcode == Op::TypeArray)
            .filter_map(|inst| inst.result_id)
            .collect();
        let constructors = module
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.instructions)
            .filter(|inst| {
                inst.class.opcode == Op::CompositeConstruct
                    && inst.result_type.is_some_and(|ty| arrays.contains(&ty))
            })
            .count();
        assert_eq!(
            constructors, 0,
            "a single-element output needs no array constructor"
        );
    }
    use super::*;
    fn compile_to_spirv(source: &str) -> wyn_core::error::Result<Vec<u32>> {
        Ok(compile_to_spirv_output(source)?.spirv)
    }

    fn disasm(words: &[u32]) -> String {
        use wspirv::binary::Disassemble;
        wspirv::dr::load_words(words).expect("backend emitted valid SPIR-V").disassemble()
    }
    #[test]
    fn fragment_helper_result_is_evaluated_once_for_multiple_projections() {
        use wspirv::spirv::Op;

        let module = wspirv::dr::load_words(
        compile_to_spirv(
            include_str!("../../../tests/compiler/library/texture_readers_finish_before_the_target_is_overwritten.wyn"),
        )
        .unwrap(),
    )
    .unwrap();
        let calls = module
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.instructions)
            .filter(|inst| inst.class.opcode == Op::FunctionCall)
            .count();
        assert!(calls <= 1, "the fragment must not duplicate its helper");
        let predicates =
            module.all_inst_iter().filter(|inst| inst.class.opcode == Op::FOrdLessThan).count();
        assert_eq!(
            predicates, 1,
            "the helper's predicate must be evaluated once, even when inlined"
        );
    }
    #[test]
    fn vertex_conditional_is_evaluated_once_for_nested_varyings() {
        use wspirv::dr::Operand;
        use wspirv::spirv::{ExecutionModel, Op};

        let module = wspirv::dr::load_words(
        compile_to_spirv(
            include_str!("../../../tests/compiler/library/fragment_helper_result_is_evaluated_once_for_multiple_projections.wyn"),
        )
        .unwrap(),
    )
    .unwrap();
        let entry = module
            .entry_points
            .iter()
            .find(|inst| inst.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::Vertex)))
            .unwrap();
        let Operand::IdRef(vertex_id) = entry.operands[1] else {
            panic!("vertex function")
        };
        let vertex = module
            .functions
            .iter()
            .find(|function| function.def.as_ref().unwrap().result_id == Some(vertex_id))
            .unwrap();
        let predicates = vertex
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter(|inst| inst.class.opcode == Op::FOrdLessThan)
            .count();
        assert_eq!(
            predicates, 1,
            "varying projections must share the predicate even when selecting lanes separately"
        );
    }
    #[test]
    fn entry_point_interfaces_are_unique_when_storage_input_and_output_alias() {
        use wspirv::dr::Operand;
        use wyn_core::LookupSet;

        let spirv = compile_to_spirv(include_str!(
            "../../../tests/compiler/library/vertex_conditional_is_evaluated_once_for_nested_varyings.wyn"
        ))
        .expect("record-array graphics program should compile");

        let module = wspirv::dr::load_words(&spirv).expect("backend emitted parseable SPIR-V");
        for entry in &module.entry_points {
            let interface_ids = entry.operands.iter().skip(3).filter_map(|operand| match operand {
                Operand::IdRef(id) => Some(*id),
                _ => None,
            });
            let mut seen = LookupSet::new();
            for interface_id in interface_ids {
                assert!(
                    seen.insert(interface_id),
                    "OpEntryPoint contains duplicate interface %{interface_id}"
                );
            }
        }
    }
    #[test]
    fn scatter_into_storage_buffer_lowers() {
        let spirv = compile_to_spirv(
        include_str!("../../../tests/compiler/library/entry_point_interfaces_are_unique_when_storage_input_and_output_alias.wyn"),
    )
    .expect("scatter rasterizer must lower to SPIR-V");
        assert_eq!(spirv[0], 0x07230203, "SPIR-V magic number");
        // Parse instruction boundaries: an SSA id whose low bits equal OpStore's
        // opcode is not a store. The first stage materializes indices and values;
        // the second scatters the five particles in a loop.
        let module = wspirv::dr::load_words(&spirv).unwrap();
        let stores: Vec<_> =
            module.all_inst_iter().filter(|inst| inst.class.opcode == spirv::Op::Store).collect();
        assert_eq!(
            stores.len(),
            3,
            "materialization emits two stores and scatter emits one\n{}",
            disasm(&spirv)
        );
        let wspirv::dr::Operand::IdRef(pointer) = stores.last().unwrap().operands[0] else {
            panic!("store pointer")
        };
        let address = module.all_inst_iter().find(|inst| inst.result_id == Some(pointer)).unwrap();
        assert_eq!(address.class.opcode, spirv::Op::AccessChain);
        let pointer_type =
            module.types_global_values.iter().find(|inst| inst.result_id == address.result_type).unwrap();
        assert_eq!(
            pointer_type.operands[0],
            wspirv::dr::Operand::StorageClass(spirv::StorageClass::StorageBuffer)
        );
        assert!(module.all_inst_iter().any(|inst| inst.class.opcode == spirv::Op::LoopMerge));
    }
}

mod source_wgsl {
    #[test]
    fn wgsl_composite_constant_inlines_transitive_constant_dependencies() {
        let wgsl = compile_to_wgsl(
            r#"
type word64 = (u32, u32)

def WORDS: [2]word64 = [
  (0x11223344u32, 0x55667788u32),
  (0x99aabbccu32, 0xddeeff00u32)
]

def COPIED_WORDS: [2]word64 = [WORDS[0], WORDS[1]]

def select_word(words: [2]word64, index: i32) word64 = words[index]

entry composite_constant(index: u32) word64 =
  select_word(COPIED_WORDS, i32.u32(index & 1u32))
"#,
        )
        .expect("compile a composite constant with a constant dependency");

        validate_wgsl(&wgsl);
        assert!(
            !wgsl.contains("w_WORDS"),
            "transitive constants must be expanded before WGSL lowering:\n{wgsl}"
        );
    }
    #[test]
    fn wgsl_testfile_reduce_compute() {
        // Exercises the function-scope hoist of SSA inst-result `var`
        // declarations. Without hoisting, a storage-view offset declared
        // inside the reduction loop would be out-of-scope at the post-loop
        // write site, which WGSL's textual block scoping rejects.
        validate_testfile_wgsl("testfiles/reduce_compute.wyn");
    }
    fn validate_testfile_wgsl(path: &str) {
        let mut source =
            std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(path))
                .unwrap();
        let playground = path.starts_with("testfiles/playground/");
        if playground {
            // Playground image functions are called by a fullscreen draw.
            source.push_str(
                r#"
entry playground(target: render_target<vec4f32>, resolution: vec3f32, time: f32, mouse: vec4f32)
    render_target<vec4f32> =
  let triangle = rasterize_triangles(direct_draw(3u32, 1u32), |v, _, _|
    vertex_output(@[
      if v == 1u32 then 3.0 else -1.0,
      if v == 2u32 then 3.0 else -1.0,
      0.0, 1.0], ())) in
  shade(target, triangle, |_, position, _, _, _| main_image(resolution, time, mouse, position.xy))
"#,
            );
        }
        let wgsl = stacker::grow(16 * 1024 * 1024, || compile_to_wgsl(&source)).unwrap();
        validate_wgsl(&wgsl);
        if playground {
            let module = naga::front::wgsl::parse_str(&wgsl).unwrap();
            assert!(module.entry_points.iter().any(|entry| entry.stage == naga::ShaderStage::Fragment));
        }
    }

    use super::*;
    use wyn_core::LookupSet;
    fn compile_to_wgsl(source: &str) -> wyn_core::error::Result<String> {
        wyn_core::lower_ssa_to_wgsl(compile_thru_ssa(source)?)
    }

    fn validate_wgsl(source: &str) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("naga parse failed:\n{}\n\n--- source ---\n{}", e, source));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("naga validation failed:\n{:?}\n\n--- source ---\n{}", e, source));
    }
    fn stores_binding(module: &naga::Module, group: u32, binding: u32) -> bool {
        fn root(
            function: &naga::Function,
            mut expression: naga::Handle<naga::Expression>,
        ) -> Option<naga::Handle<naga::GlobalVariable>> {
            loop {
                match function.expressions[expression] {
                    naga::Expression::GlobalVariable(global) => return Some(global),
                    naga::Expression::Access { base, .. } | naga::Expression::AccessIndex { base, .. } => {
                        expression = base
                    }
                    _ => return None,
                }
            }
        }
        fn stores(
            module: &naga::Module,
            function: &naga::Function,
            block: &naga::Block,
            group: u32,
            binding: u32,
        ) -> bool {
            block.iter().any(|statement| match statement {
                naga::Statement::Store { pointer, .. } => root(function, *pointer).is_some_and(|global| {
                    module.global_variables[global]
                        .binding
                        .as_ref()
                        .is_some_and(|b| b.group == group && b.binding == binding)
                }),
                naga::Statement::Block(block) => stores(module, function, block, group, binding),
                naga::Statement::If { accept, reject, .. } => {
                    stores(module, function, accept, group, binding)
                        || stores(module, function, reject, group, binding)
                }
                naga::Statement::Loop { body, continuing, .. } => {
                    stores(module, function, body, group, binding)
                        || stores(module, function, continuing, group, binding)
                }
                naga::Statement::Switch { cases, .. } => {
                    cases.iter().any(|case| stores(module, function, &case.body, group, binding))
                }
                _ => false,
            })
        }
        module
            .functions
            .iter()
            .map(|(_, f)| f)
            .chain(module.entry_points.iter().map(|entry| &entry.function))
            .any(|f| stores(module, f, &f.body, group, binding))
    }
    #[test]
    fn wgsl_testfile_array_call_demo() {
        // Exercises `_w_intrinsic_slice` view-to-view lowering. `data[0..4]`
        // with `data: []f32` remains a storage-backed view and is passed to
        // a view-specialized user function.
        validate_testfile_wgsl("testfiles/array_call_demo.wyn");
    }
    #[test]
    fn wgsl_testfile_pc_echo_test() {
        // Exercises push-constant-backed compute inputs — broadcast scalars
        // and small arrays — routed through a synthesized storage-read
        // block (WGSL uniform alignment would reject the array stride).
        validate_testfile_wgsl("testfiles/pc_echo_test.wyn");
    }
    #[test]
    fn wgsl_testfile_creation() {
        validate_testfile_wgsl("testfiles/playground/creation.wyn");
    }
    #[test]
    fn wgsl_testfile_lava() {
        validate_testfile_wgsl("testfiles/playground/lava.wyn");
    }
    #[test]
    fn wgsl_testfile_seascape() {
        validate_testfile_wgsl("testfiles/playground/seascape.wyn");
    }
    #[test]
    fn wgsl_testfile_raytrace() {
        validate_testfile_wgsl("testfiles/playground/raytrace.wyn");
    }
    #[test]
    fn wgsl_testfile_mandelbulb() {
        validate_testfile_wgsl("testfiles/playground/mandelbulb.wyn");
    }
    #[test]
    fn wgsl_testfile_da_rasterizer() {
        validate_testfile_wgsl("testfiles/playground/da_rasterizer.wyn");
    }
    #[test]
    fn wgsl_testfile_loopingspline() {
        validate_testfile_wgsl("testfiles/playground/loopingspline.wyn");
    }
    #[test]
    fn wgsl_compiler_assigned_scalar_capture_emits_uniform_binding() {
        let wgsl = compile_to_wgsl(include_str!(
            "../../../tests/compiler/library/wgsl_compiler_assigned_scalar_capture_emits_uniform_binding.wyn"
        ))
        .expect("compile");
        validate_wgsl(&wgsl);
        assert!(
            wgsl.contains("var<uniform>"),
            "expected a compiler-assigned uniform capture, got:\n{wgsl}"
        );
    }
    #[test]
    fn wgsl_compute_multi_output_runtime_sized_arrays() {
        // A compute entry returning a tuple of >1 runtime-sized array: each
        // field's producing `map` must stream into its own bound output storage
        // view.
        let wgsl = compile_to_wgsl(include_str!(
            "../../../tests/compiler/library/wgsl_compute_multi_output_runtime_sized_arrays_additional.wyn"
        ))
        .expect("compile");
        validate_wgsl(&wgsl);

        // Two distinct output buffers, each written directly by its own map.
        assert!(
            wgsl.contains("_buf_0_1[") && wgsl.contains("] = "),
            "expected a direct write to output buffer 1:\n{wgsl}"
        );
        assert!(
            wgsl.contains("_buf_0_2[") && wgsl.contains("] = "),
            "expected a direct write to output buffer 2:\n{wgsl}"
        );
    }
    #[test]
    fn wgsl_gather_computed_array() {
        // A randomly-indexed computed array is materialized into its own
        // storage buffer; the consumer reads it by index. The WGSL backend must
        // emit the gather buffer as a module-scope `var<storage>` and validate
        // (naga) end-to-end. Three buffers: input `bh` (0), consumer output (1),
        // gather intermediate (2).
        let wgsl = compile_to_wgsl(include_str!(
            "../../../tests/compiler/library/wgsl_compute_multi_output_runtime_sized_arrays.wyn"
        ))
        .expect("gather program must lower to WGSL");

        validate_wgsl(&wgsl);

        assert!(
            wgsl.contains("@group(0) @binding(2)") && wgsl.contains("var<storage"),
            "the gather buffer must be declared as a storage binding:\n{wgsl}"
        );
        // The producer and consumer share one physical pipeline, so the consumer
        // indexes the same read_write global selected by that pipeline layout.
        assert!(
            wgsl.contains("@group(0) @binding(2) var<storage, read_write> _buf_0_2:")
                && wgsl.contains("_buf_0_2["),
            "consumer must read the gather buffer by index:\n{wgsl}"
        );
    }
    #[test]
    fn wgsl_scatter_into_storage_buffer() {
        let source = include_str!("../../../tests/compiler/library/wgsl_gather_computed_array.wyn");
        let wgsl = compile_to_wgsl(source).expect("compile to WGSL");
        assert!(
            wgsl.contains("@group(0) @binding(1) var<storage, read_write>"),
            "scatter destination must be read_write:\n{wgsl}"
        );
        assert!(
            wgsl.contains("_buf_0_1["),
            "scatter must emit indexed stores into the framebuffer:\n{wgsl}"
        );
    }
    #[test]
    fn wgsl_map_over_unique_storage_view_updates_backing_buffer() {
        let ssa = compile_thru_ssa(include_str!(
            "../../../tests/compiler/library/wgsl_map_over_unique_storage_view_updates_backing_buffer_additional.wyn"
        ))
        .expect("map/scatter over a unique storage view must lower to SSA");
        let output = wyn_core::lower_ssa_to_wgsl_with_program(ssa).unwrap();
        let wgsl = output.wgsl;
        let entry = &output.program.entries[0];
        assert_eq!(
            entry.results.as_slice(),
            &[entry.inputs.first().copied().expect("framebuffer input")],
            "return the updated input storage"
        );

        validate_wgsl(&wgsl);
        let module = naga::front::wgsl::parse_str(&wgsl).unwrap();
        assert!(
            stores_binding(&module, 0, 0),
            "updates must store into the input binding: {wgsl}"
        );
        assert!(
            !stores_binding(&module, 0, 1),
            "the additional binding contains read-only length metadata"
        );
        assert!(
            module
                .global_variables
                .iter()
                .filter(|(_, v)| v.binding.as_ref().is_some_and(|b| b.group == 0))
                .count()
                <= 2,
            "array storage and length metadata"
        );
    }
    #[test]
    fn wgsl_dynamic_index_of_captured_fixed_array_values() {
        // Captured arrays pass through callable parameters. Check that their
        // dynamic indexing and the generated helpers remain valid WGSL.
        let wgsl = std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            compile_to_wgsl(
                include_str!("../../../tests/compiler/library/wgsl_map_over_unique_storage_view_updates_backing_buffer.wyn"),
            )
        })
        .expect("spawn fixed-array regression compiler thread")
        .join()
        .expect("fixed-array regression compiler thread panicked")
        .expect("compile dynamic indexing of captured fixed arrays");

        validate_wgsl(&wgsl);
        assert!(
            wgsl.contains("_pc0.w_roots") && wgsl.contains("array<u32, 2>"),
            "the captured parameter must reach the indexing helpers:\n{wgsl}"
        );
        assert!(
            !wgsl.lines().any(|line| {
                (line.trim_start().starts_with("var ") || line.trim_start().starts_with("let "))
                    && line.contains("array<u32, 2>")
                    && line.contains(" = _pc0.w_roots[")
            }),
            "dynamic indexing must not copy an aggregate row out of the captured parameter:\n{wgsl}"
        );
    }
    #[test]
    fn wgsl_distinctness_indexes_512_element_array_without_inner_copies() {
        let wgsl = std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                compile_to_wgsl(include_str!(
                    "../../../tests/compiler/library/wgsl_dynamic_index_of_captured_fixed_array_values.wyn"
                ))
            })
            .expect("spawn distinctness regression compiler thread")
            .join()
            .expect("distinctness regression compiler thread panicked")
            .expect("compile 512-element distinctness check");

        validate_wgsl(&wgsl);
        let module = naga::front::wgsl::parse_str(&wgsl).unwrap();
        let is_row = |ty| matches!(module.types[ty].inner,naga::TypeInner::Array {size:naga::ArraySize::Constant(n),..} if n.get()==512);
        let function = &module.entry_points[0].function;
        let rows: LookupSet<_> = function
            .local_variables
            .iter()
            .filter(|(_, local)| is_row(local.ty))
            .map(|(id, _)| id)
            .collect();
        let is_row_pointer = |expression| {
            matches!(function.expressions[expression],
        naga::Expression::LocalVariable(local) if rows.contains(&local))
        };
        let accesses = function.expressions.iter().filter(|(_, expression)|
        matches!(expression, naga::Expression::Access {base,..} if is_row_pointer(*base))).count();
        assert!(
            accesses >= 2,
            "both distinctness indices must address stable array storage"
        );
        let mut blocks = vec![(&function.body, 0)];
        while let Some((block, depth)) = blocks.pop() {
            for statement in block {
                match statement {
                    naga::Statement::Store { pointer, .. } if is_row_pointer(*pointer) => {
                        assert!(
                            depth <= 1,
                            "array snapshot repeated inside the distinctness loops"
                        );
                    }
                    naga::Statement::Block(block) => blocks.push((block, depth)),
                    naga::Statement::If { accept, reject, .. } => {
                        blocks.extend([(accept, depth), (reject, depth)]);
                    }
                    naga::Statement::Loop { body, continuing, .. } => {
                        blocks.extend([(body, depth + 1), (continuing, depth + 1)]);
                    }
                    naga::Statement::Switch { cases, .. } => {
                        blocks.extend(cases.iter().map(|case| (&case.body, depth)));
                    }
                    _ => {}
                }
            }
        }
    }
    #[test]
    fn wgsl_structural_capture_emits_uniform_struct_and_validates() {
        let wgsl = compile_to_wgsl(
        include_str!("../../../tests/compiler/library/wgsl_distinctness_indexes_512_element_array_without_inner_copies.wyn"),
    )
    .expect("compile");
        validate_wgsl(&wgsl);
        assert!(wgsl.contains("struct T0"));
        assert!(
            wgsl.contains("var<uniform>"),
            "expected a compiler-assigned structural uniform capture, got:\n{wgsl}"
        );
    }
}

mod constant_math {
    use super::*;
    use wspirv::dr;
    use wyn_core::flow::ExecutionModel;
    use wyn_core::host::{ScalarExpr, ScalarType};
    use wyn_core::ssa::types::{ConstantValue, InstKind, ValueRef};
    use wyn_core::{
        op::{BinaryOperator, OpTag},
        ssa,
    };
    const FIXTURE: &str = include_str!("../../../testfiles/constant_shader_math.wyn");

    // Bind helper arguments before folding and preserve the separate f32
    // rounding steps in (p.z * far) * depth. The prototype's host division
    // depended on an unrelated literal argument and used a dedicated upload
    // buffer. Any future host placement needs its own availability and cost proof.
    #[test]
    #[ignore = "call-site float folding and host division placement are deferred"]
    fn constant_shader_math_folds_after_inlining_and_preserves_dynamic_depth_order() {
        let program = compile_thru_ssa(FIXTURE).unwrap();
        let placed = ssa::place_floating(ssa::optimize(program.clone())).unwrap();
        let prepared = ssa::prepare_spirv(ssa::filter_reachable(placed)).unwrap();
        let entry = prepared.entry_points.iter().find(|e| e.name == "constant_math_compute").unwrap();
        let function = &entry.body.inner;
        let depth = ValueRef::Const(ConstantValue::from_f32(1.0 / (0.1f32 - 1000.0)));
        let first = function
            .insts
            .values()
            .find_map(|node| match &node.data {
                InstKind::Op {
                    tag: OpTag::BinOp(BinaryOperator::Multiply),
                    operands,
                } if operands.get(1) == Some(&ValueRef::Const(ConstantValue::from_f32(1000.0))) => {
                    node.result
                }
                _ => None,
            })
            .expect("p.z * far must retain its own rounding step");
        assert!(function.insts.values().any(|node| matches!(&node.data,
        InstKind::Op { tag: OpTag::BinOp(BinaryOperator::Multiply), operands }
        if operands == &[first.into(), depth])));

        let lowered = wyn_core::lower_ssa_to_spirv(program.clone()).unwrap();
        let module = dr::load_words(&lowered.spirv).unwrap();
        let compute = entry_function(&module, "constant_math_compute");
        let count = |op| instructions(compute).filter(|i| i.class.opcode == op).count();
        assert_eq!(
            count(spirv::Op::FDiv),
            1,
            "the shader divides by the viewport aspect computed on the host"
        );
        assert!(lowered.program.interface.scalar_tasks.iter().any(|task| matches!(&task.value,
            ScalarExpr::Apply { op, ty: ScalarType::F32, args } if op == "div"
                && matches!(args.as_slice(), [ScalarExpr::Parameter { offset: 0, .. }, ScalarExpr::Parameter { offset: 4, .. }]))));
        assert_eq!(count(spirv::Op::FSub), 0);
        assert!(!instructions(compute).any(|i| matches!(
            i.operands.get(1),
            Some(dr::Operand::LiteralExtInstInteger(11 | 15 | 46))
        )));

        let wgsl = wyn_core::lower_ssa_to_wgsl(program).unwrap();
        assert!(!wgsl.contains("radians("));
        assert!(!wgsl.contains("tan("));
        assert!(!wgsl.contains("mix("));
        validate(naga::front::wgsl::parse_str(&wgsl).unwrap());
        let bytes = lowered.spirv.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        validate(naga::front::spv::parse_u8_slice(&bytes, &Default::default()).unwrap());
    }

    #[test]
    fn unused_shader_inputs_keep_their_interfaces_without_runtime_setup() {
        let program = compile_thru_ssa(FIXTURE).unwrap();
        let stages = [ExecutionModel::Vertex, ExecutionModel::Fragment].map(|stage| {
            let entry = program
                .entry_points
                .iter()
                .find(|entry| {
                    matches!(
                        (&entry.execution_model, &stage),
                        (ExecutionModel::Vertex, ExecutionModel::Vertex)
                            | (ExecutionModel::Fragment, ExecutionModel::Fragment)
                    )
                })
                .unwrap();
            entry.name.clone()
        });
        // Interface declarations survive even when the shader does not read them.
        for name in &stages {
            let entry = program.entry_points.iter().find(|e| &e.name == name).unwrap();
            assert_eq!(entry.inputs.len(), 4);
            assert_eq!(
                entry.inputs.iter().filter(|i| i.storage_binding().is_some()).count(),
                2
            );
            assert_eq!(
                entry.inputs.iter().filter(|i| i.uniform_binding().is_some()).count(),
                1
            );
        }
        let lowered = wyn_core::lower_ssa_to_spirv(program).unwrap();
        let module = dr::load_words(&lowered.spirv).unwrap();
        for (name, (lengths, loads)) in stages.iter().zip([(1, 2), (0, 1)]) {
            let function = entry_function(&module, name);
            assert_eq!(
                instructions(function).filter(|i| i.class.opcode == spirv::Op::ArrayLength).count(),
                lengths
            );
            // Vertex index + point, or fragment color. Neither shader reads config.
            assert_eq!(
                instructions(function).filter(|i| i.class.opcode == spirv::Op::Load).count(),
                loads
            );
        }
    }

    fn entry_function<'a>(module: &'a dr::Module, name: &str) -> &'a dr::Function {
        let entry = module
            .entry_points
            .iter()
            .find(|e| matches!(e.operands.get(2), Some(dr::Operand::LiteralString(n)) if n == name))
            .unwrap();
        let dr::Operand::IdRef(id) = entry.operands[1] else {
            panic!("entry id")
        };
        module.functions.iter().find(|f| f.def.as_ref().and_then(|i| i.result_id) == Some(id)).unwrap()
    }

    fn instructions(function: &dr::Function) -> impl Iterator<Item = &dr::Instruction> {
        function.blocks.iter().flat_map(|b| &b.instructions)
    }

    fn validate(module: naga::Module) {
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}
