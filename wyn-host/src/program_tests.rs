use super::Expr;

#[test]
fn constant_capacities_preserve_checked_host_arithmetic() {
    let integer = |n| Box::new(Expr::Integer(n));
    assert_eq!(
        Expr::Multiply(integer(2), integer(8)).constant().unwrap(),
        Some(16)
    );
    assert_eq!(Expr::Floor(integer(-5), integer(2)).constant().unwrap(), Some(-3));
    assert_eq!(
        Expr::Ceiling(integer(-5), integer(2)).constant().unwrap(),
        Some(-2)
    );
    assert_eq!(Expr::Input("n".into()).constant().unwrap(), None);
    assert!(Expr::Add(integer(i64::MAX), integer(1)).constant().is_err());
    assert!(Expr::Floor(integer(1), integer(0)).constant().is_err());
}

#[test]
fn loop_carry_consumers_wait_for_handle_publication() {
    use crate::{
        Access, Binding, BufferLen, BufferSource, BufferUsage, ComputePipeline, ComputeStage, DispatchLoop,
        DispatchLoopControl, DispatchSize, FrameGraph, InitialContents, LoopCarry, ModuleInterface,
        Pipeline, Program, ScalarExpr, ScalarSource, ShaderFormat, StageBindingUses,
    };
    let source = |binding| ScalarSource::Binding { set: 0, binding };
    let bindings = (0..5)
        .map(|binding| Binding::StorageBuffer {
            set: 0,
            binding,
            name: format!("buffer{binding}"),
            access: Access::ReadWrite,
            usage: BufferUsage::Intermediate,
            initial_contents: InitialContents::Zeroed,
            resource: None,
            members: vec![],
            length: Some(BufferLen::Fixed { bytes: 4 }),
        })
        .collect();
    // The consumer is otherwise ready before setup; no shader writes carry slot 0.
    let stages = [
        (vec![0], vec![4]),
        (vec![], vec![1]),
        (vec![0], vec![2]),
        (vec![], vec![]),
    ]
    .into_iter()
    .enumerate()
    .map(|(stage, (reads, writes))| ComputeStage {
        checks: vec![],
        entry_point: format!("stage{stage}"),
        owner: "main".into(),
        dependencies: vec![],
        workgroup_size: (1, 1, 1),
        dispatch_size: DispatchSize::Fixed {
            x: 1,
            y: 1,
            z: 1,
            explicit: false,
        },
        uses: StageBindingUses { reads, writes },
    })
    .collect();
    let mut interface = ModuleInterface {
        pipelines: vec![Pipeline::Compute(ComputePipeline {
            bindings,
            stages,
            default_total_threads: None,
        })],
        dispatch_loops: vec![DispatchLoop {
            pipeline: 0,
            setup: 1,
            body: vec![2],
            test: vec![],
            completion: 3,
            control: DispatchLoopControl::Counted {
                count: ScalarExpr::I32(2),
                index: source(3),
            },
            scalar_state: None,
            carried: vec![LoopCarry {
                binding: source(0),
                initial: BufferSource::Binding(source(1)),
                next: BufferSource::Binding(source(2)),
            }],
        }],
        ..ModuleInterface::default()
    };
    interface.frame_graph =
        FrameGraph::from_selected_pipelines(&interface.pipelines, &[((0, 1), (0, 2)), ((0, 2), (0, 3))])
            .unwrap();
    let program = Program::new(interface).unwrap();
    assert_eq!(
        program
            .interface
            .frame_graph
            .execution_order(
                &program.interface.dispatch_loops,
                &program.interface.dispatch_branches
            )
            .unwrap(),
        [1, 2, 3, 0]
    );
    let rebuilt = Program::new(program.interface.clone()).unwrap();
    assert_eq!(
        program.to_whl("test", ShaderFormat::Wgsl).unwrap(),
        rebuilt.to_whl("test", ShaderFormat::Wgsl).unwrap()
    );
}
