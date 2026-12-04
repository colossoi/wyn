use super::*;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::eliminate_dead_pure_instructions;
use crate::ssa::types::{ConstantValue, Terminator};
use crate::types::{i32, sized_array};

fn binary(op: BinaryOperator, a: ValueRef, b: ValueRef) -> InstKind {
    InstKind::Op {
        tag: OpTag::BinOp(op),
        operands: vec![a, b],
    }
}

#[test]
fn scalar_projection_forwarding_preserves_snapshots_across_writes() {
    for overwritten in [false, true] {
        let array = sized_array(4, i32());
        let mut builder = FuncBuilder::new(vec![array.clone(), i32()], i32());
        let initial = builder.get_param(0);
        let index = builder.get_param(1);
        let place = builder.new_place(array.clone());
        builder.push_void_inst(InstKind::Alloca { result: place }).unwrap();
        builder
            .push_void_inst(InstKind::Store {
                place,
                value: initial.into(),
            })
            .unwrap();
        let snapshot = builder.push_inst(InstKind::Load { place }, array).unwrap();
        if overwritten {
            let element = builder.new_place(i32());
            builder
                .push_void_inst(InstKind::PlaceIndex {
                    place,
                    index: index.into(),
                    result: element,
                })
                .unwrap();
            builder
                .push_void_inst(InstKind::Store {
                    place: element,
                    value: ValueRef::Const(ConstantValue::I32(9)),
                })
                .unwrap();
        }
        let result = builder
            .push_inst(
                InstKind::Op {
                    tag: OpTag::Index,
                    operands: vec![snapshot.into(), index.into()],
                },
                i32(),
            )
            .unwrap();
        builder.terminate(Terminator::Return(Some(result.into()))).unwrap();
        let mut body = builder.finish().unwrap();
        forward_aggregate_reads(&mut body);
        let instruction = body.inner.inst_of_value(result).unwrap();
        assert_eq!(
            matches!(body.inner.insts[instruction].data, InstKind::Load { .. }),
            !overwritten
        );
        assert_eq!(
            body.inner.values.contains_key(snapshot),
            overwritten,
            "a later write must not change the value captured by the earlier load"
        );
    }
}

#[test]
fn representation_lowering_makes_view_updates_explicit_without_selecting_local_reuse() {
    let composite = sized_array(4, i32());
    let view = crate::types::view_array_with_size(
        &i32(),
        composite.array_size().unwrap().clone(),
        composite.array_buffer().unwrap().clone(),
    );
    for (ty, expected) in [
        (composite, crate::builtins::catalog().known().array_with),
        (view, crate::builtins::catalog().known().array_with_in_place),
    ] {
        let mut builder = FuncBuilder::new(vec![ty.clone()], ty.clone());
        let source = builder.get_param(0);
        let result = builder
            .push_inst(
                InstKind::Op {
                    tag: OpTag::Intrinsic {
                        id: crate::builtins::catalog().known().array_with,
                        overload_idx: 0,
                    },
                    operands: vec![
                        source.into(),
                        ValueRef::Const(ConstantValue::I32(0)),
                        ValueRef::Const(ConstantValue::I32(7)),
                    ],
                },
                ty,
            )
            .unwrap();
        builder.terminate(Terminator::Return(Some(result.into()))).unwrap();
        let mut body = builder.finish().unwrap();
        prepare_values(&mut body);
        let ValueDef::Inst { inst } = body.inner.values[result].def else {
            panic!("instruction result")
        };
        assert!(matches!(body.inner.insts[inst].data,
            InstKind::Op { tag: OpTag::Intrinsic { id, .. }, .. } if id == expected));
    }
}

#[test]
fn dynamic_array_materialization_is_shared_outside_the_loop() {
    let mut body = FuncBuilder::new(vec![sized_array(128, i32())], i32()).finish_unchecked();
    let entry = body.inner.entry;
    let array = body.inner.params[0];
    let loop_body = body.inner.create_block();
    let i = body.inner.add_block_param(loop_body, i32());
    body.inner.blocks[entry].term = Terminator::Branch {
        target: loop_body,
        args: vec![ValueRef::Const(ConstantValue::I32(0))],
    };
    let mut results = vec![];
    for _ in 0..2 {
        results.push(body.inner.append_inst(
            loop_body,
            InstKind::Op {
                tag: OpTag::Index,
                operands: vec![array.into(), i.into()],
            },
            i32(),
        ));
    }
    let sum = body.inner.append_inst(
        loop_body,
        binary(BinaryOperator::Add, results[0].into(), results[1].into()),
        i32(),
    );
    body.inner.blocks[loop_body].term = Terminator::Branch {
        target: loop_body,
        args: vec![sum.into()],
    };
    prepare_values(&mut body);
    crate::ssa::ir::schedule_floating(&mut body.inner).unwrap();
    let materialized: Vec<_> = body
        .inner
        .insts
        .values()
        .filter(|n| {
            matches!(
                n.data,
                InstKind::Op {
                    tag: OpTag::Materialize,
                    ..
                }
            )
        })
        .collect();
    assert_eq!(materialized.len(), 1);
    assert_eq!(materialized[0].placement.block(), Some(entry));
    assert_eq!(
        body.inner
            .insts
            .values()
            .filter(|n| matches!(
                n.data,
                InstKind::Op {
                    tag: OpTag::DynamicExtract,
                    ..
                }
            ))
            .count(),
        2
    );
}

#[test]
fn dead_instruction_worklist_removes_long_chains() {
    let mut body = FuncBuilder::new(vec![i32()], i32()).finish_unchecked();
    let x = body.inner.params[0].into();
    let mut value = x;
    for _ in 0..4096 {
        value =
            body.inner.append_inst(body.inner.entry, binary(BinaryOperator::Add, value, x), i32()).into();
    }
    body.inner.blocks[body.inner.entry].term = Terminator::Return(Some(x));
    eliminate_dead_pure_instructions(&mut body);
    assert_eq!(body.num_insts(), 0);
}
