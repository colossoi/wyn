use super::operation;
use crate::egglog::dataflow::ir::{self, Code, Name};
use crate::egglog::graph::{DestinationSite, Graph};
use crate::egglog::query::Query;
use crate::egglog::{test_graph, OptimizeError};
use crate::types;
use egglog_engine::{RawValues, Value, Write};

fn destination_operation(code: Code, mismatched: bool, output: bool) -> (Graph, Value) {
    let mut graph = test_graph::fixture(&[], "").unwrap();
    let op = graph
        .update(|mut sink| {
            Ok((|| -> Result<Value, OptimizeError> {
                let element = sink.add("I32", RawValues(vec![]))?;
                let scalar = sink.add("ScalarElement", element)?;
                let info = sink.add("ScalarInfo", scalar)?;
                let name = sink.add("ValueId", 0_i64)?;
                let destination = sink.allocate_destination(types::i32());
                let inputs = if matches!(code, Code::Initialize) {
                    let ty = if mismatched { types::bool_type() } else { types::i32() };
                    sink.set_value_type(name, info, ty)?;
                    vec![Name::Value(name)]
                } else {
                    let reference = if mismatched {
                        sink.allocate_destination(types::i32())
                    } else {
                        destination.clone()
                    };
                    sink.set_value_destination(name, info, reference)?;
                    vec![]
                };
                let op = ir::operation(&mut sink, 0, code, &inputs)?;
                sink.set_destination(DestinationSite::Operation(op.0), destination)?;
                ir::outputs(
                    &mut sink,
                    op,
                    &if output { vec![Name::Value(name)] } else { vec![] },
                )?;
                Ok(op.0)
            })())
        })
        .unwrap()
        .unwrap();
    (graph, op)
}

#[test]
fn initialization_requires_matching_type_and_no_value_result() {
    for (mismatched, output) in [(false, false), (true, false), (false, true)] {
        let (graph, op) = destination_operation(Code::Initialize, mismatched, output);
        assert_eq!(operation(Query(&graph), op).is_ok(), !mismatched && !output);
    }
}

#[test]
fn read_reference_must_name_the_exact_destination() {
    for (mismatched, output) in [(false, true), (true, true), (false, false)] {
        let (graph, op) = destination_operation(Code::Read, mismatched, output);
        assert_eq!(operation(Query(&graph), op).is_ok(), !mismatched && output);
    }
}

#[test]
fn element_provenance_requires_complete_unambiguous_initialization() {
    for (count, conflicting) in [(1, false), (2, false), (2, true)] {
        let mut graph = test_graph::fixture(&[], "").unwrap();
        let destination = graph
            .update(|mut sink| {
                Ok((|| -> Result<_, OptimizeError> {
                    let destination = sink.allocate_destination(types::sized_array(2, types::i32()));
                    let scalar = sink.add("I32", RawValues(vec![]))?;
                    let scalar = sink.add("ScalarElement", scalar)?;
                    let info = sink.add("ScalarInfo", scalar)?;
                    for index in 0..count + i64::from(conflicting) {
                        let name = sink.add("ValueId", index)?;
                        sink.set_value_type(name, info, types::i32())?;
                        let constant = ir::operation(
                            &mut sink,
                            index * 2,
                            Code::Constant {
                                ty: types::i32(),
                                bits: index,
                            },
                            &[],
                        )?;
                        ir::outputs(&mut sink, constant, &[Name::Value(name)])?;
                        assert_eq!(sink.constant(name)?, Some(index));
                        let field = sink.project_destination(&destination, (index % 2) as usize)?;
                        let write = ir::operation(
                            &mut sink,
                            index * 2 + 1,
                            Code::Initialize,
                            &[Name::Value(name)],
                        )?;
                        sink.set_destination(DestinationSite::Operation(write.0), field)?;
                    }
                    Ok(destination)
                })())
            })
            .unwrap()
            .unwrap();
        assert_eq!(
            graph.initialized_elements(&destination).unwrap().is_some(),
            count == 2 && !conflicting
        );
    }
}
