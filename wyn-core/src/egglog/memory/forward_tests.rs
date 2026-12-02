use super::destinations;
use crate::egglog::dataflow::ir::{self, Code, Name, Parameter};
use crate::egglog::graph::DestinationSite;
use crate::egglog::payload::Payload;
use crate::egglog::{test_graph, OptimizeError};
use crate::op::BinaryOperator;
use crate::types;
use egglog_engine::{RawValues, Write};

#[test]
fn scalar_initializer_forwarding_stops_at_a_branch_that_can_overwrite_it() {
    for branch in [false, true] {
        let mut graph = test_graph::fixture(&[], "").unwrap();
        let (root, read, consumer, source, loaded) = graph
            .update(|mut sink| {
                Ok((|| -> Result<_, OptimizeError> {
                    let i32 = sink.add("I32", RawValues(vec![]))?;
                    let scalar = sink.add("ScalarElement", i32)?;
                    let info = sink.add("ScalarInfo", scalar)?;
                    let boolean = sink.add("Bool", RawValues(vec![]))?;
                    let boolean = sink.add("ScalarElement", boolean)?;
                    let boolean_info = sink.add("ScalarInfo", boolean)?;
                    let observe = sink.add("Observe", RawValues(vec![]))?;
                    let mut values = Vec::new();
                    for index in 0..5_i64 {
                        let value = sink.add("ValueId", index)?;
                        let (info, ty) = if index == 2 {
                            (boolean_info, types::bool_type())
                        } else {
                            (info, types::i32())
                        };
                        sink.set_value_type(value, info, ty)?;
                        values.push(value);
                    }
                    let destination = sink.allocate_destination(types::i32());
                    sink.set_value_destination(values[3], info, destination.clone())?;
                    let initialize =
                        ir::operation(&mut sink, 0, Code::Initialize, &[Name::Value(values[0])])?;
                    sink.set_destination(DestinationSite::Operation(initialize.0), destination.clone())?;
                    let mut operations = vec![initialize];
                    if branch {
                        let conditional =
                            ir::operation(&mut sink, 1, Code::Branch, &[Name::Value(values[2])])?;
                        sink.set_destination(
                            DestinationSite::Operation(conditional.0),
                            destination.clone(),
                        )?;
                        for edge in 0..2_i64 {
                            let overwrite = ir::operation(
                                &mut sink,
                                edge + 10,
                                Code::Initialize,
                                &[Name::Value(values[1])],
                            )?;
                            sink.set_destination(
                                DestinationSite::Operation(overwrite.0),
                                destination.clone(),
                            )?;
                            let region = ir::region(&mut sink, edge + 1, &[overwrite])?;
                            sink.set_destination(DestinationSite::Region(region.0), destination.clone())?;
                            sink.set_control(conditional.0, edge, region.0);
                        }
                        operations.push(conditional);
                    }
                    let read = ir::operation(&mut sink, 2, Code::Read, &[])?;
                    sink.set_destination(DestinationSite::Operation(read.0), destination)?;
                    ir::outputs(&mut sink, read, &[Name::Value(values[3])])?;
                    let consumer = ir::operation(
                        &mut sink,
                        3,
                        Code::Scalar(Payload::Binary(BinaryOperator::Add)),
                        &[Name::Value(values[3]), Name::Value(values[0])],
                    )?;
                    ir::outputs(&mut sink, consumer, &[Name::Value(values[4])])?;
                    operations.extend([read, consumer]);
                    let root = ir::region(&mut sink, 0, &operations)?;
                    ir::parameters(
                        &mut sink,
                        root,
                        &[
                            Parameter {
                                name: Name::Value(values[0]),
                                info,
                                diet: observe,
                            },
                            Parameter {
                                name: Name::Value(values[1]),
                                info,
                                diet: observe,
                            },
                            Parameter {
                                name: Name::Value(values[2]),
                                info: boolean_info,
                                diet: observe,
                            },
                        ],
                    )?;
                    let source = sink.add("ValueNameRef", values[0])?;
                    let loaded = sink.add("ValueNameRef", values[3])?;
                    Ok((root.0, read.0, consumer.0, source, loaded))
                })())
            })
            .unwrap()
            .unwrap();
        destinations(&mut graph, vec![root]).unwrap();
        assert_eq!(graph.has_operation(read), branch);
        assert_eq!(
            graph.input(consumer, 0).unwrap(),
            if branch { loaded } else { source }
        );
    }
}
