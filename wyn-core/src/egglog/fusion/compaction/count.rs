//! Replace compacted arrays that are observed only through their outer length.
use crate::egglog::dataflow::{
    edit,
    ir::{self, Code, Name, OperationId, Parameter, RegionId},
};
use crate::egglog::graph::{CollectiveInput, DestinationSite};
use crate::egglog::graph::{Graph, State};
use crate::egglog::payload::Payload;
use crate::egglog::query::Query;
use crate::egglog::{timing, OptimizeError};
use crate::op::BinaryOperator;
use crate::types;
use crate::{LookupMap, LookupSet, StableMap};
use egglog_engine::{RawValues, Value, Write};

struct Candidate {
    operation: Value,
    clause: i64,
    slot: i64,
    lengths: Vec<(Value, Value)>,
    observed: bool,
}

pub(in crate::egglog::fusion) fn run(graph: &mut Graph) -> Result<bool, OptimizeError> {
    let _timing = timing::span("Rust compact length");
    let query = Query(graph);
    let Some(compacted) = query.constructor("Compacted", RawValues(vec![]))? else {
        return Ok(false);
    };
    let mut candidates = StableMap::new();
    {
        let structure = graph.structure().read();
        for (&op, results) in &structure.parallels {
            if !query.contains("LiveOperation", op)?
                || !results.kinds.contains(&Some(compacted))
                || query.0.domain_rank(query.0.operation_domain(op)?)? != 1
            {
                continue;
            }
            for (slot, (&output, binding)) in
                structure.outputs.get(&op).into_iter().flatten().zip(&results.bindings).enumerate()
            {
                let Some(clause) = binding.clause else { continue };
                let kind = usize::try_from(clause)
                    .ok()
                    .and_then(|clause| results.kinds.get(clause).copied().flatten());
                if kind == Some(compacted)
                    && structure.collective.get(op, clause, CollectiveInput::Contribution).len() == 1
                {
                    candidates.insert(
                        output,
                        Candidate {
                            operation: op,
                            clause,
                            slot: slot as i64,
                            lengths: Vec::new(),
                            observed: false,
                        },
                    );
                }
            }
        }
    }
    if candidates.is_empty() {
        return Ok(false);
    }
    let mut length_uses = LookupSet::new();
    query.for_each("LengthOperation", |row| {
        if graph.value_to_base::<i64>(row[1]) == 0 {
            let input = query.0.input(row[0], 0_i64)?;
            if let Some(candidate) = candidates.get_mut(&input) {
                let output = query.0.output(row[0], 0_i64)?;
                candidate.lengths.push((row[0], output));
                length_uses.insert((row[0], input));
            }
        }
        Ok(())
    })?;
    candidates.retain(|_, candidate| !candidate.lengths.is_empty());
    if candidates.is_empty() {
        return Ok(false);
    }
    query.for_each("DirectOperationUse", |row| {
        if let Some(candidate) = candidates.get_mut(&row[1]) {
            candidate.observed |= !length_uses.contains(&(row[0], row[1]));
        }
        Ok(())
    })?;
    query.for_each("EndDemand", |row| {
        if let Some(candidate) = candidates.get_mut(&row[1]) {
            candidate.observed = true;
        }
        Ok(())
    })?;
    candidates.retain(|_, candidate| !candidate.observed);
    if candidates.is_empty() {
        return Ok(false);
    }

    let mut reused = Vec::new();
    let mut reductions = Vec::new();
    let mut orders = StableMap::new();
    let mut removed = Vec::new();
    let mut replacements = Vec::new();
    for (_, mut candidate) in candidates {
        let operation = candidate.operation;
        let predicate =
            query.0.collective_input(operation, candidate.clause, CollectiveInput::Predicate, 0)?;
        if let Some(packed) = packed_output(query, operation, predicate)? {
            reused.extend(candidate.lengths.into_iter().map(|(length, _)| (length, packed)));
            continue;
        }
        candidate.lengths.sort_unstable();
        let Some(&(_, output)) = candidate.lengths.first() else {
            continue;
        };
        let region = query.0.operation_region(operation)?;
        let lane = query.0.control_region(operation, 0_i64)?;
        for region in [region, lane] {
            if !orders.contains_key(&region) {
                orders.insert(region, query.0.region_order(region)?.to_vec());
            }
        }
        reductions.push((
            operation,
            candidate.clause,
            candidate.slot,
            predicate,
            output,
            lane,
        ));
        replacements.extend(candidate.lengths.iter().skip(1).map(|&(_, name)| (name, output)));
        removed.extend(candidate.lengths.into_iter().map(|(length, _)| length));
    }

    graph.update(|mut sink| {
        Ok((|| -> Result<(), OptimizeError> {
            for (length, packed) in reused {
                sink.remove("InputDiet", (length, 0_i64))?;
                sink.set_input(length, 0_i64, packed)?;
            }
            let mut before = LookupMap::<Value, Vec<Value>>::new();
            let mut generated = LookupSet::new();
            for (operation, clause, slot, predicate, output, lane) in reductions {
                let (constants, flag) = make_count(&mut sink, operation, clause, slot, predicate, output)?;
                before.entry(operation).or_default().extend(constants);
                orders.entry(lane).or_default().push(flag);
                generated.extend(constants);
                generated.insert(flag);
            }
            // Keep each affected body in Rust while inserting all counts into its order.
            for (region, operations) in orders {
                let mut order = 0_i64;
                for operation in operations {
                    for item in before.remove(&operation).into_iter().flatten().chain([operation]) {
                        if generated.contains(&item) {
                            sink.set_region(item, region);
                        }
                        sink.set_order(item, order);
                        order += 1;
                    }
                }
            }
            Ok(())
        })())
    })??;
    if !replacements.is_empty() {
        edit::replace(graph, &replacements)?;
    }
    if removed.is_empty() {
        edit::changed(graph)?;
    } else {
        edit::remove(graph, &removed)?;
    }
    Ok(true)
}

fn packed_output(
    query: Query<'_>,
    operation: Value,
    predicate: Value,
) -> Result<Option<Value>, OptimizeError> {
    for slot in 0..query.0.output_count(operation) {
        let role = query.0.output_role(operation, slot)?;
        if query.enode("CompactedOutput", role)?.is_none() {
            continue;
        }
        let other = query.0.output_clause(operation, slot)?;
        if query.enode("Folded", query.0.result_kind(operation, other)?)?.is_some()
            && query.0.collective_input_at(operation, other, CollectiveInput::Predicate, 0)
                == Some(predicate)
        {
            return Ok(Some(query.0.output(operation, slot)?));
        }
    }
    Ok(None)
}

fn make_count(
    sink: &mut State<'_, '_, '_>,
    operation: Value,
    clause: i64,
    output_slot: i64,
    predicate: Value,
    output: Value,
) -> Result<([Value; 2], Value), OptimizeError> {
    let context = sink.add("DerivedOperation", (operation, 92_i64, clause))?;
    let element = sink.add("I32", RawValues(Vec::new()))?;
    let element = sink.add("ScalarElement", element)?;
    let info = sink.add("ScalarInfo", element)?;
    let observe = sink.add("Observe", RawValues(Vec::new()))?;
    let zero = constant(sink, context, 0, 0, info)?;
    let one = constant(sink, context, 1, 1, info)?;
    let flag = sink.add("DerivedValue", (context, 92_i64, 2_i64))?;
    sink.set_value_type(flag, info, types::i32())?;
    let id = sink.add("DerivedOperation", (context, 92_i64, 2_i64))?;
    let flag_operation = ir::operation_at(
        sink,
        OperationId(id),
        Code::Scalar(Payload::Select),
        &[Name::Value(zero.1), Name::Value(one.1), Name::Value(predicate)],
    )?;
    sink.add("DiscardableOperation", id)?;
    sink.add("RepeatableOperation", id)?;
    ir::outputs(sink, flag_operation, &[Name::Value(flag)])?;
    let left = sink.add("DerivedValue", (context, 92_i64, 3_i64))?;
    let right = sink.add("DerivedValue", (context, 92_i64, 4_i64))?;
    sink.set_value_type(left, info, types::i32())?;
    sink.set_value_type(right, info, types::i32())?;
    let sum = sink.add("DerivedValue", (context, 92_i64, 5_i64))?;
    sink.set_value_type(sum, info, types::i32())?;
    let id = sink.add("DerivedOperation", (context, 92_i64, 3_i64))?;
    let add = ir::operation_at(
        sink,
        OperationId(id),
        Code::Scalar(Payload::Binary(BinaryOperator::Add)),
        &[Name::Value(left), Name::Value(right)],
    )?;
    sink.add("DiscardableOperation", id)?;
    sink.add("RepeatableOperation", id)?;
    ir::outputs(sink, add, &[Name::Value(sum)])?;
    let reducer = sink.add("DerivedRegion", (context, 92_i64, 0_i64))?;

    sink.add("FlowScope", reducer)?;
    ir::parameters(
        sink,
        RegionId(reducer),
        &[
            Parameter {
                name: Name::Value(left),
                info,
                diet: observe,
            },
            Parameter {
                name: Name::Value(right),
                info,
                diet: observe,
            },
        ],
    )?;
    let destination = sink.allocate_destination(types::i32());
    sink.set_destination(DestinationSite::Region(reducer), destination.clone())?;
    let store = sink.add("DerivedOperation", (context, 92_i64, 4_i64))?;
    ir::operation_at(sink, OperationId(store), Code::Initialize, &[Name::Value(sum)])?;
    sink.set_destination(DestinationSite::Operation(store), destination)?;
    ir::outputs(sink, OperationId(store), &[])?;
    ir::yields(sink, RegionId(reducer), &[])?;
    sink.set_region(id, reducer);
    sink.set_order(id, 0_i64);
    sink.set_region(store, reducer);
    sink.set_order(store, 1_i64);
    let kind = sink.add("Total", RawValues(Vec::new()))?;
    let kind = sink.add("Folded", kind)?;
    sink.set_result_kind(operation, clause, kind)?;
    sink.set_collective_inputs(operation, clause, CollectiveInput::Predicate, Vec::new())?;
    let flag = Name::Value(flag).fact(sink)?;
    sink.set_collective_inputs(operation, clause, CollectiveInput::Contribution, vec![flag])?;
    sink.set_reducer(operation, clause, reducer);
    let neutral = Name::Value(zero.1).fact(sink)?;
    sink.set_collective_inputs(operation, clause, CollectiveInput::Neutral, vec![neutral])?;
    sink.set_output(operation, output_slot, output)?;
    let role = sink.add("TotalOutput", RawValues(Vec::new()))?;
    sink.set_output_role(operation, output_slot, role)?;
    Ok(([zero.0, one.0], flag_operation.0))
}

fn constant(
    sink: &mut State<'_, '_, '_>,
    owner: Value,
    slot: i64,
    bits: i64,
    info: Value,
) -> Result<(Value, Value), OptimizeError> {
    let value = sink.add("DerivedValue", (owner, 92_i64, slot))?;
    sink.set_value_type(value, info, types::i32())?;
    let id = sink.add("DerivedOperation", (owner, 92_i64, slot))?;
    let operation = ir::operation_at(
        sink,
        OperationId(id),
        Code::Constant {
            ty: types::i32(),
            bits,
        },
        &[],
    )?;
    ir::outputs(sink, operation, &[Name::Value(value)])?;
    Ok((id, value))
}
