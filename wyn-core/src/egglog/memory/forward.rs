//! Apply scalar-only substitutions without discarding unaffected proofs.
use super::remove_leaves;
use crate::destination::Destination;
use crate::egglog::dataflow::{cse, edit, ir::Code};
use crate::egglog::graph::{DestinationSite, Graph, Origin};
use crate::egglog::scalar::ScalarInputs;
use crate::egglog::{analysis, output_error, query::Query, timing, OptimizeError};
use crate::types::{Type, TypeExt, TypeName};
use crate::{LookupMap, LookupSet};
use egglog_engine::{Value, Write};

/// Forward scalar reads from a preceding initializer in the same straight-line region.
pub(super) fn destinations(graph: &mut Graph, mut regions: Vec<Value>) -> Result<(), OptimizeError> {
    let mut seen = LookupSet::new();
    let mut replacements = Vec::new();
    let mut removed = Vec::new();
    while let Some(region) = regions.pop() {
        if !seen.insert(region) {
            continue;
        }
        let mut initialized = LookupMap::new();
        for operation in Query(graph).operations(region)? {
            let children = graph.attached_regions(operation);
            if !children.is_empty() {
                initialized.clear();
                regions.extend(children);
            }
            let code = graph.code(operation)?;
            if !matches!(code, Code::Read | Code::Initialize) {
                let roots = graph
                    .inputs(operation)
                    .into_iter()
                    .filter_map(|input| graph.referenced_destination(input).map(|place| place.root()))
                    .collect::<LookupSet<_>>();
                initialized.retain(|place: &Destination, _| !roots.contains(&place.root()));
            }
            let Some(destination) = graph.destination_at(DestinationSite::Operation(operation)) else {
                continue;
            };
            if code == Code::Read {
                if let Some(&source) = initialized.get(&destination) {
                    replacements.push((graph.output(operation, 0)?, source));
                    removed.push(operation);
                }
                continue;
            }
            initialized.retain(|place: &Destination, _| {
                place.root() != destination.root()
                    || !(place.fields().starts_with(destination.fields())
                        || destination.fields().starts_with(place.fields()))
            });
            if code == Code::Initialize {
                let source = graph.input(operation, 0)?;
                let ty = graph.value_type(source)?;
                if ty == graph.destination_type(&destination)?
                    && !ty.is_array()
                    && !matches!(ty, Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), _))
                {
                    initialized.insert(destination, source);
                }
            }
        }
    }
    if !replacements.is_empty() {
        edit::replace(graph, &replacements)?;
        edit::remove(graph, &removed)?;
    }
    Ok(())
}

/// Resolve structural identities before creating dataflow and effect proofs.
pub(super) fn before_analysis(graph: &mut Graph, roots: Vec<Value>) -> Result<(), OptimizeError> {
    let _timing = timing::span("Rust structural value forwarding");
    destinations(graph, roots.clone())?;
    let replacements: Vec<_> = cse::find(graph, roots)?.into_iter().collect();
    if replacements.is_empty() {
        return Ok(());
    }
    let mut removed = Vec::new();
    for &(old, _) in &replacements {
        let Some(Origin::Result(operation, 0)) = graph.origin(old) else {
            return Err(output_error("forwarded expression has no defining operation"));
        };
        removed.push(operation);
    }
    edit::replace(graph, &replacements)?;
    edit::remove(graph, &removed)
}

pub(super) fn run(graph: &mut Graph) -> Result<bool, OptimizeError> {
    let roots = Query(graph).live_roots()?;
    let mut candidates = cse::find(graph, roots)?;
    let query = Query(graph);
    let mut pending = Vec::new();
    query.for_each("ForwardCandidate", |row| {
        if row[0] != row[1] {
            candidates.entry(row[0]).or_insert(row[1]);
        }
        pending.push((row[0], row[1]));
        Ok(())
    })?;
    if candidates.is_empty() {
        return Ok(false);
    }
    let _timing = timing::span("Rust value forwarding");
    let candidates = candidates.into_iter().collect::<Vec<_>>();
    let replacements = edit::resolve_replacements(&candidates)?;
    let mut removed = Vec::new();
    for &(old, new) in &replacements {
        let Some(origin) = query.live_origin(old)? else {
            return Err(output_error("forwarded operand has no live memory definition"));
        };
        if query.live_origin(new)?.is_none() {
            return Err(output_error("forwarding target has no live memory definition"));
        }
        if let Origin::Result(operation, 0) = origin {
            if graph.output_count(operation) == 1 {
                removed.push(operation);
            }
        }
    }
    if !pending.is_empty() {
        graph.update(|mut sink| {
            for edge in pending {
                sink.remove("ForwardCandidate", edge)?;
            }
            Ok(())
        })?;
    }
    if replace_local_scalars(graph, &replacements, &removed, false)? {
        return Ok(true);
    }
    edit::replace(graph, &replacements)?;
    if !removed.is_empty() {
        edit::remove(graph, &removed)?;
        return Ok(true);
    }
    analysis::ensure(graph)?;
    Ok(false)
}

/// Exact scalar duplicates can feed effectful users because they supply the same
/// typed value. Other forwards use the ordinary pure-scalar operand path.
pub(in crate::egglog) fn replace_local_scalars(
    graph: &mut Graph,
    replacements: &[(Value, Value)],
    removed: &[Value],
    exact: bool,
) -> Result<bool, OptimizeError> {
    if removed.len() != replacements.len() {
        return Ok(false);
    }
    let Some(inputs) = scalar_inputs(Query(graph), replacements, removed, exact)? else {
        return Ok(false);
    };
    let _timing = timing::span("Rust local scalar forwarding");
    for input in inputs {
        input.apply(graph)?;
    }
    if !remove_leaves::apply(graph, removed, scalar_uses)? {
        return Err(output_error(
            "scalar forwarding changed whether its definitions could be removed",
        ));
    }
    Ok(true)
}

fn scalar_inputs(
    query: Query<'_>,
    replacements: &[(Value, Value)],
    removed: &[Value],
    exact: bool,
) -> Result<Option<Vec<ScalarInputs>>, OptimizeError> {
    let graph = query.0;
    let mut updates = LookupMap::<Value, Vec<(usize, Value)>>::new();
    let structure = graph.structure().read();
    for (&(old, new), &producer) in replacements.iter().zip(removed) {
        let Some(name) = query.value_name(old)? else {
            return Ok(None);
        };
        let scalar = match query.lookup("ValuePrimitive", old)? {
            Some(primitive) => query.lookup("ValuePrimitive", new)? == Some(primitive),
            None if exact => {
                if let Some(info) = query.lookup("ValueType", name)? {
                    query.enode("ScalarInfo", info)?.is_some()
                } else {
                    false
                }
            }
            None => false,
        };
        if !matches!(graph.code(producer)?, Code::Scalar(_) | Code::Constant { .. })
            || !query.flag("PureOperation", producer)?
            || query.contains("LaneDependentOperation", producer)?
            || !scalar
            || structure.argument_uses.contains_key(&old)
            || structure.yields.uses.contains_key(&old)
            || structure.collective.uses.contains_key(&old)
            || structure.collective.uses.contains_key(&name)
            || structure.certificates.uses.contains_key(&name)
            || query.constructor("IndexValue", name)?.is_some()
        {
            return Ok(None);
        }
        for &operand in structure.inputs.values.get(&producer).into_iter().flatten() {
            if query.enode("AccNameRef", operand)?.is_some() {
                return Ok(None);
            }
        }
        for &(user, slot) in structure.inputs.uses.get(&old).into_iter().flatten() {
            let supported = match graph.code(user)? {
                Code::Scalar(_) => exact || query.flag("PureOperation", user)?,
                Code::Branch | Code::Call => exact,
                _ => false,
            };
            if !supported || !query.contains("LiveOperation", user)? {
                return Ok(None);
            }
            let Ok(slot) = usize::try_from(slot) else {
                return Ok(None);
            };
            updates.entry(user).or_default().push((slot, new));
        }
    }
    drop(structure);
    let mut inputs = Vec::new();
    for (user, updates) in updates {
        let Some(change) = ScalarInputs::read(query, user, updates)? else {
            return Ok(None);
        };
        inputs.push(change);
    }
    Ok(Some(inputs))
}

fn scalar_uses(query: Query<'_>, operation: Value) -> Result<Vec<Value>, OptimizeError> {
    let mut uses: LookupSet<_> = query.0.inputs(operation).into_iter().collect();
    for certificate in query.0.operation_certificates(operation) {
        let Some(name) = query.constructor("ValueNameRef", certificate)? else {
            return Err(output_error("scalar certificate has no name"));
        };
        uses.insert(name);
    }
    Ok(uses.into_iter().collect())
}

#[cfg(test)]
#[path = "forward_tests.rs"]
mod tests;
