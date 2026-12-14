//! Contract independent pairs in rounds. Egglog decides whether composition is
//! possible. Each group is a set of original events, so joining two groups can
//! reuse the same lane substitutions regardless of the contraction order.
use super::{extract::facts, OptimizeError};
use egglog_engine::{sort::SetContainer, Core, EGraph, FullState, Value, Write};
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
#[path = "fusion_tests.rs"]
mod tests;
type Group = BTreeSet<i64>;
#[derive(Default, Clone)]
struct Node {
    inputs: BTreeSet<Value>,
    deps: Group,
    hard: Group,
    barrier: bool,
    soac: bool,
}

type Graph = BTreeMap<i64, Node>;
// An outside path out of the group and back in would become a cycle.
// Follow only dependencies between the endpoints of the proposed contraction.
fn legal(nodes: &Graph, group: &Group) -> bool {
    let lo = *group.first().unwrap();
    let mut work = Vec::new();
    for id in group {
        let node = &nodes[id];
        if !node.hard.is_disjoint(group) {
            return false;
        }
        work.extend(node.deps.range(lo..).filter(|k| !group.contains(k)).copied());
    }
    let mut seen = Group::new();
    while let Some(id) = work.pop() {
        if group.contains(&id) {
            return false;
        }
        if seen.insert(id) {
            work.extend(nodes[&id].deps.range(lo..).copied());
        }
    }
    true
}

fn events(db: &mut FullState<'_, '_>, ids: &Group, sites: &BTreeMap<i64, Value>) -> Value {
    db.container_to_value(SetContainer {
        data: ids.iter().map(|i| sites[i]).collect(),
        do_rebuild: true,
    })
}

// Active groups expose all of their inputs and all original result names.
// Visit real producer edges before considering independent users of an input.
fn pairs(nodes: &Graph, active: &BTreeMap<i64, Group>) -> Vec<(i64, i64)> {
    let mut owners = BTreeMap::new();
    let mut users = BTreeMap::new();
    let mut vertical = BTreeSet::new();
    let mut horizontal = BTreeSet::new();
    for (&end, members) in active {
        if !nodes[&end].soac && !nodes[&end].barrier {
            continue;
        }
        for i in members {
            let node = &nodes[i];
            for d in &node.deps {
                if let Some(&a) = owners.get(d) {
                    vertical.insert((a, end));
                }
            }
            for x in &node.inputs {
                if let Some(a) = users.insert(*x, end) {
                    if a != end {
                        horizontal.insert((a, end));
                    }
                }
            }
        }
        // A write can consume a fused producer, but nothing can move past it.
        if nodes[&end].barrier {
            owners.clear();
            users.clear();
        } else {
            for &i in members {
                owners.insert(i, end);
            }
        }
    }
    horizontal.retain(|p| !vertical.contains(p));
    vertical.into_iter().chain(horizontal).collect()
}

struct Region {
    sites: BTreeMap<i64, Value>,
    nodes: Graph,
    active: BTreeMap<i64, Group>,
    tried: BTreeSet<Group>,
}

fn contract(graph: &mut EGraph, regions: &mut BTreeMap<Value, Region>) -> Result<(), OptimizeError> {
    let mut batch = true;
    loop {
        let mut proposals = Vec::new();
        graph.update(|mut db| {
            for (&r, region) in regions.iter_mut() {
                // On singleton input, submit successive edges as one prefix chain.
                // Each prefix still has to succeed. Retry broken chains as pairs.
                let mut path = Group::new();
                for (a, b) in pairs(&region.nodes, &region.active) {
                    if !batch || path.last() != Some(&a) {
                        path = region.active[&a].clone();
                    }
                    let group: Group = path.union(&region.active[&b]).copied().collect();
                    if !region.tried.insert(group.clone()) || !legal(&region.nodes, &group) {
                        continue;
                    }
                    let left = events(&mut db, &path, &region.sites);
                    let right = events(&mut db, &region.active[&b], &region.sites);
                    db.add("FusionJoin", (r, left, right))?;
                    let key = events(&mut db, &group, &region.sites);
                    if batch {
                        path = group.clone();
                    }
                    proposals.push((r, a, b, group, key));
                }
            }
            Ok(())
        })?;
        if proposals.is_empty() {
            break;
        }
        graph.parse_and_run_program(
            None,
            "(run-schedule (saturate soac-fusion) (saturate fusion-candidates))",
        )?;
        // A composable lane expression is not enough. Every surviving name
        // must have a binding before either operand can leave the graph.
        let replacements: BTreeSet<_> =
            facts::<4>(graph, "FusionChoice")?.into_iter().map(|[r, _, members, _]| (r, members)).collect();
        let mut progress = false;
        for (r, a, b, group, key) in proposals {
            if !replacements.contains(&(r, key)) {
                continue;
            }
            let region = regions.get_mut(&r).unwrap();
            if !region.active.get(&a).zip(region.active.get(&b)).is_some_and(|(left, right)| {
                left.len() + right.len() == group.len() && left.is_subset(&group) && right.is_subset(&group)
            }) {
                region.tried.remove(&group);
                continue;
            }
            progress = true;
            region.active.remove(&a);
            region.active.insert(b, group);
        }
        if !progress && !batch {
            break;
        }
        batch = false;
    }
    Ok(())
}

pub(super) fn run(graph: &mut EGraph) -> Result<(), OptimizeError> {
    graph.parse_and_run_program(
        None,
        concat!(
            include_str!("soac_fusion.egg"),
            "(run-schedule (saturate fusion-dependencies))"
        ),
    )?;
    let num = |v| graph.value_to_base::<i64>(v);
    let mut regions = BTreeMap::<Value, BTreeMap<i64, Value>>::new();
    let mut nodes = Graph::new();
    for [r, e, n] in facts(graph, "FusionNode")? {
        regions.entry(r).or_default().insert(num(n), e);
        nodes.entry(num(n)).or_default();
    }
    for [n] in facts(graph, "FusibleSite")? {
        nodes.entry(num(n)).or_default().soac = true;
    }
    for [n] in facts(graph, "FusionBarrier")? {
        nodes.entry(num(n)).or_default().barrier = true;
    }
    for [n, x] in facts(graph, "FusionArray")? {
        nodes.entry(num(n)).or_default().inputs.insert(x);
    }
    for table in ["ValueDependency", "InfusibleDependency"] {
        for [n, d] in facts(graph, table)? {
            let node = nodes.entry(num(n)).or_default();
            node.deps.insert(num(d));
            if table == "InfusibleDependency" {
                node.hard.insert(num(d));
            }
        }
    }
    let mut plans = BTreeMap::new();
    for (r, sites) in regions {
        let active = sites.keys().map(|&n| (n, Group::from([n]))).collect();
        let local = sites
            .keys()
            .map(|n| {
                let mut node = nodes[n].clone();
                node.deps.retain(|d| sites.contains_key(d));
                (*n, node)
            })
            .collect();
        plans.insert(
            r,
            Region {
                sites,
                nodes: local,
                active,
                tried: BTreeSet::new(),
            },
        );
    }
    contract(graph, &mut plans)?;
    graph.update(|mut db| {
        for (r, region) in plans {
            let mut next = None;
            for (n, members) in region.active.into_iter().rev() {
                let key = events(&mut db, &members, &region.sites);
                let id = db.add("Ev", n)?;
                db.add("ChosenGroup", (r, id, key))?;
                if let Some(after) = next {
                    db.add("PreviousGroup", (r, after, id))?;
                }
                next = Some(id);
            }
            if let Some(first) = next {
                db.add("FirstGroup", (r, first))?;
            }
        }
        Ok(())
    })?;
    graph.parse_and_run_program(None, "(run-schedule (saturate fusion-selection))")?;
    Ok(())
}
