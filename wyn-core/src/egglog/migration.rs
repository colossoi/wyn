//! A pure Egglog primitive for scalar migration. Each vertex costs one blocking
//! read. A residual path through a definition keeps its computation on device.
use super::{extract::invalid, OptimizeError};
use egglog_engine::{
    ast::Span,
    constraint::{SimpleTypeConstraint, TypeConstraint},
    sort::{SetContainer, VecContainer},
    ArcSort, Core, EGraph, Primitive, PurePrim, PureState, Value,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone)]
struct Cut {
    sites: ArcSort,
    edges: ArcSort,
}

pub(super) fn register(graph: &mut EGraph) -> Result<(), OptimizeError> {
    graph.parse_and_run_program(
        None,
        "(sort ScalarNodes (Set Expr)) (sort ScalarEdges (Set Exprs))",
    )?;
    let sort = |name| graph.get_sort_by_name(name).cloned().ok_or_else(|| invalid("migration sort"));
    graph.add_pure_primitive(
        Cut {
            sites: sort("ScalarNodes")?,
            edges: sort("ScalarEdges")?,
        },
        None,
    );
    Ok(())
}

impl Primitive for Cut {
    fn name(&self) -> &str {
        "device-side"
    }
    fn get_type_constraints(&self, span: &Span) -> Box<dyn TypeConstraint> {
        SimpleTypeConstraint::new(
            self.name(),
            vec![
                self.sites.clone(),
                self.edges.clone(),
                self.sites.clone(),
                self.sites.clone(),
            ],
            span.clone(),
        )
        .into_box()
    }
}
impl PurePrim for Cut {
    fn apply<'a, 'db>(&self, mut state: PureState<'a, 'db>, args: &[Value]) -> Option<Value> {
        let containers = state.container_values();
        let sources = containers.get_val::<SetContainer>(args[0])?;
        let edges = containers.get_val::<SetContainer>(args[1])?;
        let sinks = containers.get_val::<SetContainer>(args[2])?;
        let mut arcs = Vec::new();
        for &edge in &edges.data {
            let pair = containers.get_val::<VecContainer>(edge)?;
            let [a, b] = pair.data.as_slice() else {
                return None;
            };
            arcs.push((*a, *b));
        }
        let data = device_side(&sources.data, &arcs, &sinks.data);
        Some(state.register_container(SetContainer {
            data,
            do_rebuild: true,
        }))
    }
}

// Split each variable into an input and output joined by a unit edge.
// Dependency edges have more capacity than any possible vertex cut.
fn device_side<T: Ord + Copy>(sources: &BTreeSet<T>, edges: &[(T, T)], sinks: &BTreeSet<T>) -> BTreeSet<T> {
    let mut ids = BTreeMap::new();
    for &v in sources.iter().chain(sinks).chain(edges.iter().flat_map(|(a, b)| [a, b])) {
        let next = 2 + 2 * ids.len();
        ids.entry(v).or_insert(next);
    }
    let mut residual = vec![BTreeMap::new(); 2 + 2 * ids.len()];
    let infinite = ids.len() + 1;
    for (&v, &id) in &ids {
        residual[id].insert(id + 1, 1);
        if sources.contains(&v) {
            residual[0].insert(id, infinite);
        }
        if sinks.contains(&v) {
            residual[id + 1].insert(1, infinite);
        }
    }
    for &(a, b) in edges {
        residual[ids[&a] + 1].insert(ids[&b], infinite);
    }
    loop {
        let mut parent = vec![None; residual.len()];
        let mut queue = VecDeque::from([0]);
        parent[0] = Some(0);
        while let Some(i) = queue.pop_front() {
            for (&j, &capacity) in &residual[i] {
                if capacity > 0 && parent[j].is_none() {
                    parent[j] = Some(i);
                    queue.push_back(j);
                }
            }
        }
        if parent[1].is_none() {
            return ids.into_iter().filter_map(|(v, i)| parent[i].map(|_| v)).collect();
        }
        let mut j = 1;
        while let Some(i) = parent[j] {
            if j == 0 {
                break;
            }
            *residual[i].entry(j).or_default() -= 1;
            *residual[j].entry(i).or_default() += 1;
            j = i;
        }
    }
}
#[test]
fn shared_scalar_cut() {
    let sources = BTreeSet::from([2, 3]);
    let edges = [(2, 4), (3, 4), (4, 5)];
    assert_eq!(
        device_side(&sources, &edges, &BTreeSet::from([5])),
        BTreeSet::from([2, 3, 4])
    );
    assert_eq!(device_side(&sources, &edges, &BTreeSet::from([2, 5])), sources);
}
