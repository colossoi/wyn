use super::*;

fn node(deps: &[i64]) -> Node {
    Node {
        soac: true,
        deps: deps.iter().copied().collect(),
        ..Node::default()
    }
}

#[test]
fn contracted_neighbors_include_interior_results_and_respect_barriers() {
    let mut nodes = Graph::from([(0, node(&[])), (1, node(&[0])), (2, node(&[0])), (3, node(&[2]))]);
    let mut groups = BTreeMap::from([(1, Group::from([0, 1])), (3, Group::from([2, 3]))]);
    assert_eq!(pairs(&nodes, &groups), [(1, 3)]);
    groups.insert(2, Group::from([2]));
    groups.insert(3, Group::from([3]));
    nodes.get_mut(&2).unwrap().barrier = true;
    assert_eq!(pairs(&nodes, &groups), [(1, 2)]);
}

#[test]
fn contractions_respect_alternate_paths_and_hard_edges() {
    let mut nodes = Graph::from([
        (0, node(&[])),
        (1, node(&[0])),
        (2, node(&[0])),
        (3, node(&[1, 2])),
    ]);
    assert!(!legal(&nodes, &Group::from([0, 1, 3])));
    let all = Group::from([0, 1, 2, 3]);
    assert!(legal(&nodes, &all));
    nodes.get_mut(&3).unwrap().hard.insert(1);
    assert!(!legal(&nodes, &all));
}
