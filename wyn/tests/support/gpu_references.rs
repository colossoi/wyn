use super::*;

#[path = "gpu_arrays.rs"]
mod arrays;
#[path = "gpu_collectives.rs"]
mod collectives;

fn case(entry: &str, inputs: &[(&str, &[i64])], outputs: &[Value]) -> Example {
    let expected = outputs
        .iter()
        .enumerate()
        .map(|(i, value)| {
            let name = if outputs.len() == 1 { entry.to_owned() } else { format!("result_{i}") };
            (name, value.clone())
        })
        .collect();
    Example {
        entry: entry.into(),
        inputs: inputs.iter().map(|&(n, v)| (n.into(), v.to_vec())).collect(),
        expected,
        flat: true,
        ..Default::default()
    }
}

fn scan(values: &[i64]) -> Vec<i64> {
    values
        .iter()
        .scan(0, |sum, x| {
            *sum += x;
            Some(*sum)
        })
        .collect()
}

pub(super) fn examples(reference: &str, sizes: &[i32]) -> Vec<Example> {
    match reference {
        "select" => sizes
            .iter()
            .map(|&n| {
                let xs: Vec<_> = (0..n).map(|i| i % 11 - 5).collect();
                let expected: Vec<_> = xs
                    .iter()
                    .map(|&x| {
                        let chosen = if x < 0 { -x } else { x + 10 };
                        let guarded = if x == 0 { 7 } else { 120 / x };
                        chosen + guarded + 2 * x
                    })
                    .collect();
                Example {
                    entry: "select_lowering".into(),
                    inputs: [("xs".into(), xs.into_iter().map(i64::from).collect())].into(),
                    expected: [("select_lowering".into(), json!(expected))].into(),
                    bytes: [("select_lowering".into(), 4 * n as usize)].into(),
                    ..Default::default()
                }
            })
            .collect(),
        "captured_read" | "snapshot_read" | "tuple_read" => arrays::read(reference, sizes),
        "collective_launch" | "radix" | "product_scan" | "product_scan_fixed" | "scan_fusion"
        | "scan_fusion_fixed" | "scatter_fixed" | "compaction" => collectives::examples(reference, sizes),
        name if name.starts_with("runtime_array_") || name == "allocated_array_loop" => {
            arrays::runtime(name, sizes)
        }
        name if name.starts_with("tinyporto_") => arrays::tinyporto(name, sizes),
        name if name.starts_with("dispatch_") => arrays::dispatch(&name[9..]),
        name @ ("output_copies"
        | "ranked_view_copies"
        | "output_copy_effects"
        | "nested_component_copies") => copies(name),
        "wide_scan_order" => {
            let (mut scale, mut shift) = (1i64, 0i64);
            let words: Vec<_> = (0..33025)
                .flat_map(|i| {
                    let factor = if i % 3 == 0 { -1 } else { 1 };
                    scale *= factor;
                    shift = shift * factor + i % 97;
                    [scale, shift]
                })
                .collect();
            vec![case("main", &[], &[json!(words)])]
        }
        "radix_four_bit_large" => {
            let mut pairs: Vec<_> = (0..513u32).map(|i| ((i % 97).wrapping_mul(2654435761), i)).collect();
            pairs.sort_by_key(|p| p.0);
            vec![case(
                "main",
                &[],
                &[json!(pairs
                    .into_iter()
                    .flat_map(|(key, id)| [key, id])
                    .collect::<Vec<_>>())],
            )]
        }
        "fluid_large_tree" => {
            let mut split = vec![1i64 << 30; 4097];
            for (i, v) in split.iter_mut().take(8).enumerate() {
                *v = (i as i64) << 27;
            }
            let mut merged = vec![1i64 << 30; 4097];
            merged[0] = 0;
            vec![case(
                "tree",
                &[],
                &[json!(split), json!([false]), json!(merged), json!([false])],
            )]
        }
        "fluid_traversal" => {
            let hits = include_bytes!("../../../tests/gpu/data/traversal-hits.bin");
            let mut expected = Vec::new();
            for row in hits.chunks_exact(73) {
                let mut queue = std::collections::VecDeque::from([0usize]);
                let mut leaves = Vec::new();
                while let Some(node) = queue.pop_front() {
                    if row[node] == 0 {
                        continue;
                    }
                    if node >= 9 {
                        leaves.push(node as i64);
                    } else {
                        let first = if node == 0 { 1 } else { 9 + 8 * (node - 1) };
                        queue.extend(first..first + 8);
                    }
                }
                let count = leaves.len() as i64;
                leaves.resize(64, -1);
                expected.extend(leaves);
                expected.push(count);
            }
            let inputs: Vec<_> = hits.iter().copied().map(i64::from).collect();
            vec![case(
                "traverse",
                &[("intersections", &inputs)],
                &[json!(expected)],
            )]
        }
        _ => panic!("unknown GPU reference {reference}"),
    }
}

fn copies(fixture: &str) -> Vec<Example> {
    let xs: Vec<i64> = (0..300).collect();
    let total: i64 = xs.iter().sum();
    let mut cases = Vec::new();
    let mut add = |entry: &str, params: &[(&str, i64)], outputs: &[Value]| {
        let mut example = case(entry, &[], outputs);
        if entry != "range" {
            example.inputs.insert("xs".into(), xs.clone());
        }
        if entry == "effects" {
            example.inputs.insert("bins".into(), xs.clone());
        }
        example.constants = params.iter().map(|(k, v)| format!("{k}:i32={v}")).collect();
        cases.push(example);
    };
    if fixture == "output_copies" {
        add("prefix", &[], &[json!(xs[..3])]);
        add("prefixes", &[], &[json!(xs), json!(xs[..3]), json!(xs[..5])]);
        add(
            "compacted",
            &[],
            &[json!(xs.iter().skip(2).step_by(2).collect::<Vec<_>>())],
        );
        let mut updated = xs.clone();
        updated[0] = -7;
        add("preserve", &[], &[json!(xs[1..]), json!(updated)]);
        add(
            "conditional",
            &[("cutoff", 0)],
            &[json!([]), json!([]), json!([])],
        );
        add(
            "conditional",
            &[("cutoff", 300)],
            &[json!(xs), json!(xs), json!(xs[1..])],
        );
        for count in [0, 1, 65] {
            add(
                "rows",
                &[("start", 2), ("count", count)],
                &[json!(xs[6..6 + 3 * count as usize])],
            );
        }
    }
    for flag in [0, 1] {
        if fixture == "ranked_view_copies" {
            add(
                "ranked_rows",
                &[("flag", flag)],
                &[json!(xs
                    .iter()
                    .map(|x| x + i64::from(flag == 0))
                    .collect::<Vec<_>>())],
            );
        }
        if fixture == "nested_component_copies" {
            add(
                "projected_rows",
                &[("flag", flag)],
                &[
                    json!(xs.iter().map(|x| x + flag - 1).collect::<Vec<_>>()),
                    json!(xs.iter().map(|x| x + flag + 999).collect::<Vec<_>>()),
                ],
            );
        }
        for (start, count) in [(0, 0), (7, 0), (3, 1), (2, 65), (17, 257)] {
            let params = [("start", start), ("count", count)];
            let slice = &xs[start as usize..(start + count) as usize];
            if fixture == "output_copies" && flag == 0 {
                add("shifted", &params, &[json!(slice)]);
                add(
                    "produced",
                    &params,
                    &[json!(slice.iter().map(|x| x + 7).collect::<Vec<_>>())],
                );
                add("mixed", &params, &[json!(xs), json!(slice), json!([total])]);
                add(
                    "range",
                    &[("count", count)],
                    &[json!((0..count).collect::<Vec<_>>())],
                );
            } else if fixture == "output_copy_effects" && start != 0 {
                add(
                    "effects",
                    &[("flag", flag), ("start", start), ("count", count)],
                    &[
                        json!(slice),
                        json!([total + if flag == 1 { 7 } else { 13 }]),
                        json!([total + if flag == 1 { 18 } else { 30 }]),
                    ],
                );
            }
        }
    }
    cases
}
