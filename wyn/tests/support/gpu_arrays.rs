use super::*;

pub(super) fn read(entry: &str, sizes: &[i32]) -> Vec<Example> {
    let mut rows = Vec::new();
    for r in 0..128 {
        rows.extend((0..64).map(|c| r * 2048 + c - 17));
        if entry != "snapshot_read" {
            rows.push(123);
        }
    }
    sizes
        .iter()
        .map(|&n| {
            let mut indices = Vec::new();
            let mut expected = Vec::new();
            for i in 0..i64::from(n) {
                let (r, c) = (i * 17 % 128, i * 31 % 64);
                indices.extend([r, c]);
                let value = r * 2048 + c - 17;
                expected.push(value);
                if entry == "snapshot_read" {
                    expected.push(value + 1);
                }
            }
            case(
                entry,
                &[("rows", &rows), ("indices", &indices)],
                &[json!(expected)],
            )
        })
        .collect()
}

pub(super) fn runtime(name: &str, sizes: &[i32]) -> Vec<Example> {
    sizes
        .iter()
        .map(|&n| {
            let n = i64::from(n);
            let xs = if n == 3 { vec![3, 7, -2] } else { (0..n).map(|i| i % 11 - 5).collect() };
            let branch = if n > 10 { vec![] } else { xs.clone() };
            let values = match name {
                "runtime_array_loop" => xs.iter().map(|v| v + 1).collect(),
                "runtime_array_branch" | "runtime_array_return_alias" | "runtime_array_three_outputs" => {
                    branch.clone()
                }
                "runtime_array_zip_map" => branch.iter().map(|v| 2 * v).collect(),
                "allocated_array_loop" => (0..n).collect(),
                "runtime_array_four_inputs" => xs.iter().map(|v| 4 * v).collect(),
                "runtime_array_rectangular_slice" => {
                    xs.iter().skip(1).flat_map(|v| [*v, v + 1, v + 2]).collect()
                }
                "runtime_array_shrinking_loop" => (2..n).collect(),
                "runtime_array_updated_slice" => {
                    let mut slice: Vec<_> = branch.iter().skip(1).copied().collect();
                    if let Some(x) = slice.first_mut() {
                        *x = 99;
                    }
                    slice
                }
                _ => panic!("unknown array scenario {name}"),
            };
            let tail: Vec<_> = values.iter().skip(1).collect();
            let outputs = match name {
                "runtime_array_return_alias" => vec![json!(values), json!(tail)],
                "runtime_array_three_outputs" => vec![json!(values), json!(values), json!(tail)],
                _ => vec![json!(values)],
            };
            let mut result = case("main", &[("xs", &xs)], &outputs);
            if matches!(name, "allocated_array_loop" | "runtime_array_shrinking_loop") {
                result.inputs = [("n".into(), vec![n])].into();
            }
            if name == "runtime_array_four_inputs" {
                for other in ["ys", "zs", "ws"] {
                    result.inputs.insert(other.into(), xs.clone());
                }
            }
            for (key, value) in &result.expected {
                result.bytes.insert(key.clone(), 4 * value.as_array().unwrap().len());
            }
            result
        })
        .collect()
}

pub(super) fn dispatch(entry: &str) -> Vec<Example> {
    let runtime = entry.ends_with("runtime");
    let values = if runtime {
        vec![vec![], vec![1], (0..65).collect(), vec![100, 200, 300, 400]]
    } else if entry == "projected" {
        vec![(1..=4097).collect()]
    } else {
        vec![vec![1, 2, 3, 4]]
    };
    let limits: &[i64] = if entry == "nested" { &[0, 1, 3, 128] } else { &[0, 1, 3] };
    let mut cases = Vec::new();
    for xs in values {
        for &limit in limits {
            let mut a = xs.clone();
            let mut b: Vec<_> = a.iter().map(|x| 10 * x).collect();
            let (mut total, mut changed) = (0, true);
            let base = entry.trim_end_matches("_runtime");
            for i in 0..limit {
                match base {
                    "conditional" => {
                        if !changed {
                            break;
                        }
                        a = scan(&a);
                        changed = a.iter().any(|&v| v < 100);
                        total += 1;
                    }
                    "counted" => {
                        total += a.iter().sum::<i64>();
                        (a, b) = (
                            b.iter().map(|x| x + i).collect(),
                            a.iter().map(|x| x + 1).collect(),
                        );
                    }
                    "nested" => {
                        a.iter_mut().for_each(|x| *x += 3);
                        total += 1;
                    }
                    "projected" => {
                        if !changed || total >= limit {
                            break;
                        }
                        if total % 2 == 0 {
                            a = scan(&a);
                            total += 1;
                        } else {
                            total += 2;
                            changed = false;
                        }
                    }
                    "runtime" => {
                        a.iter_mut().for_each(|x| *x += 1);
                        total += 1;
                    }
                    _ => panic!("unknown loop {entry}"),
                }
            }
            let outputs = match base {
                "conditional" | "projected" => vec![json!(a), json!([total]), json!([changed])],
                "counted" => vec![json!(a), json!(b), json!([total])],
                _ => vec![json!(a), json!([total])],
            };
            let mut result = case(entry, &[], &outputs);
            if runtime {
                result.inputs.insert("xs".into(), xs.clone());
            }
            result.constants.push(format!("limit:i32={limit}"));
            cases.push(result);
        }
    }
    cases
}

pub(super) fn tinyporto(name: &str, sizes: &[i32]) -> Vec<Example> {
    let mut cases = Vec::new();
    if name == "tinyporto_filter" {
        for &n in sizes {
            for pattern in 0..4 {
                let xs = super::collectives::filter_input(i64::from(n).max(1), pattern);
                let bits: Vec<_> = xs.iter().map(|&x| (x as f32).to_bits() as i64).collect();
                let kept: Vec<_> = xs.iter().take(n as usize).copied().filter(|&x| x > 0).collect();
                let mut result = case("repro", &[("xs", &bits)], &[json!(kept)]);
                result.bytes.insert("repro".into(), kept.len() * 4);
                result.constants.push(format!("n:i32={n}"));
                cases.push(result);
            }
        }
    } else {
        for pattern in 0..3 {
            let events: Vec<_> = (0..32)
                .map(|i| if pattern == 0 || (pattern == 2 && i % 2 == 0) { i + 1 } else { 0 })
                .collect();
            let (mut state, mut prior, mut last) = (0, 0, [0; 4]);
            for (i, &x) in events.iter().enumerate() {
                if x > 0 {
                    state += x;
                    prior += last[i % 4];
                    last[i % 4] = x;
                }
            }
            let outputs = match name {
                "tinyporto_scalar" => vec![json!([state])],
                "tinyporto_prior" => vec![json!([prior])],
                "tinyporto_last" => vec![json!(last)],
                "tinyporto_handoff" => vec![
                    json!((0..64).map(|i| last[i % 4]).collect::<Vec<_>>()),
                    json!((0..128).map(|i| i + state).collect::<Vec<_>>()),
                    json!([state]),
                ],
                _ => panic!("unknown TinyPorto case {name}"),
            };
            cases.push(case("repro", &[("events", &events)], &outputs));
        }
    }
    cases
}
