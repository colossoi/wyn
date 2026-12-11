use super::*;

pub(super) fn examples(name: &str, sizes: &[i32]) -> Vec<Example> {
    let mut cases = Vec::new();
    for &n in sizes {
        let n = i64::from(n);
        match name {
            "collective_launch" => {
                let xs: Vec<_> = (0..n).map(|i| i64::from(i % 67 != 0) * 65536 + i % 7).collect();
                let mut affine = (1, 0);
                let prefix: Vec<_> = xs
                    .iter()
                    .map(|&x| {
                        affine = (affine.0 * (x >> 16), affine.1 * (x >> 16) + (x & 65535));
                        affine.0 * 65536 + affine.1
                    })
                    .collect();
                cases.push(case(
                    &format!("scan{n}"),
                    &[("xs", &xs)],
                    &[json!(prefix), json!([affine.0 * 65536 + affine.1])],
                ));
            }
            "radix" => {
                let keys: Vec<_> = (0..n).map(|i| i * 17 % 13).collect();
                let ids: Vec<_> = (0..n).rev().collect();
                for (entry, mask) in [("sorted", (1 << 30) - 1), ("step", 3)] {
                    let mut sorted = ids.clone();
                    sorted.sort_by_key(|&i| keys[i as usize] & mask);
                    cases.push(case(entry, &[("keys", &keys), ("ids", &ids)], &[json!(sorted)]));
                }
            }
            "product_scan" | "product_scan_fixed" => {
                let xs: Vec<_> = (0..n).map(|i| i % 11 - 5).collect();
                let prefix = scan(&xs);
                let total: i64 = xs.iter().sum();
                if name == "product_scan_fixed" {
                    for (entry, factor) in [("shared", 1), ("distinct", 2)] {
                        let words: Vec<_> = prefix.iter().flat_map(|&v| [v, factor * v]).collect();
                        cases.push(case(entry, &[("xs", &xs)], &[json!(words), json!([total])]));
                    }
                } else {
                    for entry in ["pair", "record", "nested", "coupled", "shared", "distinct"] {
                        let words: Vec<_> = prefix
                            .iter()
                            .map(|&v| match entry {
                                "shared" => 2 * v + total,
                                "distinct" => 3 * v + total,
                                _ => 3 * v,
                            })
                            .collect();
                        cases.push(case(entry, &[("xs", &xs)], &[json!(words)]));
                    }
                }
            }
            "scan_fusion" | "scan_fusion_fixed" => {
                let fixed = name == "scan_fusion_fixed";
                let keys: Vec<_> = if fixed {
                    (0..n).map(|i| i % 9 - 4).collect()
                } else {
                    (0..=n).map(|i| i % 11 - 5).collect()
                };
                let ids: Vec<_> = (0..n).rev().map(|i| if fixed { i % 8192 } else { i }).collect();
                let gathered: Vec<_> = ids.iter().map(|&i| 2 * keys[i as usize] + 1).collect();
                let prefix = scan(&gathered);
                for (entry, shift) in [("same", 0), ("different", 1)] {
                    let total: i64 = ids.iter().map(|&i| 2 * keys[(i + shift) as usize] + 1).sum();
                    cases.push(case(
                        entry,
                        &[("keys", &keys), ("ids", &ids)],
                        &[json!(prefix), json!([total])],
                    ));
                }
                if !fixed {
                    for entry in ["routed", "initialized", "small", "retained"] {
                        cases.push(scatter(entry, n, true));
                    }
                }
            }
            "compaction" => {
                for pattern in 0..4 {
                    let xs = filter_input(n, pattern);
                    let want: Vec<_> = xs.iter().filter(|&&x| x > 0).map(|&x| 2 * x + 1).collect();
                    let mut example = case(
                        "main",
                        &[("xs", if xs.is_empty() { &[0] } else { &xs })],
                        &[json!([want.len()]), json!(want)],
                    );
                    example.constants.push(format!("n:i32={n}"));
                    example.prefix.push("result_1".into());
                    cases.push(example);
                }
            }
            _ => panic!("unknown collective {name}"),
        }
    }
    if name == "scatter_fixed" {
        for (entry, n) in [
            ("small", 16),
            ("routed", 8193),
            ("initialized", 8193),
            ("retained", 8193),
        ] {
            cases.push(scatter(entry, n, false));
        }
    }
    if name == "compaction" {
        for (entry, n) in [("small", 31), ("large", 8193)] {
            let xs: Vec<_> = (0..n).map(|i| if i % 5 == 0 { -i } else { i }).collect();
            let kept: Vec<_> = xs.iter().copied().filter(|&x| x > 0).collect();
            cases.push(case(entry, &[("xs", &xs)], &[json!(kept)]));
        }
        let xs: Vec<_> = (0..8193).map(|i| i % 5).collect();
        cases.push(case("prefix_scan", &[("xs", &xs)], &[json!(scan(&xs))]));
        let kept: Vec<_> = xs.iter().copied().filter(|x| x % 3 == 1).collect();
        cases.push(case("compact_filter", &[("xs", &xs)], &[json!(kept)]));
        let n = i64::from(*sizes.last().unwrap());
        let xs = filter_input(n, 3);
        let (pos, neg): (Vec<_>, Vec<_>) = xs.iter().copied().partition(|&x| x > 0);
        let mut pair = case(
            "pair",
            &[("xs", &xs)],
            &[json!([pos.len()]), json!(pos), json!([neg.len()]), json!(neg)],
        );
        pair.constants.push(format!("n:i32={n}"));
        pair.prefix = vec!["result_1".into(), "result_3".into()];
        cases.push(pair);
    }
    cases
}

fn scatter(entry: &str, n: i64, runtime: bool) -> Example {
    let ids: Vec<_> = (0..n).rev().collect();
    let keys = vec![1; n as usize + usize::from(runtime)];
    let outputs = if entry == "retained" {
        vec![json!((1..=n).collect::<Vec<_>>()), json!(ids)]
    } else {
        vec![json!(ids)]
    };
    case(entry, &[("ids", &ids), ("keys", &keys)], &outputs)
}

pub(super) fn filter_input(n: i64, pattern: usize) -> Vec<i64> {
    (0..n)
        .map(|i| {
            if pattern == 0 || (pattern == 2 && i % 2 == 0) || (pattern == 3 && (i * 17 + 11) % 101 < 7) {
                i + 1
            } else {
                -(i + 1)
            }
        })
        .collect()
}
