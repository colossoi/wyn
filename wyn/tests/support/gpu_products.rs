use super::*;
use std::{collections::BTreeSet, fs::File, io::BufReader};

#[path = "gpu_text.rs"]
mod text;

fn pipeline(viz: &Path, shader: &Path) -> Command {
    let mut cmd = Command::new(viz);
    cmd.arg("pipeline").arg(shader).arg("--headless");
    cmd
}
fn read_outputs(cmd: &mut Command) -> Value {
    serde_json::from_slice(&checked(cmd, false)).unwrap()
}
fn numbers(v: &Value) -> Vec<f64> {
    let mut flat = Vec::new();
    flatten(v.get("backing_buffer").unwrap_or(v), &mut flat);
    flat.into_iter()
        .map(|v| v.as_f64().unwrap_or_else(|| f64::from(i32::from(v.as_bool().unwrap()))))
        .collect()
}
fn output(data: &Value, i: usize) -> Vec<f64> {
    numbers(&data[format!("result_{i}")])
}
fn hilbert(mut p: [u32; 3]) -> u32 {
    let mut key = 0;
    for level in (0..10).rev() {
        let [a, b, c] = p.map(|v| (v >> level) & 1 != 0);
        key =
            (key << 3) + [0, 1, 3, 2, 7, 6, 4, 5][usize::from(a) * 4 + usize::from(b) * 2 + usize::from(c)];
        if a && (!b || c) {
            p[0] = !p[0];
        }
        if a && (b || c) || b && !c {
            p[1] = !p[1];
        }
        if a && !b && !c || b && !c {
            p[2] = !p[2];
        }
        if c {
            p.rotate_left(1);
        } else if !b {
            p.swap(0, 2);
        }
    }
    key
}
fn linked(name: &str, values: &Value) {
    if name == "linked_tree" {
        assert_eq!(output(values, 3), [9.0]);
        let mut children = vec![0.0; 17];
        children[0] = 1.0;
        assert_eq!(output(values, 0), children);
        let boxes = output(values, 1);
        assert_eq!(boxes[..4], [0.0, 0.0, 0.0, 16.0]);
        let actual: BTreeSet<_> = boxes[4..36]
            .chunks_exact(4)
            .map(|r| r.iter().map(|&x| x.to_bits()).collect::<Vec<_>>())
            .collect();
        let mut expected = BTreeSet::new();
        for x in [0f64, 8.0] {
            for y in [0f64, 8.0] {
                for z in [0f64, 8.0] {
                    expected.insert([x, y, z, 8.0].map(f64::to_bits).to_vec());
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(
            &output(values, 2)[2..18],
            (0..8).flat_map(|i| [f64::from(i), 1.0]).collect::<Vec<_>>()
        );
    } else if name == "linked_neighbors" {
        let words = numbers(&values["neighbors"]);
        assert_eq!(words.len(), 3 * 98);
        for (row, wanted) in words.chunks_exact(98).zip([&[0.0, 1.0][..], &[0.0, 1.0], &[2.0]]) {
            assert_eq!(&row[..wanted.len()], wanted);
            assert_eq!(row[96..], [wanted.len() as f64, 0.0]);
        }
    } else {
        assert_eq!(output(values, 2), [17.0]);
        let positions = output(values, 0);
        let neighbors = output(values, 1);
        assert_eq!(neighbors.len() / 98, positions.len() / 4);
        for (p, row) in positions.chunks_exact(4).zip(neighbors.chunks_exact(98)) {
            let wanted: BTreeSet<_> = positions
                .chunks_exact(4)
                .enumerate()
                .filter(|(_, q)| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>() < 25.0)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(row[96..], [wanted.len() as f64, 0.0]);
            assert_eq!(
                row[..wanted.len()].iter().map(|&x| x as usize).collect::<BTreeSet<_>>(),
                wanted
            );
        }
    }
}
fn prepare_order(values: &Value) {
    let p = output(values, 0);
    let v = output(values, 1);
    let tree = output(values, 2);
    let keys: Vec<_> =
        p.chunks_exact(4).map(|r| hilbert([0, 1, 2].map(|k| (r[k] * 64.0) as u32))).collect();
    assert!(keys.is_sorted());
    let mut leaves: Vec<_> = tree
        .windows(2)
        .take_while(|w| w[0] != (1 << 30) as f64)
        .map(|w| {
            let (lo, hi) = (w[0] as u32, w[1] as u32);
            (10 - (hi - lo).ilog2() / 3, lo, hi)
        })
        .collect();
    assert!(leaves.iter().map(|l| l.0).collect::<BTreeSet<_>>().len() > 1);
    leaves.sort();
    let mut order = Vec::new();
    for (_, lo, hi) in leaves {
        order.extend(keys.iter().enumerate().filter(|&(_, k)| (lo..hi).contains(k)).map(|(i, _)| i));
    }
    let mut sorted = order.clone();
    sorted.sort();
    assert_eq!(sorted, (0..129).collect::<Vec<_>>());
    assert_eq!(output(values, 4), vec![96.0; 129]);
    assert_eq!(values["result_5"], json!(false));
    let row: Vec<_> = order[..96].iter().map(|&i| i as f64).collect();
    assert_eq!(output(values, 3), row.repeat(129));
    let ids: Vec<_> = v.iter().step_by(4).copied().collect();
    let mut sorted = ids.clone();
    sorted.sort_by(f64::total_cmp);
    assert_eq!(sorted, (0..129).map(f64::from).collect::<Vec<_>>());
    for i in 0..128 {
        assert!(keys[i] != keys[i + 1] || ids[i] < ids[i + 1]);
    }
}
fn rgb(path: &Path) -> Vec<[u8; 3]> {
    let mut reader = png::Decoder::new(BufReader::new(File::open(path).unwrap())).read_info().unwrap();
    let mut bytes = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut bytes).unwrap();
    assert_eq!((info.width, info.height), (64, 64));
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    let channels = match info.color_type {
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        _ => panic!("unexpected image format"),
    };
    bytes[..info.buffer_size()].chunks_exact(channels).map(|p| [p[0], p[1], p[2]]).collect()
}
fn render(viz: &Path, shader: &Path, temp: &Path, options: &[String]) -> (Value, Vec<[u8; 3]>) {
    let path = temp.join("screen.png");
    if path.exists() {
        fs::remove_file(&path).unwrap();
    }
    let mut cmd = pipeline(viz, shader);
    cmd.args(["--size", "64x64", "--max-frames", "1", "--dump-texture"])
        .arg(format!("screen:{}", path.display()))
        .args(options);
    let stdout = checked(&mut cmd, false);
    let outputs = if stdout.iter().all(u8::is_ascii_whitespace) {
        Value::Null
    } else {
        serde_json::from_slice(&stdout).unwrap()
    };
    (outputs, rgb(&path))
}
fn renderer(name: &str, viz: &Path, shader: &Path, temp: &Path) {
    if name == "renderer_production" {
        let images: Vec<_> = (0..3)
            .map(|mode| {
                render(
                    viz,
                    shader,
                    temp,
                    &["--push-constant".into(), format!("mode:i32={mode}")],
                )
                .1
            })
            .collect();
        assert_eq!(images[0], images[1]);
        assert_ne!(images[0], images[2]);
        let background = images[2][0];
        assert!(images[2].iter().all(|&c| c == background));
        assert_eq!(images[0][0], background);
        return;
    }
    for n in [3, 129] {
        for shift in [0.0, 2.0, -3.0] {
            let (outputs, image) = render(
                viz,
                shader,
                temp,
                &[
                    "--uniform".into(),
                    format!("shift:f32={shift}"),
                    "--uniform".into(),
                    format!("particle_count:i32={n}"),
                ],
            );
            let mut spheres: Vec<(f64, f64, f64, [u8; 3])> = vec![
                (-0.15 + shift, 0.55, 0.4, [255, 0, 0]),
                (0.15 + shift, 0.45, 0.2, [0, 255, 0]),
            ];
            spheres.resize(n, (3.0 + shift, 0.5, 0.2, [0, 255, 0]));
            let visible: Vec<_> = spheres
                .iter()
                .enumerate()
                .filter(|(_, s)| f64::abs(s.0) < 1.0 + s.2)
                .map(|(i, _)| i)
                .collect();
            let mut ids: Vec<_> = visible.iter().map(|&i| i as f64).collect();
            ids.resize(n, -1.0);
            assert_eq!(output(&outputs, 1), ids);
            let mut overlap = 0;
            for y in 0..64 {
                for x in 0..64 {
                    let (px, py) = (
                        2.0 * (x as f64 + 0.5) / 64.0 - 1.0,
                        1.0 - 2.0 * (y as f64 + 0.5) / 64.0,
                    );
                    let hits: Vec<_> = visible
                        .iter()
                        .filter_map(|&i| {
                            let (cx, depth, radius, color) = spheres[i];
                            let r2 = ((px - cx).powi(2) + py.powi(2)) / radius.powi(2);
                            (r2 <= 1.0).then(|| (depth - radius * (1.0 - r2).sqrt(), color))
                        })
                        .collect();
                    let want = hits
                        .iter()
                        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
                        .map_or([0; 3], |h| h.1);
                    assert_eq!(image[y * 64 + x], want, "pixel {x},{y}");
                    if hits.len() == 2 && want == [255, 0, 0] {
                        overlap += 1;
                    }
                }
            }
            if shift == 0.0 {
                assert!(overlap > 0);
            }
        }
    }
}

pub(super) fn clock_package(root: &Path) -> tempfile::TempDir {
    let fluid = root.join("fluid-simulation");
    fs::create_dir_all(root.join("tmp")).unwrap();
    let dir = tempfile::Builder::new().prefix("clock-test-").tempdir_in(root.join("tmp")).unwrap();
    let src = dir.path().join("src");
    fs::create_dir(&src).unwrap();
    for entry in fs::read_dir(fluid.join("src")).unwrap() {
        let entry = entry.unwrap();
        if entry.path().extension().is_some_and(|s| s == "wyn") {
            fs::copy(entry.path(), src.join(entry.file_name())).unwrap();
        }
    }
    let manifest = fs::read_to_string(fluid.join("wyn.toml"))
        .unwrap()
        .replace("path = \"", "path = \"../../fluid-simulation/");
    fs::write(dir.path().join("wyn.toml"), manifest).unwrap();
    let config = fs::read_to_string(fluid.join("src/config.wyn")).unwrap();
    assert!(config.contains("def count: i32 = 4320"));
    fs::write(
        src.join("config.wyn"),
        config.replace("def count: i32 = 4320", "def count: i32 = 8"),
    )
    .unwrap();
    dir
}

fn clock(root: &Path, viz: &Path, shader: &Path) {
    let frame = |frames, run| {
        let mut cmd = pipeline(viz, shader);
        cmd.args(["--entry", "fluid", "--config"])
            .arg(root.join("fluid-simulation/fluid.viz.json"))
            .args([
                "--size",
                "640x480",
                "--storage-bytes",
                "previous_positions:128",
                "--storage-bytes",
                "previous_velocities:128",
                "--storage-bytes",
                "previous_tree:16388",
                "--storage-bytes",
                "previous_clock:16",
                "--max-frames",
            ])
            .arg(format!("{frames}"))
            .args(["--push-constant", "preset:i32=0", "--push-constant"])
            .arg(format!("running:i32={run}"));
        read_outputs(&mut cmd)
    };
    let advanced = frame(4, 1);
    let initial = frame(2, 1);
    let paused = frame(6, 0);
    let close = |a: Vec<f64>, b: Vec<f64>| {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.into_iter().zip(b) {
            assert!((a - b).abs() <= 2e-5 * f64::max(1.0, a.abs().max(b.abs())));
        }
    };
    assert_eq!(advanced["result_3"], json!(false));
    close(output(&advanced, 4), vec![0.0, 0.0, 0.0, 3.0]);
    close(output(&paused, 4), vec![0.0; 4]);
    for i in 0..3 {
        close(output(&initial, i), output(&paused, i));
    }
    assert_ne!(output(&advanced, 0), output(&initial, 0));
}

pub(super) fn check(name: &str, root: &Path, viz: &Path, shader: &Path, temp: &Path) {
    match name {
        "linked_tree" | "linked_neighbors" | "linked_mixed_neighbors" => {
            linked(name, &read_outputs(&mut pipeline(viz, shader)))
        }
        "prepare_order" => prepare_order(&read_outputs(&mut pipeline(viz, shader))),
        "renderer_path" | "renderer_production" => renderer(name, viz, shader, temp),
        "fluid_clock" => clock(root, viz, shader),
        "text" | "slug" => text::check(name, root, viz, shader, temp),
        _ => panic!("unknown product contract {name}"),
    }
}
