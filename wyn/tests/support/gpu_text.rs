use super::*;
use sha2::{Digest, Sha256};

fn document(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
fn verify_file(path: &Path, expected: &Value) {
    assert_eq!(
        format!("{:x}", Sha256::digest(fs::read(path).unwrap())),
        expected.as_str().unwrap(),
        "{}",
        path.display()
    );
}
fn metadata(dir: &Path, name: &str) -> Value {
    let data = document(&dir.join(name));
    for (file, info) in data["files"].as_object().unwrap() {
        verify_file(&dir.join(file), &info["sha256"]);
    }
    data
}
fn font(dir: &Path) {
    metadata(dir, "provenance.json");
    let font = document(&dir.join("aileron-mtsdf.json"));
    assert_eq!(font["atlas"]["type"], "mtsdf");
    assert_eq!(font["atlas"]["yOrigin"], "top");
    assert_eq!(font["kerning"], json!([]));
    let glyphs = font["glyphs"].as_array().unwrap();
    assert_eq!(glyphs.len(), 196);
    let codes: BTreeSet<_> = glyphs.iter().map(|g| g["unicode"].as_u64().unwrap()).collect();
    assert!((32..127).all(|c| codes.contains(&c)));
    for g in glyphs {
        if let Some(a) = g.get("atlasBounds") {
            let field = |v: &Value, k: &str| v[k].as_f64().unwrap();
            for (lo, hi, extent) in [("left", "right", "width"), ("top", "bottom", "height")] {
                assert!(
                    field(a, lo) >= 0.0
                        && field(a, lo) < field(a, hi)
                        && field(a, hi) <= field(&font["atlas"], extent)
                );
            }
            let p = &g["planeBounds"];
            assert!(
                ((field(a, "right") - field(a, "left")) / (field(p, "right") - field(p, "left"))
                    - field(&font["atlas"], "size"))
                .abs()
                    < 1e-6
            );
        }
    }
}

type Curve = [[f64; 2]; 3];
fn crossings(curve: &Curve, p: [f64; 2], axis: usize) -> Vec<(f64, f64)> {
    let v = curve.map(|c| c[axis] - p[axis]);
    let (a, b, c) = (v[0] - 2.0 * v[1] + v[2], 2.0 * (v[1] - v[0]), v[0]);
    let mut roots = Vec::new();
    if a.abs() < 1e-16 {
        if b != 0.0 {
            roots.push(-c / b);
        }
    } else {
        let d = b * b - 4.0 * a * c;
        if d > 0.0 {
            roots.extend([(-b - d.sqrt()) / (2.0 * a), (-b + d.sqrt()) / (2.0 * a)]);
        }
    }
    roots
        .into_iter()
        .filter(|t| (0.0..1.0).contains(t))
        .map(|t| {
            let q = curve.map(|q| q[1 - axis]);
            (
                (1.0 - t).powi(2) * q[0] + 2.0 * t * (1.0 - t) * q[1] + t * t * q[2] - p[1 - axis],
                (2.0 * a * t + b).signum(),
            )
        })
        .collect()
}

fn slug(dir: &Path, viz: &Path, shader: &Path, temp: &Path) {
    let data = metadata(dir, "aileron-slug.json");
    verify_file(&dir.join("Aileron-Regular.otf"), &data["fontSha256"]);
    let words = |name: &str| {
        let bytes = fs::read(dir.join(name)).unwrap();
        assert_eq!(bytes.len() % 4, 0);
        bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>()
    };
    let coords = words("aileron-slug-curves.bin");
    let bands = words("aileron-slug-bands.bin");
    let indices = words("aileron-slug-indices.bin");
    assert_eq!(coords.len(), 8 * data["curveCount"].as_u64().unwrap() as usize);
    assert_eq!(bands.len(), 2 * data["bandCount"].as_u64().unwrap() as usize);
    assert_eq!(indices.len(), data["indexCount"].as_u64().unwrap() as usize);
    assert!(coords.iter().all(|&b| f32::from_bits(b).is_finite()));
    let curves: Vec<Curve> = coords
        .chunks_exact(8)
        .map(|r| std::array::from_fn(|i| [0, 1].map(|j| f64::from(f32::from_bits(r[2 * i + j])))))
        .collect();
    let glyphs = data["glyphs"].as_array().unwrap();
    assert_eq!(glyphs.len(), 196);
    let mut samples = Vec::new();
    let mut expected = Vec::new();
    let mut seed = 17u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(seed) / 4294967296.0
    };
    for g in glyphs {
        let start = g["firstCurve"].as_u64().unwrap() as usize;
        let count = g["curveCount"].as_u64().unwrap() as usize;
        let code = g["unicode"].as_u64().unwrap() as f32;
        let bounds: [f64; 4] = std::array::from_fn(|i| g["bounds"][i].as_f64().unwrap());
        for (axis, offset) in [(1, 0), (0, 2)] {
            let header = g["bands"][offset].as_u64().unwrap() as usize;
            let n = g["bands"][offset + 1].as_u64().unwrap() as usize;
            for band in 0..n {
                let k = 2 * (header + band);
                let ids = &indices[bands[k] as usize..(bands[k] + bands[k + 1]) as usize];
                let mut prev = f64::INFINITY;
                for &id in ids {
                    assert!((start..start + count).contains(&(id as usize)));
                    let q = &curves[id as usize];
                    let maximum = q.iter().map(|p| p[1 - axis]).fold(f64::NEG_INFINITY, f64::max);
                    assert!(maximum <= prev);
                    prev = maximum;
                    assert!(q.iter().any(|p| p[axis] != q[0][axis]));
                }
                let width = (bounds[axis + 2] - bounds[axis]) / n as f64;
                let overlap = data["bandOverlapEm"].as_f64().unwrap();
                let lo = bounds[axis] + width * band as f64 - overlap;
                let hi = bounds[axis] + width * (band + 1) as f64 + overlap;
                for (j, q) in curves[start..start + count].iter().enumerate() {
                    let v = q.map(|p| p[axis]);
                    if v.iter().any(|&x| x != v[0])
                        && v.iter().any(|&x| x <= hi)
                        && v.iter().any(|&x| x >= lo)
                    {
                        assert!(ids.contains(&((start + j) as u32)));
                    }
                }
            }
        }
        if count == 0 {
            samples.extend([0.0, 0.0, 1.0 / 131072.0, code]);
            expected.push(0);
            continue;
        }
        let mut accepted = 0;
        for _ in 0..150 {
            let p =
                [0, 1].map(|i| (bounds[i] + (bounds[i + 2] - bounds[i]) * (random() * 1.4 - 0.2)) as f32);
            let mut winding = 0.0;
            let mut fringe = false;
            for q in &curves[start..start + count] {
                for axis in [1, 0] {
                    for (d, direction) in crossings(q, p.map(f64::from), axis) {
                        if d.abs() < 1e-4 {
                            fringe = true;
                        }
                        if axis == 1 && d > 0.0 {
                            winding += direction;
                        }
                    }
                }
            }
            if fringe {
                continue;
            }
            samples.extend([p[0], p[1], 1.0 / 131072.0, code]);
            expected.push(i32::from(winding != 0.0));
            accepted += 1;
            if accepted == 24 {
                break;
            }
        }
        assert_eq!(accepted, 24, "glyph {code}");
    }
    let mut case = Example {
        entry: "font".into(),
        floats: [("samples".into(), samples)].into(),
        flat: true,
        expected: [("font".into(), json!(expected))].into(),
        absolute_tolerance: 1e-3,
        ..Default::default()
    };
    for key in ["curves", "bands", "indices"] {
        case.input_files.insert(key.into(), dir.join(format!("aileron-slug-{key}.bin")));
    }
    case.run(viz, shader, temp, &crate::OutputChecks::default());
    for m in [
        [
            [0.2, 0., 0., -0.2],
            [0., -0.3, 0., 0.1],
            [0., 0., 0., 0.],
            [0., 0., 0., 1.],
        ],
        [
            [0.2, 0.07, 0., -0.2],
            [0.04, -0.3, 0., 0.1],
            [0., 0., 0., 0.],
            [0.05, -0.1, 0., 1.],
        ],
    ] {
        let mut cmd = pipeline(viz, shader);
        cmd.args(["--entry", "dilation", "--no-config"]);
        for (key, vals) in [
            (
                "samples",
                vec![
                    0.2, 0.3, 1., 0., 0.2, 0.3, -1., 0., 0.2, 0.3, 0., 1., 0.2, 0.3, 0., -1.,
                ],
            ),
            ("matrix", m.into_iter().flatten().collect()),
        ] {
            let path = temp.join(format!("{key}.bin"));
            fs::write(
                &path,
                vals.into_iter().flat_map(|x| (x as f32).to_le_bytes()).collect::<Vec<_>>(),
            )
            .unwrap();
            cmd.arg("--input").arg(format!("{key}:{}", path.display()));
        }
        let values = numbers(&read_outputs(&mut cmd)["dilation"]);
        assert_eq!(values.len(), 16);
        let project = |x, y| {
            let w = m[3][0] * x + m[3][1] * y + m[3][3];
            [
                400.0 * (m[0][0] * x + m[0][1] * y + m[0][3]) / w,
                300.0 * (m[1][0] * x + m[1][1] * y + m[1][3]) / w,
            ]
        };
        let before = project(0.2, 0.3);
        for row in values.chunks_exact(4) {
            let after = project(row[0], row[1]);
            assert!(((after[0] - before[0]).hypot(after[1] - before[1]) - 0.5).abs() < 1e-4);
            assert!((row[2] - after[0] / 400.).abs() <= 2e-4 && (row[3] - after[1] / 300.).abs() <= 2e-4);
        }
    }
}

pub(super) fn check(name: &str, root: &Path, viz: &Path, shader: &Path, temp: &Path) {
    let dir = root.join("pkg/text/assets");
    if name == "text" {
        font(&dir);
    } else {
        slug(&dir, viz, shader, temp);
    }
}
