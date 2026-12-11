//! Opt-in, source-driven numerical regression tests through the headless viz CLI.
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    source: PathBuf,
    targets: Vec<String>,
    append_source: Option<PathBuf>,
    #[serde(default)]
    wgsl_entry_loops: BTreeMap<String, usize>,
    #[serde(default)]
    wrap_scalar: bool,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    check_viewer_validation: bool,
    #[serde(default)]
    validate_spirv: bool,
    #[serde(default)]
    both_optimization_modes: bool,
    #[serde(default)]
    exact_outputs: bool,
    #[serde(default)]
    cases: Vec<Example>,
    reference: Option<String>,
    contract: Option<String>,
    #[serde(default)]
    sizes: Vec<i32>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Example {
    entry: String,
    #[serde(default)]
    inputs: BTreeMap<String, Vec<i64>>,
    #[serde(default)]
    constants: Vec<String>,
    expected: BTreeMap<String, Value>,
    #[serde(default)]
    bytes: BTreeMap<String, usize>,
    #[serde(default)]
    flat: bool,
    #[serde(default)]
    relative_tolerance: f64,
    #[serde(default)]
    absolute_tolerance: f64,
    #[serde(default)]
    floats: BTreeMap<String, Vec<f32>>,
    #[serde(default)]
    input_files: BTreeMap<String, PathBuf>,
    #[serde(default)]
    images: BTreeMap<String, PathBuf>,
    #[serde(default)]
    prefix: Vec<String>,
}

#[derive(Default)]
struct OutputChecks {
    wrap_scalar: bool,
    viewer_validation: bool,
    exact_outputs: bool,
}

fn checked(cmd: &mut Command, check_viewer_validation: bool) -> Vec<u8> {
    let output = cmd.output().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.status.success() && !(check_viewer_validation && log.contains("Validation Error")),
        "{cmd:?}\n{log}"
    );
    output.stdout
}

fn flatten(value: &Value, dest: &mut Vec<Value>) {
    if let Value::Array(items) = value {
        for item in items {
            flatten(item, dest);
        }
    } else {
        dest.push(value.clone());
    }
}

fn equal(actual: &Value, expected: &Value, atol: f64, rtol: f64) -> bool {
    match (actual, expected) {
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| equal(x, y, atol, rtol))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len() && b.iter().all(|(k, y)| a.get(k).is_some_and(|x| equal(x, y, atol, rtol)))
        }
        (Value::Number(a), Value::Number(b)) if a.is_f64() || b.is_f64() => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            (a - b).abs() <= atol.max(rtol * b.abs())
        }
        _ => actual == expected,
    }
}

impl Example {
    fn run(&self, viz: &Path, shader: &Path, temp: &Path, checks: &OutputChecks) {
        let mut cmd = Command::new(viz);
        cmd.arg("pipeline").arg(shader).args(["--headless", "--no-config", "--entry", &self.entry]);
        if env::var_os("WYN_GPU_NO_VALIDATE").is_some() {
            cmd.arg("--no-validate");
        }
        for (i, (name, words)) in self.inputs.iter().enumerate() {
            let path = temp.join(format!("input-{i}.bin"));
            let data: Vec<u8> = words
                .iter()
                .flat_map(|&word| {
                    assert!((i32::MIN as i64..=u32::MAX as i64).contains(&word));
                    (word as u32).to_le_bytes()
                })
                .collect();
            fs::write(&path, data).unwrap();
            cmd.args(["--input", &format!("{name}:{}", path.display())]);
        }
        for (i, (name, values)) in self.floats.iter().enumerate() {
            let path = temp.join(format!("floats-{i}.bin"));
            fs::write(
                &path,
                values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            )
            .unwrap();
            cmd.args(["--input", &format!("{name}:{}", path.display())]);
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        for (name, path) in &self.input_files {
            cmd.args(["--input", &format!("{name}:{}", root.join(path).display())]);
        }
        for (name, path) in &self.images {
            cmd.args(["--image", &format!("{name}:{}", root.join(path).display())]);
        }
        for constant in &self.constants {
            cmd.args(["--push-constant", constant]);
        }
        assert!(
            !self.expected.is_empty(),
            "missing expected output for {}",
            self.entry
        );
        let dir = tempfile::tempdir_in(temp).unwrap();
        if !checks.exact_outputs {
            for (i, name) in self.expected.keys().enumerate() {
                cmd.args([
                    "--output",
                    &format!("{name}:{}", dir.path().join(format!("{i}.json")).display()),
                ]);
            }
        }
        let stdout = checked(&mut cmd, checks.viewer_validation);
        let outputs = checks.exact_outputs.then(|| {
            let values: BTreeMap<String, Value> = serde_json::from_slice(&stdout).unwrap_or_else(|error| {
                panic!(
                    "could not read results for {}: {error}\n{}",
                    self.entry,
                    String::from_utf8_lossy(&stdout)
                );
            });
            assert!(
                self.expected.keys().eq(values.keys()),
                "{} output names: expected {:?}, got {:?}",
                self.entry,
                self.expected.keys(),
                values.keys()
            );
            values
        });
        for (i, (name, expected)) in self.expected.iter().enumerate() {
            let result: Value = match &outputs {
                Some(values) => values[name].clone(),
                None => serde_json::from_slice(&fs::read(dir.path().join(format!("{i}.json"))).unwrap())
                    .unwrap(),
            };
            if let Some(&bytes) = self.bytes.get(name) {
                assert_eq!(result["byte_length"], json!(bytes), "{name}");
            }
            let actual = result.get("backing_buffer").unwrap_or(&result);
            let actual = if self.flat {
                let mut words = Vec::new();
                flatten(actual, &mut words);
                if self.prefix.contains(name) {
                    words.truncate(expected.as_array().unwrap().len());
                }
                Value::Array(words)
            } else if checks.wrap_scalar && !actual.is_array() {
                json!([actual])
            } else {
                actual.clone()
            };
            assert!(
                equal(
                    &actual,
                    expected,
                    self.absolute_tolerance,
                    self.relative_tolerance
                ),
                "{} {name}\nexpected {expected}\nactual {actual}",
                self.entry
            );
        }
    }
}

#[path = "support/gpu_products.rs"]
mod products;
#[path = "support/gpu_references.rs"]
mod references;

#[test]
#[ignore = "requires a GPU adapter, spirv-val, and the checkout's viz binary"]
fn gpu_fixture() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let file = PathBuf::from(
        env::var_os("WYN_GPU_FIXTURE").expect("select a fixture through wyn-integration --gpu"),
    );
    let name = env::var("WYN_GPU_CASE").expect("select a fixture case through wyn-integration --gpu");
    let mut manifest: BTreeMap<String, Value> = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    let section = manifest.remove(&name).expect("missing GPU case");
    let mut fixture: Fixture = serde_json::from_value(section)
        .unwrap_or_else(|error| panic!("{} case {name}: {error}", file.display()));
    let compiler = env::var_os("WYN_TEST_COMPILER").unwrap_or_else(|| env!("CARGO_BIN_EXE_wyn").into());
    let viz = env::var_os("VIZ")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(format!("extra/target/debug/viz{}", env::consts::EXE_SUFFIX)));
    let checks = OutputChecks {
        wrap_scalar: fixture.wrap_scalar,
        viewer_validation: fixture.check_viewer_validation,
        exact_outputs: fixture.exact_outputs,
    };
    let mut cases = std::mem::take(&mut fixture.cases);
    if let Some(reference) = &fixture.reference {
        cases.extend(references::examples(reference, &fixture.sizes));
    }
    assert!(
        (!cases.is_empty() || fixture.contract.is_some()) && !fixture.targets.is_empty(),
        "empty GPU fixture {}",
        file.display()
    );
    for target in &fixture.targets {
        let ext = match target.as_str() {
            "spirv" => "spv",
            "wgsl" => "wgsl",
            _ => panic!("unknown target {target}"),
        };
        let modes: &[bool] = if fixture.both_optimization_modes { &[false, true] } else { &[false] };
        for &optimized in modes {
            let dir = tempfile::tempdir().unwrap();
            let shader = dir.path().join(format!("result.{ext}"));
            let mut build = Command::new(&compiler);
            let package =
                (fixture.contract.as_deref() == Some("fluid_clock")).then(|| products::clock_package(root));
            let source =
                package.as_ref().map_or_else(|| root.join(&fixture.source), |dir| dir.path().to_owned());
            let source = if let Some(append) = &fixture.append_source {
                let joined = dir.path().join("joined.wyn");
                fs::write(
                    &joined,
                    format!(
                        "{}\n{}",
                        fs::read_to_string(source).unwrap(),
                        fs::read_to_string(root.join(append)).unwrap()
                    ),
                )
                .unwrap();
                joined
            } else {
                source
            };
            build.arg("build").arg(source).args(&fixture.args).args(["-t", target, "-o"]).arg(&shader);
            if optimized {
                build.arg("-O");
            }
            checked(&mut build, false);
            if target == "spirv" && fixture.validate_spirv {
                checked(
                    Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&shader),
                    false,
                );
            }
            if target == "wgsl" && !fixture.wgsl_entry_loops.is_empty() {
                let code = fs::read_to_string(&shader).unwrap();
                for (entry, loops) in &fixture.wgsl_entry_loops {
                    let (_, body) =
                        code.split_once(&format!("fn {entry}_compute(")).expect("missing compute entry");
                    let (body, _) = body.split_once("\n}").expect("unterminated compute entry");
                    assert_eq!(body.matches("loop {").count(), *loops, "{entry} loop traversals");
                }
            }
            if let Some(contract) = &fixture.contract {
                products::check(contract, root, &viz, &shader, dir.path());
            }
            for (i, case) in cases.iter().enumerate() {
                println!(
                    "{} {target} optimized={optimized} {} example {}",
                    fixture.source.display(),
                    case.entry,
                    i + 1
                );
                case.run(&viz, &shader, dir.path(), &checks);
            }
        }
    }
}
