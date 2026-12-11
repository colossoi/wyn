#[path = "support/host_checks.rs"]
mod host_checks;
#[path = "support/shader_checks.rs"]
mod shader_checks;
#[path = "support/spirv_checks.rs"]
mod spirv_checks;
mod support;

use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Action {
    Check,
    Build,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Expectations {
    command: Action,
    exit: i32,
    #[serde(default)]
    targets: Vec<String>,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    emit_mir: bool,
    source_path: Option<PathBuf>,
    compare_host: Option<PathBuf>,
    repeat_builds: Option<usize>,
    spirv_min_block_phis: Option<usize>,
    spirv_helpers: Option<usize>,
    shader_entries: Option<usize>,
    #[serde(default)]
    spirv_round_trip: bool,
    #[serde(default)]
    spirv: Vec<spirv_checks::Instructions>,
    #[serde(default)]
    rust_host: bool,
    #[serde(default)]
    host: Vec<host_checks::Expectation>,
    #[serde(default)]
    shader: Vec<shader_checks::Expectation>,
    #[serde(default)]
    spirv_array_loads: Vec<spirv_checks::ArrayLoads>,
    output_path: Option<String>,
    #[serde(default)]
    artifacts: Vec<Artifact>,
    // Omission permits warnings; [] explicitly requires warning-free output.
    warnings: Option<Vec<String>>,
    #[serde(default)]
    errors: Vec<String>,
    #[serde(default)]
    contains: Vec<String>,
    #[serde(default)]
    excludes: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    ssa_entry: Option<String>,
    path: String,
    #[serde(default)]
    targets: Vec<String>,
    #[serde(default)]
    absent: bool,
    starts_with: Option<String>,
    #[serde(default)]
    contains: Vec<String>,
    #[serde(default)]
    excludes: Vec<String>,
}

struct OutputDirectory(PathBuf);
impl OutputDirectory {
    fn new(prefix: &str) -> Self {
        for sequence in 0_u64.. {
            let path = std::env::temp_dir().join(format!("{prefix}_{}_{sequence}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("create test output directory: {error}"),
            }
        }
        panic!("test output directory sequence exhausted");
    }
}

#[test]
fn output_directories_preserve_existing_contents() {
    let first = OutputDirectory::new("wyn_fixture_directory_test");
    fs::write(first.0.join("sentinel"), "preserved").unwrap();
    let second = OutputDirectory::new("wyn_fixture_directory_test");
    assert_ne!(first.0, second.0);
    assert_eq!(fs::read_to_string(first.0.join("sentinel")).unwrap(), "preserved");
}

impl Drop for OutputDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn assert_diagnostics(stderr: &str, kind: &str, expected: &[String]) {
    let prefix = format!("{kind}: ");
    let actual: Vec<_> = stderr.lines().filter_map(|line| line.strip_prefix(&prefix)).collect();
    assert_eq!(actual.len(), expected.len(), "unexpected {kind} count:\n{stderr}");
    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            actual.starts_with(expected),
            "expected {kind} {expected:?}:\n{stderr}"
        );
    }
}

struct FixtureOutput {
    code: Option<i32>,
    stderr: String,
}

fn invoke(command: &mut Command, in_process: bool) -> FixtureOutput {
    if in_process {
        let mut stderr = Vec::new();
        let code = wyn::run_in_process(
            command.get_args(),
            command.get_current_dir().expect("fixture output directory"),
            &mut stderr,
        );
        return FixtureOutput {
            code: Some(i32::from(code)),
            stderr: String::from_utf8(stderr).expect("UTF-8 compiler diagnostics"),
        };
    }
    let output = command.output().expect("run Wyn CLI");
    FixtureOutput {
        code: output.status.code(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

fn run_fixture(path: &Path, compiler: &Path, in_process: bool) {
    let source = fs::read_to_string(path).expect("read fixture");
    let header = source
        .lines()
        .take_while(|line| line.starts_with("--!"))
        .map(|line| line.strip_prefix("--!").unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!header.is_empty(), "fixture must start with --! expectations");
    let expected: Expectations = toml::from_str(&header).expect("valid fixture expectations");
    assert!(
        (expected.host.is_empty()
            && expected.shader.is_empty()
            && expected.compare_host.is_none()
            && !expected.rust_host
            && expected.spirv_array_loads.is_empty()
            && expected.repeat_builds.is_none()
            && expected.spirv_min_block_phis.is_none()
            && expected.spirv_helpers.is_none()
            && expected.shader_entries.is_none()
            && !expected.spirv_round_trip
            && expected.spirv.is_empty())
            || (matches!(expected.command, Action::Build) && expected.exit == 0),
        "host and SPIR-V inspections require a successful build"
    );
    assert!(
        (expected.spirv_array_loads.is_empty()
            && expected.spirv_min_block_phis.is_none()
            && expected.spirv_helpers.is_none()
            && expected.spirv.is_empty()
            && !expected.spirv_round_trip)
            || expected.targets.iter().any(|t| t == "spirv"),
        "array-load inspection requires the SPIR-V target"
    );
    let targets = match expected.command {
        Action::Check => {
            assert!(
                expected.targets.is_empty(),
                "check fixtures cannot specify shader targets"
            );
            vec![""]
        }
        Action::Build => {
            assert!(
                !expected.targets.is_empty(),
                "build fixtures must specify targets"
            );
            assert!(expected.targets.iter().all(|target| matches!(target.as_str(), "spirv" | "wgsl")));
            expected.targets.iter().map(String::as_str).collect()
        }
    };
    assert!(
        !expected.emit_mir || matches!(expected.command, Action::Build),
        "MIR output requires a build"
    );
    for artifact in &expected.artifacts {
        assert!(
            artifact.targets.iter().all(|target| expected.targets.contains(target)),
            "artifact target must be one of the fixture targets"
        );
        assert!(
            !artifact.absent
                || (artifact.contains.is_empty()
                    && artifact.excludes.is_empty()
                    && artifact.starts_with.is_none()),
            "absent artifacts cannot have content expectations"
        );
    }
    if matches!(expected.command, Action::Build) && expected.exit == 0 {
        for target in &expected.targets {
            assert!(
                expected.artifacts.iter().any(|artifact| {
                    !artifact.absent
                        && (artifact.targets.is_empty() || artifact.targets.contains(target))
                        && (artifact.contains.iter().any(|text| !text.is_empty())
                            || artifact.starts_with.as_ref().is_some_and(|text| !text.is_empty()))
                }),
                "successful build for {target} needs an affirmative artifact-content check"
            );
        }
    }
    let name = path.file_stem().unwrap().to_str().unwrap();
    // CLI contracts and determinism across fresh processes need the executable.
    let in_process = in_process && !name.starts_with("cli_") && expected.repeat_builds.is_none();
    let directory = OutputDirectory::new(&format!("wyn_fixture_{name}"));
    for target in targets {
        let directory = OutputDirectory(directory.0.join(if target.is_empty() { "check" } else { target }));
        fs::create_dir(&directory.0).expect("create target output directory");
        let mut command = Command::new(compiler);
        command.arg(match expected.command {
            Action::Check => "check",
            Action::Build => "build",
        });
        command.current_dir(&directory.0);
        if let Some(relative) = &expected.source_path {
            assert!(
                relative.components().all(|part| matches!(part, std::path::Component::Normal(_))),
                "source_path must stay inside the output directory"
            );
            let copied = directory.0.join(relative);
            fs::create_dir_all(copied.parent().unwrap()).expect("create source directory");
            fs::write(copied, &source).expect("copy fixture source");
            command.arg(relative);
        } else {
            command.arg(path);
        }
        if !expected.args.iter().any(|arg| arg == "--max-warnings") {
            command.args(["--max-warnings", "100"]);
        }
        let output_path =
            expected.output_path.as_deref().unwrap_or("output.{target}").replace("{target}", target);
        let output_path = Path::new(&output_path);
        assert!(
            output_path.components().all(|part| matches!(part, std::path::Component::Normal(_))),
            "output_path must stay inside the output directory"
        );
        let artifact = directory.0.join(output_path);
        if matches!(expected.command, Action::Build) {
            fs::create_dir_all(artifact.parent().unwrap()).expect("create artifact directory");
            command.args(["--target", target, "--output"]).arg(output_path);
        }
        if expected.emit_mir {
            command.arg("--output-mir").arg(directory.0.join("output.ssa"));
        }
        let output = invoke(command.args(&expected.args), in_process);
        let stderr = &output.stderr;
        eprintln!("fixture {name} {target}: {:?}", output.code);
        assert_eq!(output.code, Some(expected.exit), "{name} {target}:\n{stderr}");
        assert_diagnostics(stderr, "error", &expected.errors);
        if let Some(warnings) = &expected.warnings {
            assert_diagnostics(stderr, "warning", warnings);
        }
        for text in &expected.contains {
            assert!(stderr.contains(text), "missing {text:?}:\n{stderr}");
        }
        for text in &expected.excludes {
            assert!(!stderr.contains(text), "unexpected {text:?}:\n{stderr}");
        }
        if matches!(expected.command, Action::Build) && expected.exit == 0 {
            support::validate_shader(&artifact, target);
            if !expected.shader.is_empty() {
                shader_checks::check(
                    &fs::read(&artifact).unwrap(),
                    target,
                    &expected.shader,
                    &fs::read_to_string(artifact.with_extension("wynhost")).expect("shader host ABI"),
                );
            }
        }
        if target == "spirv" && !expected.spirv_array_loads.is_empty() {
            spirv_checks::check(&fs::read(&artifact).unwrap(), &expected.spirv_array_loads);
        }
        if target == "spirv" {
            if !expected.spirv.is_empty() || expected.spirv_helpers.is_some() {
                spirv_checks::instructions(
                    &fs::read(&artifact).unwrap(),
                    &expected.spirv,
                    expected.spirv_helpers,
                    Some(&fs::read_to_string(artifact.with_extension("wynhost")).expect("shader host ABI")),
                );
            }
            if expected.spirv_round_trip {
                spirv_checks::round_trip(&fs::read(&artifact).unwrap());
            }
            if let Some(count) = expected.shader_entries {
                let module =
                    naga::front::spv::parse_u8_slice(&fs::read(&artifact).unwrap(), &Default::default())
                        .unwrap();
                assert_eq!(module.entry_points.len(), count, "shader entry count");
            }
            if let Some(minimum) = expected.spirv_min_block_phis {
                spirv_checks::check_block_phis(&fs::read(&artifact).unwrap(), minimum);
            }
        }
        if let Some(count) = expected.repeat_builds {
            assert!((2..=3).contains(&count), "repeat_builds must be 2 or 3");
            let original = fs::read(&artifact).expect("reference shader");
            for _ in 1..count {
                fs::remove_file(&artifact).expect("remove shader before repeat");
                let repeated = command.output().expect("repeat CLI build");
                assert!(
                    repeated.status.success(),
                    "repeat failed: {}",
                    String::from_utf8_lossy(&repeated.stderr)
                );
                let diagnostic_lines = |text: &str| {
                    text.lines()
                        .filter(|line| line.starts_with("error: ") || line.starts_with("warning: "))
                        .map(str::to_owned)
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    diagnostic_lines(&String::from_utf8_lossy(&repeated.stderr)),
                    diagnostic_lines(stderr),
                    "repeated build diagnostics differ"
                );
                let actual = fs::read(&artifact).expect("repeated shader");
                assert_eq!(actual, original, "repeated shader output differs");
            }
        }
        if !expected.host.is_empty() {
            let text = fs::read_to_string(directory.0.join("output.wynhost")).expect("read WHL");
            host_checks::check(&text, &expected.host);
        }
        if let Some(other) = &expected.compare_host {
            assert!(
                expected.source_path.is_none(),
                "host comparison uses original fixture paths"
            );
            let other = path.parent().unwrap().join(other).canonicalize().expect("comparison source");
            let original = fs::read(directory.0.join("output.wynhost")).expect("read reference WHL");
            let mut comparison = Command::new(compiler);
            comparison.current_dir(&directory.0).args(command.get_args().map(|arg| {
                if arg == path.as_os_str() {
                    other.as_os_str()
                } else {
                    arg
                }
            }));
            fs::remove_file(&artifact).expect("remove reference shader before comparison");
            fs::remove_file(directory.0.join("output.wynhost"))
                .expect("remove reference host before comparison");
            let output = invoke(&mut comparison, in_process);
            assert_eq!(output.code, Some(0), "comparison failed: {}", output.stderr);
            assert_diagnostics(&output.stderr, "error", &[]);
            support::validate_shader(&artifact, target);
            assert_eq!(
                fs::read(directory.0.join("output.wynhost")).unwrap(),
                original,
                "host programs differ: {} and {}",
                path.display(),
                other.display()
            );
        }
        if expected.rust_host {
            fs::remove_file(&artifact).expect("remove shader before Rust-host build");
            let output = invoke(command.args(["--target-double", "rust-wgpu"]), in_process);
            assert_eq!(
                output.code,
                Some(0),
                "Rust host emission failed: {}",
                output.stderr
            );
            support::validate_shader(&artifact, target);
            let rust = fs::read_to_string(directory.0.join("output.rs")).expect("Rust host artifact");
            assert!(!rust.trim().is_empty());
            let whl = fs::read_to_string(directory.0.join("output.wynhost")).unwrap();
            host_checks::check_rust(&whl, &rust, &expected.host);
        }
        for artifact in &expected.artifacts {
            if !artifact.targets.is_empty() && !artifact.targets.iter().any(|wanted| wanted == target) {
                continue;
            }
            let path = directory.0.join(artifact.path.replace("{target}", target));
            if artifact.absent {
                assert!(!path.exists(), "unexpected artifact: {}", path.display());
                continue;
            }
            assert!(path.is_file(), "missing artifact: {}", path.display());
            if !artifact.contains.is_empty()
                || !artifact.excludes.is_empty()
                || artifact.starts_with.is_some()
            {
                let text = fs::read_to_string(&path).expect("read text artifact");
                let text = if let Some(entry) = &artifact.ssa_entry {
                    let whl = fs::read_to_string(path.with_extension("wynhost")).unwrap();
                    let shaders = support::source_shaders(&whl, entry);
                    assert!(!shaders.is_empty(), "no shaders for {entry}");
                    shaders
                        .into_iter()
                        .map(|shader| {
                            text.split("\n}")
                                .find(|body| {
                                    body.trim_start()
                                        .lines()
                                        .next()
                                        .is_some_and(|header| header.contains(&format!(" func @{shader}(")))
                                })
                                .unwrap_or_else(|| panic!("missing SSA entry {shader}"))
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    text
                };
                if let Some(prefix) = &artifact.starts_with {
                    assert!(
                        text.starts_with(prefix),
                        "{} must start with {prefix:?}:\n{text}",
                        path.display()
                    );
                }
                for wanted in &artifact.contains {
                    assert!(
                        text.contains(wanted),
                        "{} missing {wanted:?}:\n{text}",
                        path.display()
                    );
                }
                for forbidden in &artifact.excludes {
                    assert!(
                        !text.contains(forbidden),
                        "{} contains {forbidden:?}:\n{text}",
                        path.display()
                    );
                }
            }
        }
    }
}

#[test]
fn compiler_fixtures() {
    // A running Windows executable cannot be rebuilt; keep this run's compiler snapshot.
    let snapshot_directory;
    let compiler = if let Some(snapshot) = std::env::var_os("WYN_TEST_COMPILER") {
        PathBuf::from(snapshot)
    } else {
        snapshot_directory = OutputDirectory::new("wyn_fixture_compiler");
        let compiler = snapshot_directory.0.join("wyn.exe");
        fs::copy(env!("CARGO_BIN_EXE_wyn"), &compiler).expect("snapshot fixture compiler");
        compiler
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    // Package fixtures stay inside their package so imports obey the normal root boundary.
    let mut paths: Vec<_> = if let Some(file) = std::env::var_os("WYN_TEST_FILE") {
        vec![fs::canonicalize(file).expect("resolve selected fixture")]
    } else {
        ["tests/compiler/cases", "pkg/sort/test/compiler"]
            .into_iter()
            .flat_map(|directory| fs::read_dir(root.join(directory)).unwrap())
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "wyn"))
            .collect()
    };
    let filter = std::env::var("WYN_TEST_FILTER").unwrap_or_default();
    paths.retain(|path| path.file_stem().unwrap().to_string_lossy().contains(&filter));
    if let Ok(filter) = std::env::var("WYN_TEST_CASE_FILTER") {
        paths.retain(|path| {
            let path = path.strip_prefix(&root).unwrap_or(path);
            let label = format!("compiler_fixtures::{}", path.to_string_lossy().replace('\\', "/"));
            label.contains(&filter)
        });
    }
    paths.sort();
    assert!(!paths.is_empty(), "no compiler fixtures discovered");
    let in_process = std::env::var_os("WYN_TEST_IN_PROCESS").is_some();
    // Compiler invocations are expensive, even when sharing a process.
    let worker_count = std::thread::available_parallelism().map_or(1, usize::from).min(4).min(paths.len());
    let pending = std::sync::Mutex::new(paths.iter());
    let failures = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..worker_count)
            .map(|_| {
                scope.spawn(|| {
                    let mut failures = Vec::new();
                    loop {
                        let path = pending.lock().unwrap().next();
                        let Some(path) = path else { break };
                        if std::panic::catch_unwind(|| run_fixture(path, &compiler, in_process)).is_err() {
                            failures.push(path.display().to_string());
                        }
                    }
                    failures
                })
            })
            .collect();
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect::<Vec<_>>()
    });
    assert!(failures.is_empty(), "failed fixtures:\n{}", failures.join("\n"));
}
