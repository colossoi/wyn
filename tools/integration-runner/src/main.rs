mod generated;
mod sweep;
use anyhow::{ensure, Context, Result};
use clap::Parser;
use process::case_command;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    time::Duration,
};
use wyn_integration::{execute, process, Case};

#[derive(Parser)]
struct Options {
    #[arg(long, default_value = "")]
    filter: String,
    #[arg(long)]
    keep_going: bool,
    #[arg(long)]
    list: bool,
    /// Run the compiler fixtures in one harness with a shared in-memory prelude.
    #[arg(long, conflicts_with_all = ["gpu", "generated_hosts", "sweep", "packages", "run_packages"])]
    in_process: bool,
    /// Run the opt-in headless GPU fixtures on a local adapter.
    #[arg(long)]
    gpu: bool,
    /// Compile and execute the generated Rust/WGPU host APIs on an adapter.
    #[arg(long, conflicts_with = "gpu")]
    generated_hosts: bool,
    /// Validate top-level testfiles and playground shaders.
    #[arg(long, value_parser=["spirv","wgsl"], conflicts_with_all=["gpu","generated_hosts","packages","run_packages"])]
    sweep: Option<String>,
    /// Compile and validate the library smoke programs.
    #[arg(long, conflicts_with_all=["gpu","generated_hosts"])]
    packages: bool,
    /// Also execute the package smoke programs through their generated host programs.
    #[arg(long, conflicts_with_all=["gpu","generated_hosts"])]
    run_packages: bool,
    #[arg(long, requires = "sweep")]
    tracked_only: bool,
    #[arg(long)]
    keep: bool,
    #[arg(long)]
    out_dir: Option<PathBuf>,
    #[arg(long)]
    release: bool,
}

#[derive(Deserialize)]
struct Message {
    reason: String,
    executable: Option<PathBuf>,
    target: Option<Target>,
    profile: Option<Profile>,
    message: Option<Diagnostic>,
}
#[derive(Deserialize)]
struct Target {
    name: String,
    kind: Vec<String>,
}
#[derive(Deserialize)]
struct Profile {
    test: bool,
}
#[derive(Deserialize)]
struct Diagnostic {
    rendered: Option<String>,
}

fn build(options: &Options) -> Result<(BTreeSet<(String, PathBuf)>, PathBuf)> {
    let mut cargo = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cargo.args(["test", "--no-run", "--message-format=json"]);
    if options.gpu {
        cargo.args(["-p", "wyn", "--test", "gpu_fixtures"]);
    } else if options.in_process {
        cargo.args(["-p", "wyn", "--test", "compiler_fixtures"]);
    } else {
        cargo.args(["--workspace", "--exclude", "wyn-integration", "--tests"]);
    }
    let output = cargo.stderr(std::process::Stdio::inherit()).output()?;
    let mut tests = BTreeSet::new();
    let mut wyn = None;
    for item in serde_json::Deserializer::from_slice(&output.stdout).into_iter::<Message>() {
        let msg = item?;
        if !output.status.success() {
            if let Some(text) = msg.message.and_then(|m| m.rendered) {
                eprint!("{text}");
            }
        }
        if msg.reason != "compiler-artifact" {
            continue;
        }
        if let (Some(path), Some(target)) = (msg.executable, msg.target) {
            if target.kind.iter().any(|k| k == "test") {
                tests.insert((target.name, path));
            } else if target.name == "wyn"
                && target.kind.iter().any(|k| k == "bin")
                && msg.profile.is_some_and(|p| !p.test)
            {
                wyn = Some(path);
            }
        }
    }
    ensure!(output.status.success(), "integration harness build failed");
    Ok((tests, wyn.context("Cargo did not build wyn")?))
}

fn source_fixtures(root: &Path, filter: &str) -> Result<Vec<(String, PathBuf)>> {
    let mut fixtures = Vec::new();
    for directory in ["tests/compiler/cases", "pkg/sort/test/compiler"] {
        for entry in fs::read_dir(root.join(directory))? {
            let path = entry?.path();
            if path.extension().is_none_or(|extension| extension != "wyn") {
                continue;
            }
            let label = format!(
                "compiler_fixtures::{directory}/{}",
                path.file_name().unwrap().to_string_lossy()
            );
            if label.contains(filter) {
                fixtures.push((label, path));
            }
        }
    }
    Ok(fixtures)
}

fn discover(root: &Path, tests: BTreeSet<(String, PathBuf)>, filter: &str, gpu: bool) -> Result<Vec<Case>> {
    let supervisor = env::current_exe()?;
    let mut cases = Vec::new();
    let mut gpu_labels = BTreeSet::new();
    for (target, executable) in tests {
        if target == "gpu_fixtures" {
            if gpu {
                for entry in fs::read_dir(root.join("tests/gpu"))? {
                    let path = entry?.path();
                    if path.extension().is_none_or(|s| s != "json") {
                        continue;
                    }
                    let manifest: BTreeMap<String, serde::de::IgnoredAny> =
                        serde_json::from_slice(&fs::read(&path)?)
                            .with_context(|| format!("reading {}", path.display()))?;
                    for name in manifest.keys() {
                        let label = format!("gpu::{name}");
                        ensure!(gpu_labels.insert(label.clone()), "duplicate GPU case {label}");
                        if label.contains(filter) {
                            let mut command = case_command(&executable, &supervisor)?;
                            command
                                .args(["gpu_fixture", "--exact", "--ignored", "--nocapture"])
                                .env("WYN_GPU_FIXTURE", &path)
                                .env("WYN_GPU_CASE", name);
                            cases.push(Case { label, command });
                        }
                    }
                }
            }
            continue;
        }
        if gpu {
            continue;
        }
        let out = Command::new(&executable).args(["--list", "--format", "terse"]).output()?;
        ensure!(out.status.success(), "listing {target} failed");
        for test in std::str::from_utf8(&out.stdout)?.lines().filter_map(|l| l.strip_suffix(": test")) {
            let base = format!("{target}::{test}");
            let mut add = |label: String, fixture: Option<PathBuf>| -> Result<()> {
                if label.contains(filter) {
                    let mut command = case_command(&executable, &supervisor)?;
                    command.args([test, "--exact", "--nocapture"]);
                    if let Some(path) = fixture {
                        command
                            .env("WYN_TEST_FILE", path)
                            .env("WYN_TEST_FILTER", "")
                            .env_remove("WYN_TEST_IN_PROCESS")
                            .env_remove("WYN_TEST_CASE_FILTER");
                    }
                    cases.push(Case { label, command });
                }
                Ok(())
            };
            if target == "compiler_fixtures" && test == "compiler_fixtures" {
                for (label, path) in source_fixtures(root, filter)? {
                    add(label, Some(path))?;
                }
            } else {
                add(base, None)?;
            }
        }
    }
    cases.sort_by(|a, b| a.label.cmp(&b.label));
    Ok(cases)
}

fn run() -> Result<()> {
    #[cfg(windows)]
    if env::args_os().nth(1).is_some_and(|s| s == "--supervise") {
        std::process::exit(process::windows::supervise()?);
    }
    if env::args_os().nth(1).is_some_and(|s| s == "--shader-case") {
        return sweep::worker();
    }
    let options = Options::parse();
    #[cfg(unix)]
    if !options.in_process {
        process::unix::install_interrupt_handler()?;
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    env::set_current_dir(root)?;
    env::set_var("RUST_MIN_STACK", "16777216");
    if options.sweep.is_some() || options.packages || options.run_packages {
        return sweep::run(root, &options);
    }
    if options.generated_hosts {
        return generated::run(root, &options);
    }
    let (tests, compiler) = build(&options)?;
    if options.in_process {
        return run_in_process(root, &options, tests, &compiler);
    }
    let cases = discover(root, tests, &options.filter, options.gpu)?;
    ensure!(!cases.is_empty(), "no matching integration cases");
    if options.list {
        for case in cases {
            println!("{}", case.label);
        }
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let snapshot = dir.path().join(compiler.file_name().unwrap());
    let compiler = if options.gpu { env::var_os("WYN").map_or(compiler, PathBuf::from) } else { compiler };
    fs::copy(&compiler, &snapshot).with_context(|| format!("snapshotting {}", compiler.display()))?;
    env::set_var("WYN_TEST_COMPILER", snapshot);
    if options.gpu {
        let filename = format!("viz{}", env::consts::EXE_SUFFIX);
        let viewer = env::var_os("VIZ")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("extra/target/debug").join(&filename));
        let snapshot = dir.path().join(filename);
        fs::copy(&viewer, &snapshot).with_context(|| format!("snapshotting {}", viewer.display()))?;
        env::set_var("VIZ", snapshot);
    }
    execute(cases, options.keep_going, 4, Duration::from_secs(300))
}

fn run_in_process(
    root: &Path,
    options: &Options,
    tests: BTreeSet<(String, PathBuf)>,
    compiler: &Path,
) -> Result<()> {
    let fixtures = source_fixtures(root, &options.filter)?;
    ensure!(!fixtures.is_empty(), "no matching compiler fixtures");
    if options.list {
        let mut labels: Vec<_> = fixtures.into_iter().map(|(label, _)| label).collect();
        labels.sort();
        for label in labels {
            println!("{label}");
        }
        return Ok(());
    }
    let (_, harness) = tests
        .into_iter()
        .find(|(name, _)| name == "compiler_fixtures")
        .context("Cargo did not build the compiler fixture harness")?;
    let dir = tempfile::tempdir()?;
    let snapshot = dir.path().join(compiler.file_name().unwrap());
    fs::copy(compiler, &snapshot)?;
    let status = Command::new(harness)
        .args(["compiler_fixtures", "--exact"])
        .env("WYN_TEST_COMPILER", snapshot)
        .env("WYN_TEST_IN_PROCESS", "1")
        .env("WYN_TEST_CASE_FILTER", &options.filter)
        .env_remove("WYN_TEST_FILE")
        .env_remove("WYN_TEST_FILTER")
        .status()?;
    ensure!(status.success(), "in-process compiler fixtures failed");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::source_fixtures;
    use std::fs;

    #[test]
    fn source_fixtures_are_individual_cases() {
        let temp = tempfile::tempdir().unwrap();
        let main = temp.path().join("tests/compiler/cases");
        let sort = temp.path().join("pkg/sort/test/compiler");
        fs::create_dir_all(&main).unwrap();
        fs::create_dir_all(&sort).unwrap();
        fs::write(main.join("rows.wyn"), "").unwrap();
        fs::write(main.join("rows_optimized.wyn"), "").unwrap();
        fs::write(main.join("disabled.wyn_"), "").unwrap();
        fs::write(sort.join("keys.wyn"), "").unwrap();
        assert_eq!(source_fixtures(temp.path(), "").unwrap().len(), 3);
        assert_eq!(
            source_fixtures(temp.path(), "rows.wyn").unwrap(),
            [(
                "compiler_fixtures::tests/compiler/cases/rows.wyn".into(),
                main.join("rows.wyn")
            )]
        );
    }
}
