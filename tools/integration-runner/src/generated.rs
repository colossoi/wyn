use super::*;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Suite {
    assertions: PathBuf,
    targets: Vec<String>,
    sources: Vec<Source>,
    release: bool,
    tests: BTreeSet<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    path: PathBuf,
    name: String,
    #[serde(default)]
    graphics: bool,
}

pub fn run(root: &Path, options: &Options) -> Result<()> {
    let mut suites = Vec::new();
    for name in ["batching", "radix"] {
        let suite: Suite = toml::from_str(&fs::read_to_string(
            root.join(format!("tests/generated-host/{name}.toml")),
        )?)?;
        let prefix = format!("generated-host::{name}");
        let labels: Vec<_> = suite
            .tests
            .iter()
            .map(|test| format!("{prefix}::{test}"))
            .filter(|label| label.contains(&options.filter))
            .collect();
        if !labels.is_empty() {
            suites.push((name, suite, labels));
        }
    }
    ensure!(!suites.is_empty(), "no matching generated-host tests");
    if options.list {
        for (_, _, labels) in suites {
            for label in labels {
                println!("{label}");
            }
        }
        return Ok(());
    }

    let compiler = match env::var_os("WYN") {
        Some(path) => PathBuf::from(path),
        None => sweep::binary(root, "wyn/Cargo.toml", "wyn", false)?,
    };
    let scratch = tempfile::tempdir()?;
    let snapshot = scratch.path().join(compiler.file_name().context("missing compiler file name")?);
    fs::copy(compiler, &snapshot)?;
    let supervisor = env::current_exe()?;
    let mut setup_failed = false;
    let mut all_tests = Vec::new();
    for (name, suite, labels) in suites {
        let prefix = format!("generated-host::{name}");
        let dir = scratch.path().join(name);
        fs::create_dir(&dir)?;
        fs::copy(root.join(suite.assertions), dir.join("lib.rs"))?;
        fs::write(dir.join("Cargo.toml"),format!("[workspace]\n[package]\nname = \"wyn-test-{name}\"\nversion = \"0.0.0\"\nedition = \"2021\"\n[lib]\npath = \"lib.rs\"\n[dependencies]\nwgpu = {{ version = \"27\", features = [\"spirv\"] }}\npollster = \"0.3\"\n"))?;
        // Reuse the viewer's locked WGPU stack, including yanked but pinned transitive versions.
        fs::copy(root.join("extra/viz/Cargo.lock"), dir.join("Cargo.lock"))?;
        let mut setup = Vec::new();
        for source in suite.sources {
            for target in &suite.targets {
                let ext = match target.as_str() {
                    "spirv" => "spv",
                    "wgsl" => "wgsl",
                    _ => anyhow::bail!("unknown target {target}"),
                };
                let stem = if suite.targets.len() > 1 {
                    format!("{}_{ext}", source.name)
                } else {
                    source.name.clone()
                };
                let mut cmd = case_command(&snapshot, &supervisor)?;
                cmd.arg("build").args([
                    "-O",
                    "--target",
                    target,
                    "--target-double",
                    "rust-wgpu",
                    "--max-warnings",
                    "0",
                ]);
                if source.graphics {
                    cmd.arg("--graphics");
                }
                cmd.arg(root.join(&source.path)).arg("-o").arg(dir.join(format!("{stem}.{ext}")));
                setup.push(Case {
                    label: format!("{prefix}::build-{stem}"),
                    command: cmd,
                });
            }
        }
        if let Err(error) = execute(setup, options.keep_going, 4, Duration::from_secs(300)) {
            if !error.is::<wyn_integration::CaseFailures>() {
                return Err(error);
            }
            setup_failed = true;
            eprintln!("{prefix}: {error}");
            continue;
        }
        let mut cmd = Command::new("cargo");
        cmd.current_dir(&dir)
            .args([
                "test",
                "--offline",
                "--no-run",
                "--message-format=json-render-diagnostics",
                "--target-dir",
            ])
            .arg(root.join("extra/target"));
        if suite.release {
            cmd.arg("--release");
        }
        let output = cmd.stderr(std::process::Stdio::inherit()).output()?;
        ensure!(output.status.success(), "building generated Rust host failed");
        let mut discovered = BTreeSet::new();
        for msg in serde_json::Deserializer::from_slice(&output.stdout).into_iter::<Message>() {
            let msg = msg?;
            if msg.reason != "compiler-artifact" || !msg.profile.is_some_and(|p| p.test) {
                continue;
            }
            let Some(exe) = msg.executable else {
                continue;
            };
            let list = Command::new(&exe).args(["--list", "--format", "terse"]).output()?;
            ensure!(list.status.success(), "listing {prefix} failed");
            for test in std::str::from_utf8(&list.stdout)?.lines().filter_map(|l| l.strip_suffix(": test"))
            {
                discovered.insert(test.to_owned());
                let label = format!("{prefix}::{test}");
                if !labels.contains(&label) {
                    continue;
                }
                let mut cmd = case_command(&exe, &supervisor)?;
                cmd.current_dir(&dir).args([test, "--exact", "--nocapture"]);
                if name == "radix" && env::var_os("WGPU_BACKEND").is_none() {
                    cmd.env("WGPU_BACKEND", "vulkan");
                }
                all_tests.push(Case { label, command: cmd });
            }
        }
        ensure!(
            discovered == suite.tests,
            "{prefix} manifest test names differ from the compiled harness: {discovered:?}"
        );
    }
    // A timeout stops the gate even with --keep-going, including across suites.
    if !all_tests.is_empty() {
        execute(all_tests, options.keep_going, 1, Duration::from_secs(300))?;
    }
    ensure!(!setup_failed, "generated-host setup failed");
    Ok(())
}
