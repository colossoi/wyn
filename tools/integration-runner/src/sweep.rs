use super::*;
use std::io::Write;
use tempfile::{Builder, NamedTempFile};

pub fn binary(root: &Path, manifest: &str, name: &str, release: bool) -> Result<PathBuf> {
    let mut cmd = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cmd.arg("build").args([
        "--manifest-path",
        manifest,
        "--bin",
        name,
        "--message-format=json-render-diagnostics",
    ]);
    if manifest.starts_with("extra/") {
        cmd.arg("--target-dir").arg(root.join("extra/target"));
    }
    if release {
        cmd.arg("--release");
    }
    let output = cmd.stderr(std::process::Stdio::inherit()).output()?;
    ensure!(output.status.success(), "building {name} failed");
    for message in serde_json::Deserializer::from_slice(&output.stdout).into_iter::<Message>() {
        let message = message?;
        if message.target.is_some_and(|t| t.name == name) {
            if let Some(path) = message.executable {
                return Ok(path);
            }
        }
    }
    anyhow::bail!("Cargo did not emit {name}");
}

const PACKAGES: &[(&str, Option<&str>)] = &[
    ("pkg/dist/test/dist_demo.wyn", Some("dist_normal_fill")),
    ("pkg/dist/test/stats_normal.wyn", Some("stats_normal")),
    ("pkg/dist/test/stats_uniform.wyn", Some("stats_uniform")),
    ("pkg/dist/test/stats_exponential.wyn", Some("stats_exponential")),
    ("pkg/dist/test/stats_uniform_int.wyn", Some("stats_uniform_int")),
    ("pkg/noise/test/noise_smoke.wyn", Some("noise_smoke")),
    ("pkg/gtao/test/gtao_smoke.wyn", Some("gtao_smoke")),
    ("pkg/gtao/test/gtao_demo.wyn", None),
];

pub fn run(root: &Path, options: &Options) -> Result<()> {
    let mut files = Vec::new();
    let packages = options.packages || options.run_packages;
    if packages {
        for &(name, _) in PACKAGES {
            files.push(root.join(name));
        }
    } else {
        let tracked = if options.tracked_only {
            let out = Command::new("git").args(["ls-files", "-z", "--", "testfiles"]).output()?;
            ensure!(out.status.success(), "git ls-files failed");
            Some(
                std::str::from_utf8(&out.stdout)?
                    .split('\0')
                    .map(|p| root.join(p))
                    .collect::<BTreeSet<_>>(),
            )
        } else {
            None
        };
        for dir in ["testfiles", "testfiles/playground"] {
            for file in fs::read_dir(root.join(dir))? {
                let path = file?.path();
                if path.extension().is_some_and(|s| s == "wyn")
                    && !path.file_name().unwrap().to_string_lossy().starts_with(".validate-")
                    && tracked.as_ref().is_none_or(|set| set.contains(&path))
                {
                    files.push(path);
                }
            }
        }
    }
    files.sort();
    let scratch = tempfile::tempdir()?;
    let out = options.out_dir.as_deref().unwrap_or(scratch.path());
    let mut cases = Vec::new();
    let mut listed = 0;
    // The parent owns these until every worker exits, including on timeout.
    let mut wrapped: Vec<NamedTempFile> = Vec::new();
    let targets = if packages { vec!["spirv", "wgsl"] } else { vec![options.sweep.as_deref().unwrap()] };
    for file in files {
        let source = file.strip_prefix(root)?.to_string_lossy().replace('\\', "/");
        for target in &targets {
            let label = format!("{target}::{source}");
            if !label.contains(&options.filter) {
                continue;
            }
            if *target == "wgsl"
                && matches!(
                    file.file_stem().and_then(|s| s.to_str()),
                    Some("miner" | "sha256_test")
                )
            {
                println!("skipping {label} (linked SPIR-V helpers)");
                continue;
            }
            if options.list {
                println!("{label}");
                listed += 1;
                continue;
            }
            let mut compile = file.as_path();
            if file.parent().is_some_and(|d| d.ends_with("testfiles/playground")) {
                let text = fs::read_to_string(&file)?;
                if !text.lines().any(|l| l.starts_with("entry ")) {
                    let mut prepared = Builder::new()
                        .prefix(".validate-")
                        .suffix(".wyn")
                        .tempfile_in(file.parent().unwrap())?;
                    writeln!(
                        prepared,
                        "{}\n{text}",
                        include_str!("../../../scripts/playground_image_header.wyn")
                    )?;
                    wrapped.push(prepared);
                    compile = wrapped.last().unwrap().path();
                }
            }
            let mut cmd = case_command(&env::current_exe()?, &env::current_exe()?)?;
            let ext = if *target == "spirv" { "spv" } else { "wgsl" };
            // Shader targets emit sidecars with the same extension.
            let dest = out.join(target).join(&source).with_extension(ext);
            fs::create_dir_all(dest.parent().unwrap())?;
            cmd.arg("--shader-case").arg(compile).arg(target).arg(&dest);
            if !packages || file.ends_with("gtao_demo.wyn") {
                cmd.env("WYN_SWEEP_GRAPHICS", "1");
            }
            if packages && *target == "wgsl" {
                cmd.env("WYN_SWEEP_COMPILE_ONLY", "1");
            }
            if packages && *target == "spirv" && options.run_packages {
                let (_, entry) = PACKAGES.iter().find(|(p, _)| *p == source).unwrap();
                if let Some(entry) = entry {
                    cmd.env("WYN_SWEEP_ENTRY", entry);
                }
            }
            cases.push(Case { label, command: cmd });
        }
    }
    if options.list {
        ensure!(listed > 0, "no matching sweep cases");
        return Ok(());
    }
    ensure!(!cases.is_empty(), "no matching sweep cases");
    let binaries = tempfile::tempdir()?;
    let compiler = binary(root, "wyn/Cargo.toml", "wyn", options.release)?;
    let snapshot = binaries.path().join(compiler.file_name().unwrap());
    fs::copy(compiler, &snapshot)?;
    env::set_var("WYN_TEST_COMPILER", snapshot);
    if options.run_packages || (!packages && targets.contains(&"wgsl")) {
        let viewer = match env::var_os("VIZ") {
            Some(path) => PathBuf::from(path),
            None => binary(root, "extra/viz/Cargo.toml", "viz", options.release)?,
        };
        let snapshot = binaries.path().join(format!("viz{}", env::consts::EXE_SUFFIX));
        fs::copy(&viewer, &snapshot).with_context(|| format!("snapshotting {}", viewer.display()))?;
        env::set_var("WYN_SWEEP_VIZ", snapshot);
    }
    if options.keep && options.out_dir.is_none() {
        println!("retaining shaders at {}", scratch.keep().display());
    }
    wyn_integration::execute_with_output(
        cases,
        options.keep_going,
        4,
        Duration::from_secs(300),
        options.run_packages,
    )
}

pub fn worker() -> Result<()> {
    let mut args = env::args_os().skip(2);
    let source = args.next().context("missing shader source")?;
    let target = args.next().context("missing shader target")?;
    let output = args.next().context("missing shader output")?;
    let mut cmd = Command::new(env::var_os("WYN_TEST_COMPILER").context("missing compiler")?);
    cmd.arg("build").arg(source).arg("-t").arg(&target).arg("-o").arg(&output);
    if env::var_os("WYN_SWEEP_GRAPHICS").is_some() {
        cmd.arg("--graphics");
    }
    ensure!(cmd.status()?.success(), "shader compilation failed");
    ensure!(fs::metadata(&output)?.len() > 0, "empty shader");
    if env::var_os("WYN_SWEEP_COMPILE_ONLY").is_some() {
        return Ok(());
    }
    let mut validate = if target == "spirv" {
        Command::new("spirv-val")
    } else {
        let mut cmd = Command::new(env::var_os("WYN_SWEEP_VIZ").context("missing viz")?);
        cmd.arg("validate");
        cmd
    };
    ensure!(
        validate.arg(&output).status()?.success(),
        "shader validation failed"
    );
    if let Some(entry) = env::var_os("WYN_SWEEP_ENTRY") {
        ensure!(
            Command::new(env::var_os("WYN_SWEEP_VIZ").context("missing viz")?)
                .arg("pipeline")
                .arg(output)
                .args(["--headless", "--no-config"])
                .arg("--entry")
                .arg(entry)
                .status()?
                .success(),
            "GPU smoke execution failed"
        );
    }
    Ok(())
}
