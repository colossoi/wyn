use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};
use wyn_integration::{
    execute,
    process::{case_command, Running},
    Case,
};

fn probe(mode: &str, dir: &Path) -> Case {
    let mut cmd = case_command(
        &env::current_exe().unwrap(),
        Path::new(env!("CARGO_BIN_EXE_wyn-integration")),
    )
    .unwrap();
    cmd.args(["helper", "--exact", "--ignored", "--nocapture"])
        .env("WYN_RUNNER_PROBE", mode)
        .env("WYN_PROBE_DIR", dir);
    Case {
        label: mode.to_owned(),
        command: cmd,
    }
}

fn wait_for(path: &Path) {
    let start = Instant::now();
    while !path.exists() {
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "waiting for {}",
            path.display()
        );
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
#[ignore = "child process for the integration supervisor tests"]
fn helper() {
    let mode = env::var("WYN_RUNNER_PROBE").unwrap();
    let dir = PathBuf::from(env::var_os("WYN_PROBE_DIR").unwrap());
    match mode.as_str() {
        "output" => {
            println!("{}", "x".repeat(262144));
            eprintln!("distinctive failure");
            std::process::exit(7);
        }
        "tree" => {
            let mut child = Command::new(env::current_exe().unwrap())
                .args(["helper", "--exact", "--ignored"])
                .env("WYN_RUNNER_PROBE", "grandchild")
                .spawn()
                .unwrap();
            child.wait().unwrap();
        }
        "grandchild" => {
            fs::write(dir.join("ready"), "").unwrap();
            wait_for(&dir.join("release"));
            fs::write(dir.join("survived"), "").unwrap();
        }
        "fail" => {
            wait_for(&dir.join("ready"));
            std::process::exit(1);
        }
        "queued" => fs::write(dir.join("incorrectly-started"), "").unwrap(),
        _ => panic!("unexpected probe"),
    }
}

#[test]
fn large_output_and_exit_code_are_preserved() {
    let dir = tempfile::tempdir().unwrap();
    let case = probe("output", dir.path());
    let mut child = Running::spawn(case.label, case.command).unwrap();
    let status = loop {
        if let Some(status) = child.poll(Duration::from_secs(20)).unwrap() {
            break status;
        }
        thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(status.code(), Some(7));
    let log = child.diagnostics().unwrap();
    assert!(log.contains(&"x".repeat(262144)) && log.contains("distinctive failure"));
}

#[test]
fn timeout_and_fail_fast_kill_descendants_and_cancel_queued_cases() {
    for timeout in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let mut cases = vec![probe("tree", dir.path())];
        if !timeout {
            cases.push(probe("fail", dir.path()));
        }
        cases.push(probe("queued", dir.path()));
        let workers = if timeout { 1 } else { 2 };
        let limit = Duration::from_secs(if timeout { 2 } else { 20 });
        let result = execute(cases, timeout, workers, limit);
        assert!(result.is_err());
        assert!(dir.path().join("ready").exists(), "grandchild never started");
        fs::write(dir.path().join("release"), "").unwrap();
        thread::sleep(Duration::from_millis(250));
        assert!(
            !dir.path().join("survived").exists(),
            "compiler descendant survived"
        );
        assert!(!dir.path().join("incorrectly-started").exists());
    }
}
