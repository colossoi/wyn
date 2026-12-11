pub mod process;
use anyhow::{bail, ensure, Context, Result};
use process::Running;
use std::{
    process::Command,
    thread,
    time::{Duration, Instant},
};

pub struct Case {
    pub label: String,
    pub command: Command,
}

#[derive(Debug)]
pub struct CaseFailures(usize);

impl std::fmt::Display for CaseFailures {
    fn fmt(&self, output: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(output, "{} integration cases failed", self.0)
    }
}

impl std::error::Error for CaseFailures {}

pub fn execute(cases: Vec<Case>, keep_going: bool, workers: usize, timeout: Duration) -> Result<()> {
    execute_with_output(cases, keep_going, workers, timeout, false)
}

pub fn execute_with_output(
    cases: Vec<Case>,
    keep_going: bool,
    workers: usize,
    timeout: Duration,
    show_output: bool,
) -> Result<()> {
    ensure!(!cases.is_empty(), "no matching integration cases");
    let start = Instant::now();
    let total = cases.len();
    let mut pending = cases.into_iter();
    let mut active = Vec::<Running>::new();
    let mut failures = 0;
    loop {
        #[cfg(unix)]
        if process::unix::interrupted() {
            bail!("integration gate interrupted");
        }
        while active.len() < workers {
            let Some(case) = pending.next() else { break };
            active.push(
                Running::spawn(case.label.clone(), case.command)
                    .with_context(|| format!("starting {}", case.label))?,
            );
        }
        if active.is_empty() {
            break;
        }
        for i in (0..active.len()).rev() {
            let status = match active[i].poll(timeout) {
                Ok(None) => continue,
                result => result,
            };
            let mut case = active.swap_remove(i);
            let elapsed = case.started.elapsed().as_secs_f64();
            let passed = matches!(status, Ok(Some(s)) if s.success());
            println!(
                "{elapsed:.3}s {}: {}",
                if passed { "ok" } else { "FAILED" },
                case.label
            );
            if passed && show_output {
                print!("{}", case.diagnostics()?);
            }
            if !passed {
                let timed_out = status.is_err();
                if let Err(error) = status {
                    println!("{error:#}");
                }
                if timed_out || !keep_going {
                    active.clear();
                }
                case.stop();
                print!("{}", case.diagnostics()?);
                failures += 1;
                if timed_out || !keep_going {
                    bail!("integration gate stopped at {}", case.label);
                }
            }
        }
        if !active.is_empty() {
            thread::sleep(Duration::from_millis(10));
        }
    }
    println!(
        "{total} integration cases completed in {:.3}s (build excluded)",
        start.elapsed().as_secs_f64()
    );
    if keep_going {
        println!("{} passed, {failures} failed", total - failures);
    }
    if failures > 0 {
        return Err(CaseFailures(failures).into());
    }
    Ok(())
}
