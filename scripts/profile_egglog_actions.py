"""Prepare a diagnostic Cargo path override for egglog-core-relations 3.0.0.
Run the copy with EGGLOG_PARALLEL_DB_LEVEL_OP_CUTOFF=18446744073709551615
so RHS time is nested within serial search/apply wall time. Use stock builds for budgets.
"""
import argparse
from pathlib import Path
import re
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crate", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    target = args.out.resolve() / "egglog-core-relations"
    source = args.crate / "src/free_join/execute.rs"
    code = source.read_text(encoding="utf-8")
    # These three call sites dispatch matched bindings to the batched RHS interpreter.
    code, count = re.subn(r"let succeeded = ((?:state|exec_state)\.run_instrs\([^;\n]+\));",
                          r"let succeeded = timed_rhs(|| \1);", code)
    if count != 3:
        raise ValueError(f"Expected the three 3.0.0 RHS call sites, found {count}")
    marker = "        let merge_timer = Instant::now();\n        let changed = self.merge_all();"
    if code.count(marker) != 1:
        raise ValueError("Expected the ruleset timing boundary")
    code = code.replace(marker, '''        let rhs = RHS_NS.swap(0, std::sync::atomic::Ordering::Relaxed);
        eprintln!("egglog-split {} {} {:?}", search_and_apply_time.as_nanos(), rhs,
                  rule_set.plans.values().next().map(|(_, desc, _)| desc));
''' + marker)
    code += '''
static RHS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn timed_rhs<T>(f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = f();
    RHS_NS.fetch_add(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    result
}
'''
    shutil.copytree(args.crate, target)
    (target / "src/free_join/execute.rs").write_text(code, encoding="utf-8")
    (args.out / "override.toml").write_text(f'paths = ["{target.as_posix()}"]\n', encoding="utf-8")


if __name__ == "__main__":
    main()

