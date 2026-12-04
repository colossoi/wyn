"""Time release wyn build on TinyPorto. Windows memory counters are in bytes."""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


class Memory(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            "peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged", "nonpaged",
            "commit", "peak_commit", "private",
        )
    ]


def memory(process):
    counters = Memory()
    counters.cb = ctypes.sizeof(counters)
    query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Memory), wintypes.DWORD]
    if not query(int(process._handle), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {key: getattr(counters, key) for key in ("peak_ws", "peak_commit", "ws", "private")}


def build(args, mode, index):
    cmd = [str(args.exe.resolve()), "build", "--graphics", "-O", "--target-double", "rust-wgpu",
           "--target", "spirv", str(args.source.resolve()), "-o", str(args.out / "tinyporto.spv")]
    env = dict(os.environ)
    for var in ("WYN_EGGLOG_STAGE", "WYN_EGGLOG_PROFILE", "WYN_EGGLOG_LOCAL_EARLY", "WYN_EGGLOG_SSA_READOUT", "RUST_LOG"):
        env.pop(var, None)
    if args.stage is not None:
        env["WYN_EGGLOG_STAGE"] = args.stage
    if args.early:
        env["WYN_EGGLOG_LOCAL_EARLY"] = "1"
    if args.stage is not None and mode in ("ssa_wall", "profile"):
        env["WYN_EGGLOG_SSA_READOUT"] = "1"
    if mode == "profile":
        cmd.append("--verbose")
        env["WYN_EGGLOG_PROFILE"] = "1"
    log = args.out / f"{mode}-{index}.log"
    checkpoints = {}
    start = time.perf_counter()
    with log.open("w", encoding="utf-8") as output, subprocess.Popen(
        cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    ) as p:
        for line in p.stdout:
            if line.startswith("loop-checkpoint "):
                checkpoints[line.split()[1]] = memory(p)
                p.stdin.write("\n")
                p.stdin.flush()
            output.write(line)
        code = p.wait()
        wall = time.perf_counter() - start
        peak = memory(p)["peak_ws"]
    if code:
        raise RuntimeError(f"wyn build exited {code}. See {log}")
    spans = {}
    for name, milliseconds in re.findall(r"^(.+?): ([\d.]+) ms$", log.read_text(encoding="utf-8"), re.M):
        spans[name] = spans.get(name, 0) + float(milliseconds)
    tables = {}
    sizes = {}
    rule_reports = {}
    roots = None
    ssa = {}
    rejected = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if line.startswith("loop-table "):
            _, label, name, rows, kind = fields
            tables.setdefault(label, {})[name] = {"rows": int(rows), "kind": kind}
        elif line.startswith("loop-size "):
            sizes[fields[1]] = dict(zip(("core_rows", "classes", "containers", "container_bytes_lower_bound"),
                                       map(int, fields[2:]), strict=True))
        elif line.startswith("loop-rule "):
            rule_reports.setdefault(fields[1], []).append(dict(zip(
                ("matches", "search_apply_ns", "merge_ns", "rebuild_ns"), map(int, fields[2:]), strict=True)))
        elif line.startswith("loop-ssa "):
            ssa = dict(zip(("complete", "attempted", "instructions"), map(int, fields[1:]), strict=True))
        elif line.startswith("loop-ssa-rejected "):
            _, count, reason = line.split(maxsplit=2)
            rejected[reason] = int(count)
        elif line.startswith("loop-roots "):
            roots = dict(definitions=int(fields[1]), dag_nodes=int(fields[2]))
    return dict(seconds=wall, peak_ws=peak, checkpoints=checkpoints, spans_ms=spans,
                tables=tables, sizes=sizes, rule_reports=rule_reports, roots=roots, lowered_ssa=ssa, rejected_ssa=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("exe", "source", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--stage", help="Comma-separated optimization increments, or 0 for the control")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--early", action="store_true", help="Run local rules before type queries")
    parser.add_argument("--control", type=Path, help="Stage-0 samples.json from the same readout protocol")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=True, parents=True)
    build(args, "warmup", 0)
    modes = ("wall", "profile") if args.stage is None else ("wall", "ssa_wall", "profile")
    records = {mode: [build(args, mode, i + 1) for i in range(args.runs)] for mode in modes}
    (args.out / "samples.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("wyn build seconds", [round(r["seconds"], 4) for r in records["wall"]])
    print("median seconds", round(statistics.median(r["seconds"] for r in records["wall"]), 4))
    for key in records["profile"][0]["spans_ms"]:
        if key.startswith(("egglog", "loop /", "tlc helpers / select", "tlc helpers / rewrite")):
            print(key, [round(r["spans_ms"].get(key, 0), 3) for r in records["profile"]])
    if args.stage is None:
        return
    print("whole-definition SSA build median seconds",
          round(statistics.median(r["seconds"] for r in records["ssa_wall"]), 4))
    budgets = {0: 0, 1: 1, 2: 1, 3: 6, 4: 6, 5: 15, 6: 29, 7: 2}
    stages = list(map(int, args.stage.split(",")))
    elapsed = statistics.median(r["spans_ms"]["loop / rules"] + r["spans_ms"]["loop / setup"]
                                for r in records["wall"])
    allowance = sum(budgets[stage] for stage in stages)
    print(f"rule setup and execution {elapsed:.3f} ms, budget {allowance} ms")
    failures = []
    if allowance:
        if args.control is None:
            parser.error("Supply --control for a nonzero stage")
        control = json.loads(args.control.read_text(encoding="utf-8"))
        for name in ("egglog / extract entries", "egglog / lower entries to SSA",
                     "loop / extract definitions", "loop / schedule extracted definitions", "loop / lower definitions to SSA"):
            limit = max(r["spans_ms"][name] for r in control["profile"]) + allowance
            value = statistics.median(r["spans_ms"][name] for r in records["profile"])
            print(f"{name}: {value:.3f} ms, limit {limit:.3f} ms")
            if value > limit:
                failures.append(name)
        for mode in ("wall", "ssa_wall"):
            delta = statistics.median(r["seconds"] for r in records[mode]) - statistics.median(
                r["seconds"] for r in control[mode])
            if delta > 5:
                failures.append(f"{mode} +{delta:.3f} s")
    for record in records["profile"]:
        # Original import at bc197e41, measured before type queries or scalar folding.
        imported = 24649
        for label, sizes in record["sizes"].items():
            if sizes["core_rows"] > 2 * imported:
                raise SystemExit(f"{label} has {sizes['core_rows']} core rows against {imported} imported")
    if allowance and elapsed > allowance:
        failures.append("cumulative rule budget")
    if failures:
        raise SystemExit("Performance gate: " + ", ".join(failures))


if __name__ == "__main__":
    main()

