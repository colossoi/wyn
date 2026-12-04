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
    for var in ("WYN_EGGLOG_PROFILE", "WYN_EGGLOG_SSA_READOUT", "RUST_LOG"):
        env.pop(var, None)
    if mode == "profile":
        env["WYN_EGGLOG_SSA_READOUT"] = "1"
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
    rule_hits = {}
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
        elif line.startswith("loop-hits "):
            _, hits, rule = line.split(maxsplit=2)
            rule_hits[rule] = rule_hits.get(rule, 0) + int(hits)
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
                tables=tables, sizes=sizes, rule_reports=rule_reports, rule_hits=rule_hits, roots=roots, lowered_ssa=ssa, rejected_ssa=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("exe", "source", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--control", type=Path, help="Previous compiler samples.json for the five-second wall-time gate")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=True, parents=True)
    build(args, "warmup", 0)
    records = {mode: [build(args, mode, i + 1) for i in range(args.runs)] for mode in ("wall", "profile")}
    (args.out / "samples.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    profile = records["profile"][0]
    tables = profile["tables"]["optimized"]
    ssa = profile["lowered_ssa"]
    print("Full default loop:", ", ".join(profile["rule_reports"]))
    print(f"{profile['roots']['definitions']} imported definitions, {tables['VertexBody']['rows']} real vertex "
          f"{tables['FragmentBody']['rows']} real fragment and {tables.get('KernelBody', {}).get('rows', 0)} real compute bodies, "
          f"{tables.get('StubBody', {}).get('rows', 0)} placeholders. "
          f"Separate SSA diagnostic {ssa['complete']}/{ssa['attempted']}.")
    print("wyn build seconds", [round(r["seconds"], 4) for r in records["wall"]])
    print("median seconds", round(statistics.median(r["seconds"] for r in records["wall"]), 4))
    for key in records["profile"][0]["spans_ms"]:
        if key.startswith(("egglog", "loop /", "tlc helpers / select", "tlc helpers / rewrite")):
            print(key, [round(r["spans_ms"].get(key, 0), 3) for r in records["profile"]])
    if args.control is None:
        return
    control = json.loads(args.control.read_text(encoding="utf-8"))
    wall = statistics.median(r["seconds"] for r in records["wall"])
    previous = statistics.median(r["seconds"] for r in control["wall"])
    delta = wall - previous
    print(f"Ordinary release wyn build: {wall:.3f} s, change from previous compiler {delta:+.3f} s")
    if delta > 5.0:
        raise SystemExit("Performance gate: stage added more than 5 s to ordinary wyn build")


if __name__ == "__main__":
    main()

