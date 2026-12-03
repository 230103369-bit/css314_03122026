"""Verification + summary for the Gustafson weak-scaling lab.

Usage:  python3 verify_gustafson.py | tee RESULTS.txt
Checks: all four logs parse; every trial has full telemetry; expected trial counts;
phase additivity; Task 4 IPC/SHM hash equality; cumulative recorded runtime >= 5700 s.
Prints an ASCII table of p, W(p)/W1, Tp, alpha_p, E_weak(p), S_scaled(p).
"""
import json
import os
import re
import subprocess
import sys

import labcommon as lc

REQUIRED_RUNTIME_S = 5700.0 / (lc.QUICK_DIV if lc.QUICK else 1.0)
EXPECTED_TRIALS = {"task1": 3, "task2": 2, "task3": 2, "task4": 1}
TITLES = {"task1": "Task 1  Monte Carlo (embarrassingly parallel)",
          "task2": "Task 2  Memory bandwidth / cache contention",
          "task3": "Task 3  Parallel extraction + serial merge",
          "task4": "Task 4  N-body iso-work"}
TRIAL_KEYS = ("p", "parent_pid", "worker_pids", "T_setup_s", "T_parallel_s", "T_reduce_s",
              "T_p_s", "alpha_p", "S_scaled", "sha256", "parent_rusage", "children_rusage", "ts_unix")
RUSAGE_KEYS = ("utime_s", "stime_s", "maxrss_bytes", "nvcsw", "nivcsw")
HEX64 = re.compile(r"^[0-9a-f]{64}$")

failures = []


def check(cond, msg):
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        failures.append(msg)
    return cond


def load(task):
    path = os.path.join(lc.LOG_DIR, f"{task}.jsonl")
    if not os.path.exists(path):
        return path, None
    recs = []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"  [WARN] {path}:{i} unparsable line skipped (run was killed mid-write)")
    return path, recs


def validate_trial(r):
    problems = [k for k in TRIAL_KEYS if k not in r]
    for key in ("parent_rusage", "children_rusage"):
        if isinstance(r.get(key), dict):
            problems += [f"{key}.{k}" for k in RUSAGE_KEYS if k not in r[key]]
    if "sha256" in r and not HEX64.match(str(r["sha256"])):
        problems.append("sha256 format")
    if "worker_pids" in r and "p" in r and len(r["worker_pids"]) != r["p"]:
        problems.append("worker_pids count != p")
    if all(k in r for k in ("T_setup_s", "T_parallel_s", "T_reduce_s", "T_p_s")):
        s = r["T_setup_s"] + r["T_parallel_s"] + r["T_reduce_s"]
        if abs(s - r["T_p_s"]) > 0.01 * r["T_p_s"] + 1e-3:
            problems.append("phases do not sum to T_p")
    return problems


def summarize(trials):
    """Mean per p; E and S recomputed from mean T1 of the same group."""
    by_p = {}
    for r in trials:
        by_p.setdefault(r["p"], []).append(r)
    if 1 not in by_p:
        return []
    t1 = sum(r["T_p_s"] for r in by_p[1]) / len(by_p[1])
    rows = []
    for p in sorted(by_p):
        rs = by_p[p]
        tp = sum(r["T_p_s"] for r in rs) / len(rs)
        alpha = sum(r["alpha_p"] for r in rs) / len(rs)
        w = sum(r.get("W_ratio", p) for r in rs) / len(rs)
        rows.append((p, w, tp, alpha, t1 / tp, p - alpha * (p - 1), len(rs)))
    return rows


def print_table(title, rows):
    line = "+-----+----------+------------+-----------+-----------+-------------+--------+"
    print(f"\n{title}")
    print(line)
    print("|  p  | W(p)/W1  |   Tp [s]   |  alpha_p  | E_weak(p) | S_scaled(p) | trials |")
    print(line)
    for p, w, tp, a, e, s, n in rows:
        print(f"| {p:>3} | {w:>8.3f} | {tp:>10.2f} | {a:>9.5f} | {e:>9.4f} | {s:>11.4f} | {n:>6} |")
    print(line)


def git_info():
    try:
        out = subprocess.run(["git", "log", "--reverse", "--format=%ct %h %s"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    except Exception:
        return None
    return [(int(l.split(" ", 2)[0]), l.split(" ", 2)[1], l.split(" ", 2)[2] if l.count(" ") >= 2 else "")
            for l in out if l]


def main():
    print("=" * 78)
    print("GUSTAFSON WEAK-SCALING LAB - VERIFICATION REPORT" + ("  (QUICK MODE)" if lc.QUICK else ""))
    print("=" * 78)
    total_runtime = 0.0
    tables = []
    machine = None

    for task in ("task1", "task2", "task3", "task4"):
        path, recs = load(task)
        print(f"\n{task}: {path}")
        if not check(recs is not None, f"{path} exists"):
            continue
        meta = [r for r in recs if r.get("type") == "meta"]
        if meta and meta[0].get("lab_scale", 1.0) != 1.0:
            print(f"  [INFO] run scale = {meta[0]['lab_scale']:.3f} (calibration targets scaled)")
        if any(r.get("type") == "interrupted" for r in recs):
            print("  [INFO] task was stopped early - only completed trials are counted")
        trials = [r for r in recs if r.get("type") == "trial"]
        calib = [r for r in recs if r.get("type") == "calibration"]
        check(len(meta) == 1, "exactly one meta record (machine telemetry)")
        if meta and machine is None:
            machine = meta[0].get("machine")
        bad = {i: validate_trial(r) for i, r in enumerate(trials)}
        bad = {i: v for i, v in bad.items() if v}
        check(not bad, f"{len(trials)} trial records carry full telemetry"
              + (f" (problems: {list(bad.items())[:3]})" if bad else ""))
        ps = sorted({r["p"] for r in trials if "p" in r})
        check(ps == list(lc.P_VALUES), f"p values {ps} == {list(lc.P_VALUES)}")
        modes = sorted({r.get("mode", "-") for r in trials})
        for mode in modes:
            for p in lc.P_VALUES:
                n = sum(1 for r in trials if r["p"] == p and r.get("mode", "-") == mode)
                if n < EXPECTED_TRIALS[task]:
                    check(False, f"{task} mode={mode} p={p}: {n} trials < {EXPECTED_TRIALS[task]}")
        ts = [r["ts_unix"] for r in recs if "ts_unix" in r]
        check(ts == sorted(ts), "record timestamps are chronological")
        if task == "task1":
            t1 = [r for r in trials if r["p"] == 1]
            check(bool(t1) and all(r.get("T1_in_window") for r in t1),
                  "Task 1 calibration: every p=1 trial within [180, 210] s"
                  + (" (window scaled by run scale)" if meta and meta[0].get("lab_scale", 1.0) != 1.0 else ""))
        if task == "task4":
            for p in lc.P_VALUES:
                ipc = [r["sha256"] for r in trials if r["p"] == p and r.get("mode") == "ipc"]
                shm = [r["sha256"] for r in trials if r["p"] == p and r.get("mode") == "shm"]
                check(bool(ipc) and ipc == shm, f"p={p}: IPC hash == SharedMemory hash "
                      f"({ipc[0][:16] if ipc else '-'}...)")
        rt = sum(r["T_p_s"] for r in trials) + sum(r.get("elapsed_s", 0.0) for r in calib)
        total_runtime += rt
        print(f"  recorded runtime: {rt:,.1f} s ({rt / 60:.1f} min)")
        for mode in modes:
            sub = [r for r in trials if r.get("mode", "-") == mode]
            title = TITLES[task] + (f"  [{mode.upper()}]" if mode != "-" else "")
            tables.append((title, summarize(sub)))

    print()
    check(total_runtime >= REQUIRED_RUNTIME_S,
          f"cumulative recorded runtime {total_runtime:,.1f} s ({total_runtime / 60:.1f} min) "
          f">= {REQUIRED_RUNTIME_S:,.0f} s")

    print("\n" + "=" * 78 + "\nSUMMARY TABLES  (Tp = mean over trials; E = T1/Tp; S = p - alpha*(p-1))\n" + "=" * 78)
    if machine:
        keys = ("nodename", "machdep.cpu.brand_string", "cpu_count", "hw.perflevel0.physicalcpu",
                "hw.perflevel1.physicalcpu", "phys_mem_bytes", "platform", "python")
        print("Machine: " + ", ".join(f"{k}={machine[k]}" for k in keys if machine.get(k) is not None))
    for title, rows in tables:
        print_table(title, rows)

    commits = git_info()
    print("\nGit history (informational):")
    if commits:
        span = (commits[-1][0] - commits[0][0]) / 60
        for ts, h, msg in commits:
            print(f"  {h}  {ts}  {msg}")
        print(f"  {len(commits)} commits, span {span:.1f} min "
              "(the final RESULTS commit will be added after this report)")
    else:
        print("  (no git repository found)")

    print("\n" + "=" * 78)
    print(f"OVERALL: {'PASS' if not failures else 'FAIL'}  ({len(failures)} failed checks)")
    print("=" * 78)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
