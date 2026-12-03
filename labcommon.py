"""Shared telemetry helpers for the Gustafson weak-scaling lab (Python stdlib only).

Environment variables:
  LAB_QUICK=1      smoke-test mode: all calibration targets /60, logs go to logs_quick/
  LAB_SCALE=x      scale all calibration targets by x (default 1.0 = full-length lab)
  LAB_COOLDOWN=s   pause between timed runs (default 20 s) to limit thermal throttling
"""
import getpass
import hashlib
import json
import multiprocessing as mp
import os
import platform
import resource
import subprocess
import sys
import time

QUICK = os.environ.get("LAB_QUICK") == "1"
LOG_DIR = "logs_quick" if QUICK else "logs"
P_VALUES = (1, 2, 4, 8)
COOLDOWN_S = float(os.environ.get("LAB_COOLDOWN", "1" if QUICK else "20"))
QUICK_DIV = 60.0
SCALE = (1.0 / QUICK_DIV) if QUICK else float(os.environ.get("LAB_SCALE", "1.0"))

# macOS uses 'spawn' by default; force it everywhere so runs are comparable.
CTX = mp.get_context("spawn")

# ru_maxrss: bytes on macOS, kilobytes on Linux.
_MAXRSS_SCALE = 1 if sys.platform == "darwin" else 1024


def target_seconds(full_seconds):
    return float(full_seconds) * SCALE


def now_ns():
    return time.perf_counter_ns()


def ns_to_s(ns):
    return ns / 1e9


def login_name():
    try:
        return os.getlogin()
    except OSError:
        return getpass.getuser()


def worker_seed_hex(worker_id):
    s = f"{os.uname().nodename}:{login_name()}:{worker_id}"
    return hashlib.sha256(s.encode()).hexdigest()


def worker_seed_int(worker_id):
    return int(worker_seed_hex(worker_id), 16)


def rusage(who=resource.RUSAGE_SELF):
    r = resource.getrusage(who)
    return {
        "utime_s": r.ru_utime,
        "stime_s": r.ru_stime,
        "maxrss_bytes": r.ru_maxrss * _MAXRSS_SCALE,
        "nvcsw": r.ru_nvcsw,
        "nivcsw": r.ru_nivcsw,
    }


def rusage_children():
    return rusage(resource.RUSAGE_CHILDREN)


def rusage_delta(before, after):
    d = {k: after[k] - before[k] for k in ("utime_s", "stime_s", "nvcsw", "nivcsw")}
    d["maxrss_bytes"] = after["maxrss_bytes"]  # peak, not a delta
    return d


def _sysctl(name):
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True,
                             text=True, timeout=5).stdout.strip()
        return out or None
    except Exception:
        return None


def phys_mem_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        v = _sysctl("hw.memsize")
        return int(v) if v else 8 * 1024 ** 3


def machine_info():
    info = {
        "nodename": os.uname().nodename,
        "login": login_name(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "phys_mem_bytes": phys_mem_bytes(),
        "start_method": "spawn",
    }
    if sys.platform == "darwin":
        for k in ("machdep.cpu.brand_string", "hw.perflevel0.physicalcpu",
                  "hw.perflevel1.physicalcpu", "hw.perflevel0.l2cachesize",
                  "hw.perflevel1.l2cachesize", "hw.memsize"):
            info[k] = _sysctl(k)
    return info


class JsonlLog:
    """Append-only JSONL log; refuses to mix with an existing log."""

    def __init__(self, task):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.path = os.path.join(LOG_DIR, f"{task}.jsonl")
        if os.path.exists(self.path) and os.path.getsize(self.path) > 0:
            sys.exit(f"[!] {self.path} already exists. Move or delete it before re-running "
                     f"(e.g. mv {self.path} {self.path}.old).")
        self.task = task

    def write(self, rec):
        rec.setdefault("task", self.task)
        if rec.get("type") == "meta":
            rec.setdefault("lab_scale", SCALE)
        rec.setdefault("ts_unix", time.time())
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())


def phases(t0_ns, worker_starts, worker_ends, t_end_ns):
    """Non-overlapping phases: setup = t0 -> first worker starts computing,
    parallel = first start -> last worker ends, reduce = last end -> t_end."""
    first = min(worker_starts)
    last = max(worker_ends)
    return {
        "T_setup_s": ns_to_s(first - t0_ns),
        "T_parallel_s": ns_to_s(last - first),
        "T_reduce_s": ns_to_s(t_end_ns - last),
        "T_p_s": ns_to_s(t_end_ns - t0_ns),
        "worker_start_skew_s": ns_to_s(max(worker_starts) - first),
    }


def scaled_metrics(p, ph, t1_ref):
    tp = ph["T_p_s"]
    alpha = (ph["T_setup_s"] + ph["T_reduce_s"]) / tp
    return {
        "alpha_p": alpha,
        "alpha_reduce_only": ph["T_reduce_s"] / tp,
        "E_weak": (t1_ref / tp) if t1_ref else None,
        "S_scaled": p - alpha * (p - 1),
        "T1_ref_s": t1_ref,
    }


def cooldown():
    if COOLDOWN_S > 0:
        print(f"    ... cooldown {COOLDOWN_S:.0f}s", flush=True)
        time.sleep(COOLDOWN_S)


def banner(text):
    print("=" * 72 + f"\n{text}\n" + "=" * 72, flush=True)


def run_main(main, task):
    """Run a task; on Ctrl+C / SIGINT leave a clean 'interrupted' record so the log stays valid."""
    try:
        main()
    except KeyboardInterrupt:
        path = os.path.join(LOG_DIR, f"{task}.jsonl")
        if os.path.exists(path):
            with open(path, "a") as f:
                f.write(json.dumps({"type": "interrupted", "task": task, "ts_unix": time.time()}) + "\n")
        print(f"\n[{task}] interrupted - completed trials are kept in {path}", flush=True)
        sys.exit(130)
