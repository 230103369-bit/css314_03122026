"""Task 1: calibration + embarrassingly parallel Monte Carlo path integral (weak scaling).

Estimates the Feynman-Kac path integral  E[ exp(-(w^2/2) * int_0^T B_t^2 dt) ]
for standard Brownian motion B. Exact value (Cameron-Martin): 1/sqrt(cosh(w*T)).
Each worker simulates N1 paths; total samples N(p) = p * N1.
"""
import hashlib
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

import labcommon as lc

STEPS = 64
OMEGA = 1.0
HORIZON = 1.0
EXACT = 1.0 / math.sqrt(math.cosh(OMEGA * HORIZON))
TARGET_T1 = 195.0           # centre of the required 180-210 s window
WINDOW = (180.0, 210.0)
TRIALS = 3
BATCH = 4096


def simulate_paths(n_paths, seed_int):
    """Returns (sum f, sum f^2) using batched math.fsum for high-precision accumulation."""
    rng = random.Random(seed_int)
    gauss = rng.gauss
    exp = math.exp
    dt = HORIZON / STEPS
    sdt = math.sqrt(dt)
    coef = 0.5 * OMEGA * OMEGA * dt
    batch_s, batch_s2, sums, sums2 = [], [], [], []
    for _ in range(n_paths):
        x = 0.0
        prev2 = 0.0
        integral = 0.0
        for _k in range(STEPS):
            x += sdt * gauss(0.0, 1.0)
            x2 = x * x
            integral += 0.5 * (prev2 + x2)   # trapezoid rule
            prev2 = x2
        f = exp(-coef * integral)
        batch_s.append(f)
        batch_s2.append(f * f)
        if len(batch_s) == BATCH:
            sums.append(math.fsum(batch_s))
            sums2.append(math.fsum(batch_s2))
            batch_s, batch_s2 = [], []
    sums.append(math.fsum(batch_s))
    sums2.append(math.fsum(batch_s2))
    return math.fsum(sums), math.fsum(sums2)


def mc_worker(wid, n_paths):
    t_start = lc.now_ns()
    r0 = lc.rusage()
    s, s2 = simulate_paths(n_paths, lc.worker_seed_int(wid))
    t_end = lc.now_ns()
    return {"wid": wid, "pid": os.getpid(), "t_start_ns": t_start, "t_end_ns": t_end,
            "rusage": lc.rusage_delta(r0, lc.rusage()), "sum": s, "sumsq": s2, "n": n_paths,
            "seed_sha256": lc.worker_seed_hex(wid)}


def run_trial(p, n1):
    t0 = lc.now_ns()
    parent_r0 = lc.rusage()
    child_r0 = lc.rusage_children()
    with ProcessPoolExecutor(max_workers=p, mp_context=lc.CTX) as ex:
        futs = [ex.submit(mc_worker, wid, n1) for wid in range(p)]
        results = [f.result() for f in futs]
    # --- serial reduction ---
    results.sort(key=lambda r: r["wid"])
    total_n = sum(r["n"] for r in results)
    mean = math.fsum(r["sum"] for r in results) / total_n
    var = math.fsum(r["sumsq"] for r in results) / total_n - mean * mean
    stderr = math.sqrt(max(var, 0.0) / total_n)
    state = f"{total_n}|{mean!r}|{stderr!r}|" + "|".join(
        f"{r['wid']}:{r['sum']!r}:{r['sumsq']!r}" for r in results)
    digest = hashlib.sha256(state.encode()).hexdigest()
    t_end = lc.now_ns()
    ph = lc.phases(t0, [r["t_start_ns"] for r in results], [r["t_end_ns"] for r in results], t_end)
    return ph, results, {"estimate": mean, "stderr": stderr, "exact": EXACT,
                         "abs_error": abs(mean - EXACT), "total_samples": total_n}, digest, \
        lc.rusage_delta(parent_r0, lc.rusage()), lc.rusage_delta(child_r0, lc.rusage_children())


def calibrate(log):
    target = lc.target_seconds(TARGET_T1)
    min_probe = min(6.0, target / 4)
    n = 500
    while True:
        t = time.perf_counter()
        simulate_paths(n, lc.worker_seed_int(0))
        el = time.perf_counter() - t
        log.write({"type": "calibration", "stage": "probe", "n_paths": n, "elapsed_s": el})
        print(f"  probe n={n:>9,} -> {el:6.2f}s", flush=True)
        if el >= min_probe:
            break
        n *= 2
    n1 = max(1, int(n / el * target))
    print(f"  => N1 = {n1:,} paths (target T1 = {target:.1f}s)", flush=True)
    return n1, el


def main():
    log = lc.JsonlLog("task1")
    lc.banner("Task 1: Monte Carlo weak scaling  (calibration + 3 trials x p in {1,2,4,8})")
    log.write({"type": "meta", "machine": lc.machine_info(), "parent_pid": os.getpid(),
               "params": {"steps": STEPS, "omega": OMEGA, "horizon": HORIZON, "trials": TRIALS,
                          "target_T1_s": lc.target_seconds(TARGET_T1), "quick": lc.QUICK}})
    n1, _ = calibrate(log)
    lo, hi = (lc.target_seconds(WINDOW[0]), lc.target_seconds(WINDOW[1]))

    t1_list = []
    for p in lc.P_VALUES:
        trial = 1
        attempts = 0
        while trial <= TRIALS:
            print(f"[task1] p={p} trial={trial}  N(p)={p * n1:,}", flush=True)
            ph, results, est, digest, pr, cr = run_trial(p, n1)
            # Calibration check: first p=1 run must land in the 180-210 s window.
            if p == 1 and trial == 1 and not (lo <= ph["T_p_s"] <= hi) and attempts < 2:
                attempts += 1
                new_n1 = max(1, int(n1 * lc.target_seconds(TARGET_T1) / ph["T_p_s"]))
                log.write({"type": "calibration", "stage": "check_out_of_window",
                           "n_paths": n1, "elapsed_s": ph["T_p_s"], "new_N1": new_n1})
                print(f"  T1={ph['T_p_s']:.1f}s outside window -> recalibrate N1 {n1:,} -> {new_n1:,}")
                n1 = new_n1
                lc.cooldown()
                continue
            if p == 1:
                t1_list.append(ph["T_p_s"])
            t1_ref = sum(t1_list) / len(t1_list)
            m = lc.scaled_metrics(p, ph, t1_ref)
            pids = [r["pid"] for r in results]
            rec = {"type": "trial", "p": p, "trial": trial, "N1": n1, "N_p": p * n1, "W_ratio": p,
                   "parent_pid": os.getpid(), "worker_pids": pids,
                   "unique_worker_pids": len(set(pids)) == p,
                   "T1_in_window": (lo <= ph["T_p_s"] <= hi) if p == 1 else None,
                   **ph, **m, **est, "sha256": digest,
                   "parent_rusage": pr, "children_rusage": cr,
                   "workers": [{k: r[k] for k in ("wid", "pid", "t_start_ns", "t_end_ns",
                                                  "rusage", "seed_sha256")} for r in results]}
            log.write(rec)
            print(f"    Tp={ph['T_p_s']:8.2f}s  setup={ph['T_setup_s']:.3f}  par={ph['T_parallel_s']:.2f}"
                  f"  red={ph['T_reduce_s']:.3f}  alpha={m['alpha_p']:.5f}  E={m['E_weak']:.3f}"
                  f"  S={m['S_scaled']:.3f}  est={est['estimate']:.5f}+-{est['stderr']:.1e}", flush=True)
            trial += 1
            lc.cooldown()
    print(f"\nDone. Log: {log.path}")


if __name__ == "__main__":
    lc.run_main(main, "task1")
