"""Task 2: memory-bandwidth / cache contention under weak scaling.

Each worker owns a private array('Q') of M1 64-bit integers (working set >> per-core L2)
and performs 40 read-modify-write sweeps in a pseudo-random-stride order (a full-cycle
permutation, so every element is touched once per pass). Total footprint = p * M1 * 8 B.
There is no algorithmic serial work, so alpha_p ~ 0; any growth of T_p comes from shared
L3/SLC and DRAM bandwidth contention.
"""
import hashlib
import math
import os
import random
import time
from array import array
from concurrent.futures import ProcessPoolExecutor

import labcommon as lc

PASSES = 40
TARGET_T1 = 150.0
TRIALS = 2
MASK = (1 << 64) - 1
MIN_BYTES = 32 * 1024 ** 2       # working set >= 2x L2 (M2 P-cluster L2 = 16 MB)
MEM_FRACTION = 0.45              # cap: p_max * M1 * 8 B <= 45% of physical RAM


def coprime_stride(m, rng):
    s = rng.randrange(m // 3, (2 * m) // 3) | 1
    while math.gcd(s, m) != 1:
        s += 2
    return s


def sweep(a, m, rng):
    stride = coprime_stride(m, rng)
    j = rng.randrange(m)
    k = rng.getrandbits(32)
    for _ in range(m):
        v = a[j]
        a[j] = (((v << 5) | (v >> 59)) ^ (j + k)) & MASK
        j += stride
        if j >= m:
            j -= m


def membw_worker(wid, m, passes):
    t_start = lc.now_ns()
    r0 = lc.rusage()
    rng = random.Random(lc.worker_seed_int(wid))
    a = array("Q", [0]) * m
    t_alloc = lc.now_ns()
    for _ in range(passes):
        sweep(a, m, rng)
    t_sweep = lc.now_ns()
    digest = hashlib.sha256(a).hexdigest()
    t_end = lc.now_ns()
    sweep_s = lc.ns_to_s(t_sweep - t_alloc)
    bytes_touched = m * passes * 8 * 2   # one read + one write per element per pass
    return {"wid": wid, "pid": os.getpid(), "t_start_ns": t_start, "t_end_ns": t_end,
            "alloc_s": lc.ns_to_s(t_alloc - t_start), "sweep_s": sweep_s,
            "hash_s": lc.ns_to_s(t_end - t_sweep), "buffer_bytes": m * 8,
            "effective_GBps": bytes_touched / sweep_s / 1e9,
            "rusage": lc.rusage_delta(r0, lc.rusage()), "sha256": digest}


def run_trial(p, m1):
    t0 = lc.now_ns()
    pr0, cr0 = lc.rusage(), lc.rusage_children()
    with ProcessPoolExecutor(max_workers=p, mp_context=lc.CTX) as ex:
        futs = [ex.submit(membw_worker, wid, m1, PASSES) for wid in range(p)]
        results = [f.result() for f in futs]
    results.sort(key=lambda r: r["wid"])
    h = hashlib.sha256()
    for r in results:
        h.update(bytes.fromhex(r["sha256"]))
    digest = h.hexdigest()
    t_end = lc.now_ns()
    ph = lc.phases(t0, [r["t_start_ns"] for r in results], [r["t_end_ns"] for r in results], t_end)
    return ph, results, digest, lc.rusage_delta(pr0, lc.rusage()), lc.rusage_delta(cr0, lc.rusage_children())


def calibrate(log):
    target = lc.target_seconds(TARGET_T1)
    probe_m = (MIN_BYTES // 8) if not lc.QUICK else (MIN_BYTES // 8) // 8
    rng = random.Random(lc.worker_seed_int(0))
    a = array("Q", [0]) * probe_m
    t = time.perf_counter()
    sweep(a, probe_m, rng)
    el = time.perf_counter() - t
    per_elem = el / probe_m
    log.write({"type": "calibration", "stage": "probe", "M_probe": probe_m, "elapsed_s": el,
               "ns_per_element": per_elem * 1e9})
    m1 = int(target / (PASSES * per_elem))
    floor_m = (MIN_BYTES // 8) if not lc.QUICK else 1
    cap_m = int(MEM_FRACTION * lc.phys_mem_bytes() / (max(lc.P_VALUES) * 8))
    capped = m1 > cap_m
    m1 = max(floor_m, min(m1, cap_m))
    log.write({"type": "calibration", "stage": "result", "M1": m1, "M1_bytes": m1 * 8,
               "capped_by_ram": capped, "target_T1_s": target})
    print(f"  probe: {per_elem * 1e9:.1f} ns/element  =>  M1 = {m1:,} elements "
          f"({m1 * 8 / 2 ** 20:.0f} MiB/worker, {m1 * 8 * 8 / 2 ** 30:.2f} GiB at p=8)"
          + ("  [capped by RAM]" if capped else ""), flush=True)
    del a
    return m1


def main():
    log = lc.JsonlLog("task2")
    lc.banner("Task 2: memory-bandwidth weak scaling  (2 trials x p in {1,2,4,8})")
    log.write({"type": "meta", "machine": lc.machine_info(), "parent_pid": os.getpid(),
               "params": {"passes": PASSES, "trials": TRIALS, "dtype": "Q",
                          "target_T1_s": lc.target_seconds(TARGET_T1), "quick": lc.QUICK}})
    m1 = calibrate(log)
    t1_list = []
    for p in lc.P_VALUES:
        for trial in range(1, TRIALS + 1):
            print(f"[task2] p={p} trial={trial}  footprint={p * m1 * 8 / 2 ** 30:.2f} GiB", flush=True)
            ph, results, digest, pr, cr = run_trial(p, m1)
            if p == 1:
                t1_list.append(ph["T_p_s"])
            m = lc.scaled_metrics(p, ph, sum(t1_list) / len(t1_list))
            pids = [r["pid"] for r in results]
            agg_bw = sum(r["effective_GBps"] for r in results)
            rec = {"type": "trial", "p": p, "trial": trial, "M1": m1, "M_total": p * m1,
                   "footprint_bytes": p * m1 * 8, "W_ratio": p, "passes": PASSES,
                   "parent_pid": os.getpid(), "worker_pids": pids,
                   "unique_worker_pids": len(set(pids)) == p,
                   **ph, **m, "aggregate_effective_GBps": agg_bw,
                   "peak_worker_rss_bytes": max(r["rusage"]["maxrss_bytes"] for r in results),
                   "sha256": digest, "parent_rusage": pr, "children_rusage": cr,
                   "workers": results}
            log.write(rec)
            print(f"    Tp={ph['T_p_s']:8.2f}s  alpha={m['alpha_p']:.5f}  E={m['E_weak']:.3f}"
                  f"  S={m['S_scaled']:.3f}  aggBW={agg_bw:.3f} GB/s"
                  f"  peakRSS={rec['peak_worker_rss_bytes'] / 2 ** 20:.0f} MiB", flush=True)
            lc.cooldown()
    print(f"\nDone. Log: {log.path}")


if __name__ == "__main__":
    lc.run_main(main, "task2")
