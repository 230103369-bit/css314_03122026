"""Task 3: parallel extraction + centralized serial aggregation (expanding alpha_p).

Parallel phase: each worker hashes nonces with SHA-256 and keeps K1 candidate tuples whose
digest has d[0]==0 and d[1]<64 (acceptance 1/1024). A candidate is
(key24, tail64, worker_id, nonce), where key24 is the next 24 bits of the digest.

Serial phase (parent only): collect all p*K1 candidates, deduplicate, cross-correlate
24-bit key collisions (within- vs cross-worker), deterministic merge-sort (Timsort),
then SHA-256 the sorted state. This work grows with p (sort is O(pK log pK)),
so alpha_p = (T_setup + T_reduce) / T_p increases with p.
"""
import gc
import hashlib
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import labcommon as lc

TARGET_T1 = 150.0
TRIALS = 2
BYTES_PER_CAND_PARENT = 450       # rough parent-side memory cost per candidate
MEM_FRACTION = 0.40


def gen_candidates(wid, k):
    base = hashlib.sha256(lc.worker_seed_hex(wid).encode())
    out = []
    append = out.append
    nonce = 0
    while len(out) < k:
        h = base.copy()
        h.update(nonce.to_bytes(8, "little"))
        d = h.digest()
        if d[0] == 0 and d[1] < 64:
            append((int.from_bytes(d[2:5], "big"), int.from_bytes(d[5:13], "big"), wid, nonce))
        nonce += 1
    return out, nonce


def extract_worker(wid, k):
    t_start = lc.now_ns()
    r0 = lc.rusage()
    cands, attempts = gen_candidates(wid, k)
    t_end = lc.now_ns()
    return {"wid": wid, "pid": os.getpid(), "t_start_ns": t_start, "t_end_ns": t_end,
            "attempts": attempts, "rusage": lc.rusage_delta(r0, lc.rusage()), "cands": cands}


def serial_reduce(results):
    sub = {}
    t = time.perf_counter()
    allc = []
    for r in sorted(results, key=lambda r: r["wid"]):
        allc.extend(r.pop("cands"))
    sub["concat_s"] = time.perf_counter() - t

    t = time.perf_counter()
    seen = set()
    uniq = []
    for c in allc:
        key = (c[0] << 64) | c[1]
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    duplicates = len(allc) - len(uniq)
    del seen, allc
    sub["dedup_s"] = time.perf_counter() - t

    t = time.perf_counter()
    per_key = Counter(c[0] for c in uniq)
    per_key_worker = Counter((c[0] << 8) | c[2] for c in uniq)
    pairs = sum(n * (n - 1) // 2 for n in per_key.values() if n > 1)
    same = sum(n * (n - 1) // 2 for n in per_key_worker.values() if n > 1)
    colliding_keys = sum(1 for n in per_key.values() if n > 1)
    del per_key, per_key_worker
    sub["correlate_s"] = time.perf_counter() - t

    t = time.perf_counter()
    uniq.sort()
    sub["sort_s"] = time.perf_counter() - t

    t = time.perf_counter()
    h = hashlib.sha256()
    for key, tail, wid, nonce in uniq:
        h.update(key.to_bytes(3, "big") + tail.to_bytes(8, "big")
                 + wid.to_bytes(1, "big") + nonce.to_bytes(8, "big"))
    sub["hash_s"] = time.perf_counter() - t
    stats = {"total_candidates": len(uniq) + duplicates, "duplicates": duplicates,
             "collision_pairs": pairs, "cross_worker_pairs": pairs - same,
             "within_worker_pairs": same, "colliding_keys": colliding_keys}
    return h.hexdigest(), stats, sub


def run_trial(p, k1):
    t0 = lc.now_ns()
    pr0, cr0 = lc.rusage(), lc.rusage_children()
    with ProcessPoolExecutor(max_workers=p, mp_context=lc.CTX) as ex:
        futs = [ex.submit(extract_worker, wid, k1) for wid in range(p)]
        results = [f.result() for f in futs]
    starts = [r["t_start_ns"] for r in results]
    ends = [r["t_end_ns"] for r in results]
    t_collected = lc.now_ns()
    digest, stats, sub = serial_reduce(results)
    t_end = lc.now_ns()
    sub["collect_and_shutdown_s"] = lc.ns_to_s(t_collected - max(ends))
    ph = lc.phases(t0, starts, ends, t_end)
    pr = lc.rusage_delta(pr0, lc.rusage())
    cr = lc.rusage_delta(cr0, lc.rusage_children())
    gc.collect()
    return ph, results, digest, stats, sub, pr, cr


def calibrate(log):
    target = lc.target_seconds(TARGET_T1)
    k = 200
    while True:
        t = time.perf_counter()
        _, attempts = gen_candidates(0, k)
        el = time.perf_counter() - t
        log.write({"type": "calibration", "stage": "probe", "K": k, "attempts": attempts, "elapsed_s": el})
        if el >= min(6.0, target / 4):
            break
        k *= 2
    k1 = int(k / el * target)
    cap = int(MEM_FRACTION * lc.phys_mem_bytes() / (max(lc.P_VALUES) * BYTES_PER_CAND_PARENT))
    capped = k1 > cap
    k1 = min(k1, cap)
    log.write({"type": "calibration", "stage": "result", "K1": k1, "capped_by_ram": capped,
               "target_T1_s": target})
    print(f"  probe K={k:,} -> {el:.2f}s  =>  K1 = {k1:,} candidates/worker"
          + ("  [capped by RAM]" if capped else ""), flush=True)
    return k1


def main():
    log = lc.JsonlLog("task3")
    lc.banner("Task 3: parallel extraction + serial merge  (2 trials x p in {1,2,4,8})")
    log.write({"type": "meta", "machine": lc.machine_info(), "parent_pid": os.getpid(),
               "params": {"accept": "d[0]==0 and d[1]<64", "key_bits": 24, "trials": TRIALS,
                          "target_T1_s": lc.target_seconds(TARGET_T1), "quick": lc.QUICK}})
    k1 = calibrate(log)
    t1_list = []
    for p in lc.P_VALUES:
        for trial in range(1, TRIALS + 1):
            print(f"[task3] p={p} trial={trial}  candidates={p * k1:,}", flush=True)
            ph, results, digest, stats, sub, pr, cr = run_trial(p, k1)
            if p == 1:
                t1_list.append(ph["T_p_s"])
            m = lc.scaled_metrics(p, ph, sum(t1_list) / len(t1_list))
            pids = [r["pid"] for r in results]
            rec = {"type": "trial", "p": p, "trial": trial, "K1": k1, "K_total": p * k1, "W_ratio": p,
                   "parent_pid": os.getpid(), "worker_pids": pids,
                   "unique_worker_pids": len(set(pids)) == p,
                   **ph, **m, "reduce_breakdown_s": sub, **stats, "sha256": digest,
                   "parent_rusage": pr, "children_rusage": cr,
                   "workers": results}
            log.write(rec)
            print(f"    Tp={ph['T_p_s']:8.2f}s  par={ph['T_parallel_s']:.2f}  red={ph['T_reduce_s']:.2f}"
                  f"  alpha={m['alpha_p']:.4f}  E={m['E_weak']:.3f}  S={m['S_scaled']:.3f}"
                  f"  pairs={stats['collision_pairs']:,}", flush=True)
            del results
            lc.cooldown()
    print(f"\nDone. Log: {log.path}")


if __name__ == "__main__":
    lc.run_main(main, "task3")
