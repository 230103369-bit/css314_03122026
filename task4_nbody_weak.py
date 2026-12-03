"""Task 4: iso-work N-body weak scaling, N(p) = round(sqrt(p) * N1).

All-pairs softened gravity, O(N^2) per step -> total work p*N1^2, i.e. N1^2 per worker.
Rows i are split evenly across p workers. Two state-exchange mechanisms:
  (a) IPC: Pool.map pickles the full coordinate array to every worker at every timestep;
      the parent integrates.
  (b) SHM: positions/velocities live in multiprocessing.shared_memory.SharedMemory;
      workers read the snapshot, compute their rows, synchronize with Barrier(p),
      integrate their own rows in place, and synchronize again.
Both use identical float operations in identical order, so final SHA-256 hashes must match.
"""
import hashlib
import math
import os
import random
import time
from array import array
from multiprocessing.shared_memory import SharedMemory

import labcommon as lc

STEPS = 25
TARGET_T1 = 160.0
DT = 1e-3
EPS2 = 1e-2


# ---------------------------------------------------------------- physics kernel
def accel_rows(pos, n, lo, hi):
    """Accelerations for particles lo..hi-1 (flat list [ax,ay,az,...]); unit total mass."""
    xs = pos[0::3]
    ys = pos[1::3]
    zs = pos[2::3]
    m = 1.0 / n
    sqrt = math.sqrt
    out = []
    for i in range(lo, hi):
        xi = xs[i]
        yi = ys[i]
        zi = zs[i]
        ax = ay = az = 0.0
        for xj, yj, zj in zip(xs, ys, zs):
            dx = xj - xi
            dy = yj - yi
            dz = zj - zi
            r2 = dx * dx + dy * dy + dz * dz + EPS2
            inv = 1.0 / (r2 * sqrt(r2))
            ax += dx * inv
            ay += dy * inv
            az += dz * inv
        out.append(ax * m)
        out.append(ay * m)
        out.append(az * m)
    return out


def initial_state(n):
    rng = random.Random(lc.worker_seed_int(0) ^ n)
    pos = [rng.uniform(-1.0, 1.0) for _ in range(3 * n)]
    vel = [0.0] * (3 * n)
    return pos, vel


def row_range(wid, p, n):
    return wid * n // p, (wid + 1) * n // p


def state_digest(pos_bytes, vel_bytes):
    return hashlib.sha256(pos_bytes + vel_bytes).hexdigest()


# ---------------------------------------------------------------- (a) IPC via Pool.map
def ipc_task(args):
    pos, n, lo, hi = args
    t = lc.now_ns()
    acc = accel_rows(pos, n, lo, hi)
    return os.getpid(), t, lc.now_ns(), acc, lc.rusage()


def _pid(_):
    return os.getpid()


def run_ipc(p, n):
    t0 = lc.now_ns()
    pr0, cr0 = lc.rusage(), lc.rusage_children()
    pos, vel = initial_state(n)
    pool = lc.CTX.Pool(processes=p)
    pool.map(_pid, range(p), chunksize=1)          # force all workers to spawn (setup)
    ranges = [row_range(w, p, n) for w in range(p)]
    t_par0 = lc.now_ns()
    step_log = []
    last_rusage = {}
    for _ in range(STEPS):
        ts = lc.now_ns()
        res = pool.map(ipc_task, [(pos, n, lo, hi) for lo, hi in ranges], chunksize=1)
        tm = lc.now_ns()
        max_compute = max(r[2] - r[1] for r in res)
        for r in res:
            last_rusage[r[0]] = r[4]
        acc = []
        for r in res:
            acc.extend(r[3])
        for k in range(3 * n):                      # kick-drift (same ops as SHM path)
            vel[k] += acc[k] * DT
            pos[k] = pos[k] + vel[k] * DT
        te = lc.now_ns()
        step_log.append({"map_s": lc.ns_to_s(tm - ts), "max_compute_s": lc.ns_to_s(max_compute),
                         "ipc_overhead_s": lc.ns_to_s(tm - ts - max_compute),
                         "parent_update_s": lc.ns_to_s(te - tm),
                         "worker_pids": [r[0] for r in res]})
    t_par1 = lc.now_ns()
    digest = state_digest(array("d", pos).tobytes(), array("d", vel).tobytes())
    pool.close()
    pool.join()
    t_end = lc.now_ns()
    ph = {"T_setup_s": lc.ns_to_s(t_par0 - t0), "T_parallel_s": lc.ns_to_s(t_par1 - t_par0),
          "T_reduce_s": lc.ns_to_s(t_end - t_par1), "T_p_s": lc.ns_to_s(t_end - t0)}
    pids = sorted({pid for s in step_log for pid in s["worker_pids"]})
    comm = sum(s["ipc_overhead_s"] for s in step_log)
    extra = {"comm_overhead_s": comm, "comm_fraction": comm / ph["T_p_s"],
             "parent_update_total_s": sum(s["parent_update_s"] for s in step_log),
             "steps": step_log,
             "workers": [{"pid": pid, "rusage": last_rusage.get(pid)} for pid in pids]}
    return ph, pids, digest, extra, lc.rusage_delta(pr0, lc.rusage()), lc.rusage_delta(cr0, lc.rusage_children())


# ---------------------------------------------------------------- (b) SharedMemory + Barrier
def _attach(name):
    try:
        return SharedMemory(name=name, track=False)     # Python >= 3.13
    except TypeError:
        return SharedMemory(name=name)


def shm_worker(wid, p, n, pos_name, vel_name, barrier, q):
    t_start = lc.now_ns()
    r0 = lc.rusage()
    pshm, vshm = _attach(pos_name), _attach(vel_name)
    nbytes = 8 * 3 * n
    # macOS rounds SharedMemory up to the page size (16 KiB on Apple Silicon):
    # take exactly 3*n doubles, never the padded tail.
    pmv, vmv = pshm.buf[:nbytes], vshm.buf[:nbytes]
    P = pmv.cast("d")
    V = vmv.cast("d")
    lo, hi = row_range(wid, p, n)
    a, b = 3 * lo, 3 * hi
    vloc = V[a:b].tolist()
    barrier.wait()                                     # everyone attached
    t_go = lc.now_ns()
    compute_ns = wait_ns = 0
    for _ in range(STEPS):
        snap = P.tolist()                              # read broadcast state
        tc = lc.now_ns()
        acc = accel_rows(snap, n, lo, hi)
        tw = lc.now_ns()
        compute_ns += tw - tc
        barrier.wait()                                 # all reads done before any write
        wait_ns += lc.now_ns() - tw
        for k in range(b - a):
            vloc[k] += acc[k] * DT
            P[a + k] = snap[a + k] + vloc[k] * DT
        tw = lc.now_ns()
        barrier.wait()                                 # all writes visible before next read
        wait_ns += lc.now_ns() - tw
    V[a:b] = array("d", vloc)
    t_end = lc.now_ns()
    P.release(); V.release(); pmv.release(); vmv.release()
    pshm.close()
    vshm.close()
    q.put({"wid": wid, "pid": os.getpid(), "t_start_ns": t_start, "t_go_ns": t_go, "t_end_ns": t_end,
           "compute_s": lc.ns_to_s(compute_ns), "barrier_wait_s": lc.ns_to_s(wait_ns),
           "rusage": lc.rusage_delta(r0, lc.rusage())})


def run_shm(p, n):
    t0 = lc.now_ns()
    pr0, cr0 = lc.rusage(), lc.rusage_children()
    pos, vel = initial_state(n)
    nbytes = 8 * 3 * n
    pad = int(os.environ.get("LAB_SHM_PAD", "0"))   # test hook: emulate page rounding
    pshm = SharedMemory(create=True, size=nbytes + pad)
    vshm = SharedMemory(create=True, size=nbytes + pad)
    pshm.buf[:nbytes] = array("d", pos).tobytes()
    vshm.buf[:nbytes] = array("d", vel).tobytes()
    barrier = lc.CTX.Barrier(p)
    q = lc.CTX.Queue()
    procs = [lc.CTX.Process(target=shm_worker, args=(w, p, n, pshm.name, vshm.name, barrier, q))
             for w in range(p)]
    for pr in procs:
        pr.start()
    workers = [q.get() for _ in range(p)]
    for pr in procs:
        pr.join()
    t_joined = lc.now_ns()
    digest = state_digest(bytes(pshm.buf[:nbytes]), bytes(vshm.buf[:nbytes]))
    pshm.close(); pshm.unlink()
    vshm.close(); vshm.unlink()
    t_end = lc.now_ns()
    workers.sort(key=lambda w: w["wid"])
    first_go = min(w["t_go_ns"] for w in workers)
    last_end = max(w["t_end_ns"] for w in workers)
    ph = {"T_setup_s": lc.ns_to_s(first_go - t0), "T_parallel_s": lc.ns_to_s(last_end - first_go),
          "T_reduce_s": lc.ns_to_s(t_end - last_end), "T_p_s": lc.ns_to_s(t_end - t0)}
    wait = max(w["barrier_wait_s"] for w in workers)
    extra = {"comm_overhead_s": wait, "comm_fraction": wait / ph["T_p_s"],
             "join_and_hash_s": lc.ns_to_s(t_end - t_joined), "workers": workers}
    return ph, [w["pid"] for w in workers], digest, extra, \
        lc.rusage_delta(pr0, lc.rusage()), lc.rusage_delta(cr0, lc.rusage_children())


# ---------------------------------------------------------------- driver
def calibrate(log):
    target = lc.target_seconds(TARGET_T1)
    n = 100
    while True:
        pos, _ = initial_state(n)
        t = time.perf_counter()
        accel_rows(pos, n, 0, n)
        el = time.perf_counter() - t
        log.write({"type": "calibration", "stage": "probe", "N": n, "pairs": n * n, "elapsed_s": el})
        if el >= min(3.0, target / STEPS):
            break
        n = int(n * 1.6)
    pair_rate = n * n / el
    n1 = int(round(math.sqrt(target / STEPS * pair_rate)))
    log.write({"type": "calibration", "stage": "result", "N1": n1, "pair_rate_per_s": pair_rate,
               "target_T1_s": target})
    print(f"  probe: {pair_rate / 1e6:.2f} M pairs/s  =>  N1 = {n1:,} particles", flush=True)
    return n1


def main():
    log = lc.JsonlLog("task4")
    lc.banner("Task 4: N-body weak scaling, IPC (Pool.map) vs SharedMemory+Barrier")
    log.write({"type": "meta", "machine": lc.machine_info(), "parent_pid": os.getpid(),
               "params": {"steps": STEPS, "dt": DT, "eps2": EPS2,
                          "target_T1_s": lc.target_seconds(TARGET_T1), "quick": lc.QUICK}})
    n1 = calibrate(log)
    t1 = {}
    for p in lc.P_VALUES:
        n = int(round(math.sqrt(p) * n1))
        hashes = {}
        for mode, fn in (("ipc", run_ipc), ("shm", run_shm)):
            print(f"[task4] p={p} mode={mode}  N={n:,}", flush=True)
            ph, pids, digest, extra, pr, cr = fn(p, n)
            hashes[mode] = digest
            if p == 1:
                t1[mode] = ph["T_p_s"]
            m = lc.scaled_metrics(p, ph, t1[mode])
            rec = {"type": "trial", "mode": mode, "p": p, "trial": 1, "N1": n1, "N_p": n,
                   "W_ratio": (n / n1) ** 2, "steps": STEPS,
                   "parent_pid": os.getpid(), "worker_pids": pids,
                   "unique_worker_pids": len(set(pids)) == p,
                   **ph, **m, "sha256": digest, "parent_rusage": pr, "children_rusage": cr, **extra}
            log.write(rec)
            print(f"    Tp={ph['T_p_s']:8.2f}s  alpha={m['alpha_p']:.4f}  E={m['E_weak']:.3f}"
                  f"  S={m['S_scaled']:.3f}  comm={extra['comm_overhead_s']:.2f}s"
                  f"  sha={digest[:12]}", flush=True)
            lc.cooldown()
        match = hashes["ipc"] == hashes["shm"]
        log.write({"type": "hash_check", "p": p, "N_p": n, "ipc": hashes["ipc"],
                   "shm": hashes["shm"], "match": match})
        print(f"  hash IPC == SHM: {'OK' if match else 'MISMATCH!'}", flush=True)
    print(f"\nDone. Log: {log.path}")


if __name__ == "__main__":
    lc.run_main(main, "task4")
