"""Runs all four tasks in order and can be stopped at any moment.

  python3 run_lab.py --deadline 12:55      # auto-scale to finish before 12:55, stop there at the latest
  python3 run_lab.py --minutes 40          # same, relative
  python3 run_lab.py                       # full-length lab (scale 1.0), no deadline

Behaviour:
  * each task's log is committed to git right after that task ends;
  * at the deadline or on Ctrl+C the running task is stopped cleanly, its completed trials are kept
    and committed, verify_gustafson.py writes RESULTS.txt, which is committed and pushed (if 'origin' exists);
  * tasks whose log already exists are skipped, so the runner can be restarted after a crash.
"""
import argparse
import datetime
import os
import signal
import subprocess
import sys
import time

TASKS = [
    ("task1", "task1_mc.py", "Task 1: calibration + Monte Carlo weak scaling telemetry"),
    ("task2", "task2_membw.py", "Task 2: memory bandwidth weak scaling telemetry"),
    ("task3", "task3_serial_dom.py", "Task 3: serial merge bottleneck telemetry"),
    ("task4", "task4_nbody_weak.py", "Task 4: N-body IPC vs SharedMemory telemetry"),
]
FULL_COMPUTE_S = 8400.0   # estimated compute time of all tasks at scale 1.0 on an M2 (no cooldowns)
N_RUNS = 36               # timed runs in total (cooldown is paid after each)
FINALIZE_RESERVE_S = 90.0

stop_requested = False


def on_sigint(_sig, _frm):
    global stop_requested
    if not stop_requested:
        print("\n[run_lab] Ctrl+C received - stopping the current task and submitting...", flush=True)
    stop_requested = True


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True)


def commit(paths, msg):
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        return
    git("add", *paths)
    r = git("commit", "-m", msg)
    out = (r.stdout + r.stderr).strip().splitlines()
    print(f"[git] {'committed' if r.returncode == 0 else 'nothing to commit'}: {msg}"
          + (f"  ({out[0]})" if r.returncode == 0 and out else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", help="HH:MM local time to stop at")
    ap.add_argument("--minutes", type=float, help="stop after this many minutes")
    ap.add_argument("--scale", type=float, help="override automatic scale (1.0 = full lab)")
    ap.add_argument("--cooldown", type=float, default=None, help="pause between runs, seconds")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()

    now = datetime.datetime.now()
    deadline = None
    if args.deadline:
        h, m = map(int, args.deadline.split(":"))
        deadline = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if deadline <= now:
            sys.exit(f"Deadline {args.deadline} is already in the past.")
    elif args.minutes:
        deadline = now + datetime.timedelta(minutes=args.minutes)

    cooldown = args.cooldown if args.cooldown is not None else (5.0 if deadline else 20.0)
    if args.scale is not None:
        scale = args.scale
    elif deadline:
        avail = (deadline - now).total_seconds() - FINALIZE_RESERVE_S - N_RUNS * cooldown
        scale = max(0.02, min(1.0, 0.85 * avail / FULL_COMPUTE_S))
    else:
        scale = 1.0

    est_min = (FULL_COMPUTE_S * scale + N_RUNS * cooldown) / 60
    print("=" * 72)
    print(f"[run_lab] scale = {scale:.3f}  (T1 targets: task1 {195 * scale:.0f}s, task2 {150 * scale:.0f}s, "
          f"task3 {150 * scale:.0f}s, task4 {160 * scale:.0f}s)")
    print(f"[run_lab] cooldown = {cooldown:.0f}s, estimated total = {est_min:.0f} min"
          + (f", hard stop at {deadline:%H:%M:%S}" if deadline else ""))
    print("[run_lab] Ctrl+C at any time -> stop, commit, write RESULTS.txt, push")
    print("=" * 72, flush=True)

    signal.signal(signal.SIGINT, on_sigint)
    env = dict(os.environ, LAB_SCALE=str(scale), LAB_COOLDOWN=str(cooldown))
    env.pop("LAB_QUICK", None)

    for task, script, msg in TASKS:
        log = os.path.join("logs", f"{task}.jsonl")
        if stop_requested or (deadline and datetime.datetime.now() >= deadline):
            break
        if os.path.exists(log):
            print(f"[run_lab] {log} exists - skipping {task}", flush=True)
            continue
        proc = subprocess.Popen([sys.executable, script], env=env, start_new_session=True)
        interrupted = False
        while proc.poll() is None:
            time.sleep(0.5)
            if stop_requested or (deadline and datetime.datetime.now() >= deadline):
                if not stop_requested:
                    print(f"\n[run_lab] deadline {deadline:%H:%M} reached - stopping {task}", flush=True)
                interrupted = True
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                except ProcessLookupError:
                    pass
                break
        if not interrupted and proc.returncode != 0:
            print(f"[run_lab] {script} exited with code {proc.returncode}", flush=True)
            interrupted = True
        commit([log], msg + (" (partial: stopped early)" if interrupted else ""))
        if interrupted:
            break

    print("\n[run_lab] running verify_gustafson.py -> RESULTS.txt", flush=True)
    venv = dict(os.environ)
    venv.pop("LAB_QUICK", None)
    r = subprocess.run([sys.executable, "verify_gustafson.py"], capture_output=True, text=True, env=venv)
    with open("RESULTS.txt", "w") as f:
        f.write(r.stdout + (("\n" + r.stderr) if r.stderr else ""))
    print(r.stdout, r.stderr, flush=True)
    commit(["RESULTS.txt"], "Add verification results (RESULTS.txt)")

    if args.no_push:
        print("[run_lab] --no-push: skipping git push")
    elif git("remote", "get-url", "origin").returncode != 0:
        print("[run_lab] no 'origin' remote - add one and run: git push -u origin main")
    else:
        print("[run_lab] git push ...", flush=True)
        p = git("push", "-u", "origin", "HEAD")
        print((p.stdout + p.stderr).strip() or "pushed")
        print("[run_lab] push " + ("OK" if p.returncode == 0 else "FAILED - run 'git push -u origin main' manually"))


if __name__ == "__main__":
    main()
