"""Run the commands of a job list with at most WORKERS processes at a time (one CPU thread each).

Each line is "<output json> <command ...>". A job is skipped when its output file already exists, so an
interrupted list can simply be started again. A job that trains several step sizes in lockstep and fails (for
instance when one diverging step size makes a covariance singular) is run again with one step size per process.
usage: python run_jobs.py jobs_chains_exact.txt [WORKERS] [--logs ../logs]
"""
import argparse
import os
import shlex
import subprocess
import sys
import time


def split(job):
    """One job per step size of a job with '--lrs a,b,...'; the output files are named <prefix>__<lr>.json."""
    out, cmd = job
    toks = shlex.split(cmd)
    if "--lrs" not in toks:
        return []
    i = toks.index("--lrs") + 1
    lrs = toks[i].split(",")
    if len(lrs) < 2:
        return []
    prefix = out.rsplit("__", 1)[0]
    return [(f"{prefix}__{lr}.json", shlex.join(toks[:i] + [lr] + toks[i + 1:])) for lr in lrs]


def main():
    ap = argparse.ArgumentParser(description="Run the commands of a job list in parallel.")
    ap.add_argument("jobs", help="job list written by make_jobs.py")
    ap.add_argument("workers", nargs="?", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--logs", default="../logs", help="folder of the log files (one per job)")
    a = ap.parse_args()
    if a.workers < 1:
        ap.error("WORKERS must be at least 1")
    os.makedirs(a.logs, exist_ok=True)
    queue = []
    for line in open(a.jobs):
        line = line.strip()
        if line and not line.startswith("#"):
            out, cmd = line.split(" ", 1)
            queue.append((out, cmd))
    # one thread per process; the repository root on the path, so that symplecticadam imports without installation
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")])))
    running, failed, done = [], [], 0
    while queue or running:
        still = []
        for p, job, log in running:
            if p.poll() is None:
                still.append((p, job, log))
                continue
            log.close()
            if p.returncode == 0 and os.path.exists(job[0]):
                done += 1
            elif split(job):
                print(f"retrying with one step size per process: {job[0]}", flush=True)
                queue = split(job) + queue
            else:
                failed.append(job)
                print(f"FAILED (exit {p.returncode}): {job[1]}", flush=True)
        running = still
        while len(running) < a.workers and queue:
            out, cmd = queue.pop(0)
            if os.path.exists(out):
                continue
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            log = open(os.path.join(a.logs, os.path.basename(out).replace(".json", ".log")), "w")
            p = subprocess.Popen(shlex.split(cmd), stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((p, (out, cmd), log))
        time.sleep(0.5)
    print(f"all jobs finished: {done} ran, {len(failed)} failed (logs in {a.logs})", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
