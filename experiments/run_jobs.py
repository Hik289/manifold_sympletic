"""Run the commands of a job list with at most P processes at a time.

Each line is "<output json> <command ...>". A job is skipped when its output file already exists, so an
interrupted list can simply be started again.
usage: python run_jobs.py jobs_chains_exact.txt 8
"""
import os
import shlex
import subprocess
import sys
import time

jobs_file, P = sys.argv[1], int(sys.argv[2])
os.makedirs("../logs", exist_ok=True)
jobs = []
for line in open(jobs_file):
    line = line.strip()
    if line and not line.startswith("#"):
        out, cmd = line.split(" ", 1)
        jobs.append((out, cmd))

running, i = [], 0
while i < len(jobs) or running:
    running = [(p, o) for p, o in running if p.poll() is None]
    while len(running) < P and i < len(jobs):
        out, cmd = jobs[i]
        i += 1
        if os.path.exists(out):
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        log = open(os.path.join("../logs", os.path.basename(out).replace(".json", ".log")), "w")
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        running.append((subprocess.Popen(shlex.split(cmd), stdout=log, stderr=subprocess.STDOUT, env=env), out))
    time.sleep(2)
print("all jobs finished", flush=True)
