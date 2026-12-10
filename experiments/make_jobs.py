"""Write the job list of one experiment family (one line per job: <first output file> <command>).

usage: python make_jobs.py FAMILY [--noise 0|0.01] [--grid paper|base] [--epochs N] [--data DIR]
                                  [--device cpu|cuda] [--quick] [--out FILE]
FAMILY
    chains            mass-spring chains (run_teacher_batched.py), exact data or --noise 0.01
    coordinates       the balanced chain in squeezed canonical coordinates (run_teacher_batched.py)
    sympnet_lattices  SympNets on nonlinear lattices in squeezed coordinates (run_sympnet_squeezed.py)
    sympnet_classic   SympNets on five classical systems in squeezed coordinates (run_sympnet_squeezed.py)
--grid paper (default) repeats exactly the settings, methods and step sizes of the run records in ../results: the
    base grid of each method, extended by one decade (two step sizes) at a time while the selected step size lay on an
    edge of the grid (the runs on noisy squeezed coordinates used the step sizes 0.01, 0.1, 1, 3 for RSGD).
--grid base uses the base grids only (step sizes 10^k and 3x10^k in the ranges of BASE).
--quick writes a tiny smoke-test version (one setting, three methods, two step sizes, two epochs) to ../runs/smoke
    (SympNet datasets from make_data.py --quick in ../runs/smoke/datasets).
Each job trains one method on one setting for all step sizes of its grid (batched over step sizes); the outputs
go to ../runs/<family>. Run the list with run_jobs.py. The SympNet families need the datasets of make_data.py.
"""
import argparse
import collections
import gzip
import json
import math
import os
import shlex
import sys

PY = shlex.quote(sys.executable)
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")

MAIN = ["adam", "penalty", "cayley", "expo", "tri", "rsgd_e", "rsgd_l", "lieadam", "ours"]
ABLATIONS = ["ours_noprec", "ours_scalar", "ours_geo", "ours_cayley", "ours_nomom", "ours_elem"]
SYMPNET_METHODS = ["adam", "cayley", "expo", "tri", "lieadam", "rsgd_e", "ours_noprec", "ours"]

CHAINS = ["chain8_m1_t0.1", "chain8_m1_t0.45", "chain8_m1e2_t0.1", "chain8_m1e2_t0.45",
          "chain8_m1e4_t0.1", "chain8_m1e4_t0.45", "chain16_m1e2_t0.2"]
ABLATION_SETTINGS = ["chain8_m1e2_t0.45", "chain8_m1e4_t0.1", "chain16_m1e2_t0.2"]
COORDINATES = [f"chain8_m1_t0.2_s{s}" for s in ["0", "0.5", "1", "1.5", "2", "2.5", "3"]]
LATTICES = ["fput_alpha_m1e3", "toda_m1e3", "klein_gordon_m1e3"]
LATTICE_SQUEEZES = [0, 1, 2, 3]
CLASSIC = ["pendulum", "double_pendulum", "henon_heiles", "three_body", "fput"]
CLASSIC_SQUEEZES = [0, 2, 3]
# setting (and squeeze) of the --quick smoke test
QUICK = {"chains": ("chain8_m1e4_t0.1", 0), "coordinates": ("chain8_m1_t0.2_s2", 0),
         "sympnet_lattices": ("toda_m1e3", 2), "sympnet_classic": ("pendulum", 2)}

# base grids of step sizes (lowest, highest) per task and method
ADAMLIKE = ["adam", "penalty", "cayley", "expo", "tri", "lieadam", "ours"] + ABLATIONS
BASE = {
    "chains": {**{m: (1e-4, 0.03) for m in ADAMLIKE}, "rsgd_e": (1e-3, 3.0), "rsgd_l": (1e-3, 3.0)},
    "coordinates": {**{m: (1e-4, 3e-3) for m in ADAMLIKE}, "ours": (1e-3, 0.03), "rsgd_e": (0.01, 3.0),
                    "rsgd_l": (0.01, 3.0)},
    "sympnet": {**{m: (1e-5, 0.01) for m in ADAMLIKE}, "rsgd_e": (1e-3, 3.0)},
}


def decades(lo, hi):
    """The step sizes 10^k and 3x10^k between lo and hi."""
    out = []
    for k in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1):
        for c in (1, 3):
            v = float(f"{c}e{k}")
            if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9):
                out.append(v)
    return out


def base_grid(family):
    """{(setting, squeeze or None, method): [step sizes]} of the base grids."""
    if family == "chains":
        return {(s, None, m): decades(*BASE["chains"][m])
                for s in CHAINS for m in MAIN + (ABLATIONS if s in ABLATION_SETTINGS else [])}
    if family == "coordinates":
        return {(s, None, m): decades(*BASE["coordinates"][m]) for s in COORDINATES for m in MAIN}
    systems, squeezes = (LATTICES, LATTICE_SQUEEZES) if family == "sympnet_lattices" else (CLASSIC, CLASSIC_SQUEEZES)
    return {(sy, sq, m): decades(*BASE["sympnet"][m]) for sy in systems for sq in squeezes for m in SYMPNET_METHODS}


def paper_grid(name):
    """{(setting, squeeze or None, method): [step sizes]} of the run records results/<name>.jsonl.gz."""
    path = os.path.join(RESULTS, name + ".jsonl.gz")
    if not os.path.exists(path):
        sys.exit(f"no run records {os.path.relpath(path)}; use --grid base")
    grid = collections.defaultdict(set)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if "setting" in r:
                grid[(r["setting"], None, r["method"])].add(r["lr"])
            else:
                grid[(r["system"], float(r.get("squeeze", 0.0)), r["method"])].add(r["lr"])
    return {k: sorted(v) for k, v in grid.items()}


def fmt(v):
    return ",".join(f"{x:g}" for x in v)


def jobs(family, grid, outdir, noise, epochs, eval_every, data, device):
    out = []
    for (s, sq, m), lrs in grid.items():
        if family in ("chains", "coordinates"):
            marker = f"{outdir}/{s}__{m}__{lrs[0]:g}.json"
            cmd = (f"{PY} run_teacher_batched.py --setting {s} --method {m} --lrs {fmt(lrs)} --noise {noise:g} "
                   f"--epochs {epochs} --eval_every {eval_every} --outdir {outdir}")
        else:
            suffix = f"_s{sq:g}" if sq else ""
            marker = f"{outdir}/{s}{suffix}__{m}__{lrs[0]:g}.json"
            cmd = (f"{PY} run_sympnet_squeezed.py --system {s} --method {m} --lrs {fmt(lrs)}"
                   + (f" --squeeze {sq:g}" if sq else "")
                   + f" --epochs {epochs} --eval_every {eval_every} --data {data} --outdir {outdir}"
                   + (f" --device {device}" if device != "cpu" else ""))
        out.append(f"{marker} {cmd}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Write the job list of one experiment family.")
    ap.add_argument("family", choices=["chains", "coordinates", "sympnet_lattices", "sympnet_classic"])
    ap.add_argument("--noise", type=float, default=0.0, help="observation noise of the chain data (0 or 0.01)")
    ap.add_argument("--grid", choices=["paper", "base"], default="paper")
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--device", default="cpu", help="device of the SympNet runs (cpu or cuda)")
    ap.add_argument("--data", default="../data", help="dataset folder of the SympNet runs")
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test version")
    ap.add_argument("--out", default=None, help="job list file (default jobs_<name>.txt)")
    a = ap.parse_args()

    chain = a.family in ("chains", "coordinates")
    name = f"{a.family}_{'exact' if a.noise == 0 else 'noisy'}" if chain else a.family
    grid = base_grid(a.family) if a.grid == "base" else paper_grid(name)
    epochs, eval_every, runs, data = a.epochs, 50, "../runs", a.data
    if a.quick:
        setting = QUICK[a.family]
        grid = {k: v[:2] for k, v in grid.items()
                if (k[0], k[1] or 0) == setting and k[2] in ("adam", "rsgd_e", "ours")}
        epochs, eval_every, runs = 2, 1, "../runs/smoke"
        if not chain and a.data == "../data":
            data = "../runs/smoke/datasets"
    lines = jobs(a.family, grid, f"{runs}/{name}", a.noise, epochs, eval_every, data, a.device)
    path = a.out or f"jobs_{'smoke_' if a.quick else ''}{name}.txt"
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} jobs ({sum(len(v) for v in grid.values())} runs) to {path}")


if __name__ == "__main__":
    main()
