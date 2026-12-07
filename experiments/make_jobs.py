"""Write the job lists of the paper experiments (one line per job: <first output file> <command>).

usage: python make_jobs.py chains|coordinates [--noise 0|0.01]
Each job trains one method on one setting for all step sizes of its grid (batched over step sizes).
Run the lists with run_jobs.py.
"""
import argparse
import sys

PY = sys.executable
MAIN = ["adam", "penalty", "cayley", "expo", "tri", "rsgd_e", "rsgd_l", "lieadam", "ours"]
ABLATIONS = ["ours_noprec", "ours_scalar", "ours_geo", "ours_cayley", "ours_nomom", "ours_elem"]
ADAM_LR = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
SGD_LR = [1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]

CHAINS = ["chain8_m1_t0.1", "chain8_m1_t0.45", "chain8_m1e2_t0.1", "chain8_m1e2_t0.45",
          "chain8_m1e4_t0.1", "chain8_m1e4_t0.45", "chain16_m1e2_t0.2"]
ABLATION_SETTINGS = ["chain8_m1e2_t0.45", "chain8_m1e4_t0.1", "chain16_m1e2_t0.2"]
COORDINATES = [f"chain8_m1_t0.2_s{s}" for s in ["0", "0.5", "1", "1.5", "2", "2.5", "3"]]
COORD_GRID = {"ours": [1e-3, 3e-3, 1e-2, 3e-2], "rsgd_e": [1e-2, 0.1, 1.0, 3.0], "rsgd_l": [1e-2, 0.1, 1.0, 3.0]}
def lrs(m):
    return SGD_LR if m in ("rsgd_e", "rsgd_l") else ADAM_LR


def fmt(v):
    return ",".join(f"{x:g}" for x in v)


def chain_jobs(settings, grid, family, noise):
    out = []
    for s in settings:
        for m, g in grid(s).items():
            out.append(f"../runs/{family}/{s}__{m}__{g[0]:g}.json {PY} run_teacher_batched.py --setting {s} "
                       f"--method {m} --lrs {fmt(g)} --noise {noise:g} --outdir ../runs/{family}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["chains", "coordinates"])
    ap.add_argument("--noise", type=float, default=0.0)
    a = ap.parse_args()
    tag = "exact" if a.noise == 0 else "noisy"
    if a.family == "chains":
        L = chain_jobs(CHAINS, lambda s: {m: lrs(m) for m in MAIN + (ABLATIONS if s in ABLATION_SETTINGS else [])},
                       f"chains_{tag}", a.noise)
    else:
        L = chain_jobs(COORDINATES, lambda s: {m: COORD_GRID.get(m, [1e-4, 3e-4, 1e-3, 3e-3]) for m in MAIN},
                       f"coordinates_{tag}", a.noise)
    name = f"jobs_{a.family}_{tag}.txt"
    open(name, "w").write("\n".join(L) + "\n")
    print(f"wrote {len(L)} jobs to {name}")
