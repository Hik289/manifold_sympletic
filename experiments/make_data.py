"""Generate the flow-map datasets of the Hamiltonian systems (one .npz file per system).

usage: python make_data.py [OUT] [SYSTEMS] [--missing] [--quick]
    OUT        output folder (default ../data)
    SYSTEMS    comma-separated subset of SPECS (default: all)
    --missing  only the systems whose file does not exist yet
    --quick    tiny datasets for a smoke test (2 training trajectories of 10 steps, 2 test trajectories of 20 steps)

The SympNet experiments of the paper use the lattices fput_alpha_m1e3, toda_m1e3 and klein_gordon_m1e3 and the
classical systems pendulum, double_pendulum, henon_heiles, three_body and fput.
"""
import argparse
import os

import numpy as np

from hamsys import make_dataset

# name: (h, train trajectories, test trajectories, steps per training trajectory, rollout steps, kwargs)
SPECS = {
    "fput_alpha":      (0.5, 60, 20, 50, 1000, {}),
    "fput_beta":       (0.5, 60, 20, 50, 1000, {}),
    "toda":            (0.5, 60, 20, 50, 1000, {}),
    "klein_gordon":    (0.5, 60, 20, 50, 1000, {}),
    "fput_disordered": (0.2, 60, 20, 50, 1000, {}),
    "fput_alpha_m1e3": (0.2, 60, 20, 50, 1000, {}),
    "fput_beta_m1e3": (0.2, 60, 20, 50, 1000, {}),
    "toda_m1e3": (0.2, 60, 20, 50, 1000, {}),
    "klein_gordon_m1e3": (0.2, 60, 20, 50, 1000, {}),
    "fput_alpha_m1e4": (0.1, 60, 20, 50, 1000, {}),
    "toda_m1e4": (0.1, 60, 20, 50, 1000, {}),
    "klein_gordon_m1e4": (0.1, 60, 20, 50, 1000, {}),
    # classical systems
    "pendulum":        (0.1, 60, 20, 50, 1000, {}),
    "double_pendulum": (0.1, 60, 20, 50, 1000, {}),
    "henon_heiles":    (0.2, 60, 20, 50, 1000, {}),
    "three_body":      (0.05, 60, 20, 50, 400, {}),
    "fput":            (0.5, 60, 20, 50, 1000, {}),
}
LATTICES = ["fput_alpha_m1e3", "toda_m1e3", "klein_gordon_m1e3"]
CLASSIC = ["pendulum", "double_pendulum", "henon_heiles", "three_body", "fput"]


def main(out, names, quick=False):
    os.makedirs(out, exist_ok=True)
    for name in names:
        h, ntr, nte, st, ste, kw = SPECS[name]
        if quick:
            ntr, nte, st, ste = 2, 2, 10, 20
        d = make_dataset(name, h, ntr + 10, nte, st, ste, gen=7, **kw)
        X, Y = d["X"], d["Y"]
        nva = 10 * st  # last 10 training trajectories are the validation set
        Xtr, Ytr, Xva, Yva = X[:-nva], Y[:-nva], X[-nva:], Y[-nva:]
        tt = d["test_traj"]
        Xte, Yte = tt[:, :-1].reshape(-1, tt.shape[-1]), tt[:, 1:].reshape(-1, tt.shape[-1])
        np.savez(os.path.join(out, f"{name}.npz"), Xtr=Xtr, Ytr=Ytr, Xva=Xva, Yva=Yva,
                 Xte=Xte[:20000], Yte=Yte[:20000], test_traj=tt, n=d["n"], h=h)
        print(name, Xtr.shape, Xva.shape, tt.shape, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", nargs="?", default="../data")
    ap.add_argument("systems", nargs="?", default="")
    ap.add_argument("--missing", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    names = [s for s in a.systems.split(",") if s] or list(SPECS)
    unknown = [s for s in names if s not in SPECS]
    if unknown:
        ap.error(f"unknown systems {unknown}; choose from {sorted(SPECS)}")
    if a.missing:
        names = [s for s in names if not os.path.exists(os.path.join(a.out, f"{s}.npz"))]
    main(a.out, names, a.quick)
