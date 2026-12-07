"""Generate the flow-map datasets of the classical Hamiltonian systems (saved as .npz)."""
import os, sys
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
}
if len(sys.argv) > 2:
    SPECS = {k: v for k, v in SPECS.items() if k in sys.argv[2].split(",")}


def main(out):
    os.makedirs(out, exist_ok=True)
    for name, (h, ntr, nte, st, ste, kw) in SPECS.items():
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
    main(sys.argv[1] if len(sys.argv) > 1 else "../data")
