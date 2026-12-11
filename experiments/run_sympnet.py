"""Learn the flow map of a Hamiltonian system with an LA-SympNet (linear symplectic modules and
symplectic shear activations, Jin et al. 2020).  Only the treatment of the linear modules
changes between methods.

usage: python run_sympnet.py --system fput --method ours --lr 3e-3 --epochs 2000 --out run.json
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
from symplecticadam import Jmat
from train_lib import SymplecticLinear, Trainer, METHODS
from hamsys import SYSTEMS

torch.set_default_dtype(torch.float64)


class Shear(nn.Module):
    """(q,p) -> (q, p + a*sigma(q)) ('up') or (q + a*sigma(p), p) ('low'); symplectic for any a."""

    def __init__(self, n, up):
        super().__init__()
        self.n, self.up = n, up
        self.a = nn.Parameter(0.1 * torch.ones(n))

    def forward(self, x):
        n = self.n
        q, p = x[:, :n], x[:, n:]
        if self.up:
            p = p + self.a * torch.sigmoid(q)
        else:
            q = q + self.a * torch.sigmoid(p)
        return torch.cat([q, p], 1)


class GradModule(nn.Module):
    """(q,p) -> (q, p + K^T diag(a) sigma(K q + b)) ('up') or the 'low' analogue (G-SympNet module)."""

    def __init__(self, n, up, width):
        super().__init__()
        self.n, self.up = n, up
        self.K = nn.Parameter(torch.randn(width, n) / math.sqrt(n))
        self.b = nn.Parameter(torch.zeros(width))
        self.a = nn.Parameter(0.01 * torch.ones(width))

    def forward(self, x):
        n = self.n
        q, p = x[:, :n], x[:, n:]
        if self.up:
            p = p + (self.a * torch.tanh(q @ self.K.T + self.b)) @ self.K
        else:
            q = q + (self.a * torch.tanh(p @ self.K.T + self.b)) @ self.K
        return torch.cat([q, p], 1)


class LASympNet(nn.Module):
    def __init__(self, n, blocks, kind, J, act="shear", width=0):
        super().__init__()
        layers = []
        for k in range(blocks):
            layers.append(SymplecticLinear(n, kind, J))
            layers.append(Shear(n, up=(k % 2 == 0)) if act == "shear" else GradModule(n, k % 2 == 0, width or 2 * n))
        layers.append(SymplecticLinear(n, kind, J))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def rollout(model, x0, steps):
    xs = [x0]
    x = x0
    with torch.no_grad():
        for _ in range(steps):
            x = model(x)
            if not torch.isfinite(x).all():
                break
            xs.append(x)
    return torch.stack(xs, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--lr_euclid", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--act", default="shear")
    ap.add_argument("--squeeze", type=float, default=0.0)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--data", default="../data")
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    D = np.load(os.path.join(a.data, f"{a.system}.npz"))
    n = int(D["n"])
    J = Jmat(n)
    Xtr, Ytr = torch.tensor(D["Xtr"]), torch.tensor(D["Ytr"])
    Xva, Yva = torch.tensor(D["Xva"]), torch.tensor(D["Yva"])
    Xte, Yte = torch.tensor(D["Xte"]), torch.tensor(D["Yte"])
    test_traj = torch.tensor(D["test_traj"])
    Acoord = None
    if a.squeeze > 0:
        # same physics in other canonical coordinates: x' = A x, A symplectic with squeeze e^{squeeze}
        from symplecticadam import random_unitary_sp, squeeze as sqz, sp_inv
        ga = torch.Generator().manual_seed(99)
        Acoord = random_unitary_sp(n, gen=ga) @ sqz(torch.exp(a.squeeze * torch.linspace(-1, 1, n))) @ \
            random_unitary_sp(n, gen=ga)
        Xtr, Ytr, Xva, Yva, Xte, Yte = [Z @ Acoord.T for Z in (Xtr, Ytr, Xva, Yva, Xte, Yte)]
        test_traj = test_traj @ Acoord.T
    model = LASympNet(n, a.blocks, METHODS[a.method][0], J, a.act, a.width)
    tr = Trainer(model, a.method, a.lr, a.lr_euclid, J)
    g = torch.Generator().manual_seed(0)
    N = Xtr.shape[0]
    hist = []
    t0 = time.time()
    best = dict(val=float("inf"))
    status = "ok"

    def evaluate():
        model.eval()
        with torch.no_grad():
            va = ((model(Xva) - Yva) ** 2).mean().item()
            te = ((model(Xte) - Yte) ** 2).mean().item()
        model.train()
        return va, te

    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(N, generator=g)
        for i in range(0, N, a.batch):
            idx = perm[i:i + a.batch]
            loss = ((model(Xtr[idx]) - Ytr[idx]) ** 2).mean()
            loss = loss + tr.extra_loss()
            tr.zero_grad()
            loss.backward()
            tr.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            status = "non-finite"
            break
        if ep % a.eval_every == 0 or ep == a.epochs:
            va, te = evaluate()
            hist.append(dict(epoch=ep, val=va, test=te, sec=time.time() - t0))
            if not math.isfinite(va):
                status = "non-finite"
                break
            if va < best["val"]:
                best = dict(val=va, test=te, epoch=ep, state={k: v.clone() for k, v in model.state_dict().items()})
    res = dict(system=a.system, method=a.method, lr=a.lr, lr_euclid=a.lr_euclid, epochs=a.epochs,
               blocks=a.blocks, act=a.act, width=a.width, squeeze=a.squeeze, status=status, hist=hist,
               sec=time.time() - t0)
    if "state" in best:
        model.load_state_dict(best.pop("state"))
        model.eval()
        x0 = test_traj[:, 0]
        T = test_traj.shape[1] - 1
        R = rollout(model, x0, T)
        L = R.shape[1]
        err = ((R - test_traj[:, :L]) ** 2).sum(-1).mean(0)  # mean squared error vs time
        err = torch.nan_to_num(err, nan=1e12, posinf=1e12).clamp(max=1e12)
        sysobj = SYSTEMS[a.system]()
        Ainv = torch.eye(2 * n) if Acoord is None else sp_inv(Acoord, J)
        E_true = sysobj.H((test_traj[:, :1] @ Ainv.T).numpy())
        with np.errstate(all="ignore"):
            E_pred = sysobj.H(np.clip((R @ Ainv.T).numpy(), -1e6, 1e6))
        E_pred = np.nan_to_num(E_pred, nan=1e12, posinf=1e12, neginf=1e12)
        # errors in the energy norm of the quadratic part H0 (all normal modes weighted equally)
        if hasattr(sysobj, "H0"):
            H0 = torch.tensor(sysobj.H0)
            if Acoord is not None:
                H0 = Ainv.T @ H0 @ Ainv
            Lh = torch.linalg.cholesky(0.5 * (H0 + H0.T))
            with torch.no_grad():
                d = ((model(Xte) - Yte) @ Lh).pow(2).sum(1)
                res["test_energy_rel"] = (d.mean() / (Yte @ Lh).pow(2).sum(1).mean()).item()
            eR = (((R - test_traj[:, :L]) @ Lh) ** 2).sum(-1) / ((test_traj[:, :L] @ Lh) ** 2).sum(-1)
            res["rollout_energy_rel"] = torch.nan_to_num(eR.mean(0), nan=1e12, posinf=1e12).clamp(max=1e12).tolist()
        res.update(best=best, rollout_mse=err.tolist(), rollout_len=L,
                   energy_err=np.abs(E_pred - E_true).mean(0).tolist(), defect=tr.max_defect())
    json.dump(res, open(a.out, "w"))
    print(json.dumps({k: v for k, v in res.items() if k not in ("hist", "rollout_mse", "energy_err")}))


if __name__ == "__main__":
    main()
