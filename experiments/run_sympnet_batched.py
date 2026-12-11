"""Batched version of run_sympnet.py: K copies of the SympNet (one per step size of the symplectic
optimizer) are trained in lockstep on the same mini-batches.  Each copy reproduces the unbatched run.

usage: python run_sympnet_batched.py --system fput_alpha_m1e3 --method ours --lrs 3e-4,1e-3,3e-3 \
           --act grad --outdir ../runs/lattice
"""
import argparse, json, math, os, time
import numpy as np
import torch
from symplecticadam import Jmat, defect
from batched import METHODS, Rep, BAdam, BSymp, BRSGDe
from hamsys import SYSTEMS
import run_sympnet as single

torch.set_default_dtype(torch.float64)


class BNet:
    """K copies of LASympNet with act='grad'; parameters carry a leading K dimension."""

    def __init__(self, n, blocks, kind, J, K, width):
        self.n, self.K, self.kind, self.J = n, K, kind, J
        torch.manual_seed(0)
        ref = single.LASympNet(n, blocks, "sp", J, "grad", width)   # same random init as the single run
        self.lin, self.bias, self.grad = [], [], []
        for mod in ref.net:
            if isinstance(mod, single.SymplecticLinear):
                self.lin.append(Rep(K, n, kind, J))
                self.bias.append(torch.nn.Parameter(mod.b.detach().clone().expand(K, -1).clone()))
            else:
                self.grad.append(dict(up=mod.up,
                                      Kw=torch.nn.Parameter(mod.K.detach().clone().expand(K, -1, -1).clone()),
                                      b=torch.nn.Parameter(mod.b.detach().clone().expand(K, -1).clone()),
                                      a=torch.nn.Parameter(mod.a.detach().clone().expand(K, -1).clone())))
        self.inputs = [None] * len(self.lin)

    def euclid_params(self):
        ps = list(self.bias)
        for gm in self.grad:
            ps += [gm["Kw"], gm["b"], gm["a"]]
        return ps

    def forward(self, x, record=False):
        """x: (B, 2n) or (K, B, 2n) -> (K, B, 2n)."""
        n = self.n
        if x.dim() == 2:
            x = x.expand(self.K, -1, -1)
        for i in range(len(self.lin)):
            if record:
                self.inputs[i] = x.detach()
            S = self.lin[i]()
            x = x @ S.transpose(-1, -2) + self.bias[i].unsqueeze(1)
            if i < len(self.grad):
                gm = self.grad[i]
                q, p = x[..., :n], x[..., n:]
                if gm["up"]:
                    z = torch.tanh(q @ gm["Kw"].transpose(-1, -2) + gm["b"].unsqueeze(1))
                    p = p + (gm["a"].unsqueeze(1) * z) @ gm["Kw"]
                else:
                    z = torch.tanh(p @ gm["Kw"].transpose(-1, -2) + gm["b"].unsqueeze(1))
                    q = q + (gm["a"].unsqueeze(1) * z) @ gm["Kw"]
                x = torch.cat([q, p], -1)
        return x

    def state(self, k):
        return dict(S=[l().detach()[k].clone() for l in self.lin], b=[b.detach()[k].clone() for b in self.bias],
                    g=[{key: gm[key].detach()[k].clone() for key in ("Kw", "b", "a")} for gm in self.grad])

    def single_forward(self, st, x):
        n = self.n
        for i in range(len(st["S"])):
            x = x @ st["S"][i].T + st["b"][i]
            if i < len(st["g"]):
                gm, up = st["g"][i], self.grad[i]["up"]
                q, p = x[:, :n], x[:, n:]
                if up:
                    p = p + (gm["a"] * torch.tanh(q @ gm["Kw"].T + gm["b"])) @ gm["Kw"]
                else:
                    q = q + (gm["a"] * torch.tanh(p @ gm["Kw"].T + gm["b"])) @ gm["Kw"]
                x = torch.cat([q, p], 1)
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--lrs", required=True)
    ap.add_argument("--lr_euclid", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--act", default="grad")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--data", default="../data")
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    assert a.act == "grad"
    torch.set_num_threads(1)
    lrs_list = [float(x) for x in a.lrs.split(",")]
    K = len(lrs_list)
    lrs = torch.tensor(lrs_list)
    D = np.load(os.path.join(a.data, f"{a.system}.npz"))
    n = int(D["n"])
    J = Jmat(n)
    Xtr, Ytr = torch.tensor(D["Xtr"]), torch.tensor(D["Ytr"])
    Xva, Yva = torch.tensor(D["Xva"]), torch.tensor(D["Yva"])
    Xte, Yte = torch.tensor(D["Xte"]), torch.tensor(D["Yte"])
    test_traj = torch.tensor(D["test_traj"])
    kind, okind, opts = METHODS[a.method]
    net = BNet(n, a.blocks, kind, J, K, a.width or 2 * n)
    penalty = opts.get("penalty", 0.0)
    eu = net.euclid_params()
    if okind == "adam":
        rep_opts = [BAdam(l.P, lrs) for l in net.lin]
        eu_opt = torch.optim.Adam(eu, lr=a.lr_euclid)
        sp_opts = []
    else:
        rep_opts = []
        eu_opt = torch.optim.Adam(eu, lr=a.lr_euclid)
        if okind == "rsgd_e":
            sp_opts = [BRSGDe(l.P, lrs, J) for l in net.lin]
        else:
            sp_opts = [BSymp(l.P, lrs, J, **opts) for l in net.lin]
    g = torch.Generator().manual_seed(0)
    N = Xtr.shape[0]
    alive = torch.ones(K, dtype=torch.bool)
    hist = [[] for _ in range(K)]
    best = [dict(val=float("inf")) for _ in range(K)]
    allp = [l.P for l in net.lin] + eu
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(N, generator=g)
        for i in range(0, N, a.batch):
            idx = perm[i:i + a.batch]
            out = net.forward(Xtr[idx], record=True)
            loss_k = ((out - Ytr[idx]) ** 2).mean((-2, -1))
            if penalty > 0:
                for l in net.lin:
                    S = l()
                    loss_k = loss_k + penalty * ((S.transpose(-1, -2) @ J @ S - J) ** 2).sum((-2, -1))
            for p in allp:
                p.grad = None
            loss_k.sum().backward()
            with torch.no_grad():
                for p in allp:
                    if p.grad is not None:
                        p.grad[~alive] = 0.0
            for o, x in zip(sp_opts, net.inputs):
                if isinstance(o, BSymp) and o.precond is not None:
                    o.observe(x)
            eu_opt.step()
            for o in rep_opts + sp_opts:
                o.step()
            with torch.no_grad():
                for l in net.lin:
                    bad = ~torch.isfinite(l.P.data.flatten(1)).all(1)
                    if bad.any():
                        alive &= ~bad
                        for p in allp:
                            p.data[bad] = 0.0
                        for l2 in net.lin:
                            if kind in ("free", "sp"):
                                l2.P.data[bad] = torch.eye(2 * n)
        if ep % a.eval_every == 0 or ep == a.epochs:
            with torch.no_grad():
                va = ((net.forward(Xva) - Yva) ** 2).mean((-2, -1))
                te = ((net.forward(Xte) - Yte) ** 2).mean((-2, -1))
            for k in range(K):
                if not alive[k] or not math.isfinite(va[k].item()):
                    alive[k] = False
                    continue
                hist[k].append(dict(epoch=ep, val=va[k].item(), test=te[k].item(), sec=time.time() - t0))
                if va[k].item() < best[k]["val"]:
                    best[k] = dict(val=va[k].item(), test=te[k].item(), epoch=ep, state=net.state(k))
    sysobj = SYSTEMS[a.system]()
    for k in range(K):
        res = dict(system=a.system, method=a.method, lr=lrs_list[k], lr_euclid=a.lr_euclid, epochs=a.epochs,
                   blocks=a.blocks, act=a.act, width=a.width, squeeze=0.0,
                   status="ok" if alive[k] else "non-finite", hist=hist[k], sec=(time.time() - t0) / K)
        if "state" in best[k]:
            st = best[k].pop("state")
            with torch.no_grad():
                x0 = test_traj[:, 0]
                xs = [x0]
                x = x0
                for _ in range(test_traj.shape[1] - 1):
                    x = net.single_forward(st, x)
                    if not torch.isfinite(x).all():
                        break
                    xs.append(x)
                R = torch.stack(xs, 1)
                L = R.shape[1]
                err = ((R - test_traj[:, :L]) ** 2).sum(-1).mean(0)
                err = torch.nan_to_num(err, nan=1e12, posinf=1e12).clamp(max=1e12)
                E_true = sysobj.H(test_traj[:, :1].numpy())
                with np.errstate(all="ignore"):
                    E_pred = sysobj.H(np.clip(R.numpy(), -1e6, 1e6))
                E_pred = np.nan_to_num(E_pred, nan=1e12, posinf=1e12, neginf=1e12)
                H0 = torch.tensor(sysobj.H0)
                Lh = torch.linalg.cholesky(0.5 * (H0 + H0.T))
                d = ((net.single_forward(st, Xte) - Yte) @ Lh).pow(2).sum(1)
                res["test_energy_rel"] = (d.mean() / (Yte @ Lh).pow(2).sum(1).mean()).item()
                eR = (((R - test_traj[:, :L]) @ Lh) ** 2).sum(-1) / ((test_traj[:, :L] @ Lh) ** 2).sum(-1)
                res["rollout_energy_rel"] = torch.nan_to_num(eR.mean(0), nan=1e12, posinf=1e12).clamp(max=1e12).tolist()
                res.update(best=best[k], rollout_mse=err.tolist(), rollout_len=L,
                           energy_err=np.abs(E_pred - E_true).mean(0).tolist(),
                           defect=max(defect(S, J) for S in st["S"]))
        json.dump(res, open(os.path.join(a.outdir, f"{a.system}__{a.method}__{lrs_list[k]:g}.json"), "w"))
    print(a.system, a.method, "done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
