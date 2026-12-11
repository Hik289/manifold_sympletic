"""SympNets on nonlinear Hamiltonian systems observed in squeezed canonical coordinates (the SympNet
experiments of the paper: nonlinear lattices and classical systems).

K copies of the G-SympNet of run_sympnet.py (one per step size of the symplectic optimizer) are
trained in lockstep on the same mini-batches, as in run_sympnet_batched.py.  Two additions:

  --squeeze s   the data are observed in other canonical coordinates x' = A x, with
                A = U_1 diag(e^{s l}, e^{-s l}) U_2, U_i in Sp(2n) cap O(2n), l = linspace(-1, 1, n)
                (the same A as run_sympnet.py).  The physics, the data and the initial network are
                unchanged; the energy-norm errors are computed in the original coordinates, so they
                are comparable across s.
  --device      cpu or cuda.  The network is built on the CPU (same initial weights as the CPU
                runs) and then moved.

Systems without a quadratic part H0 (pendulum, double pendulum, Henon-Heiles, three-body) report the
relative mean-squared error instead of the energy-norm error.  The datasets are written by make_data.py.

usage: python run_sympnet_squeezed.py --system toda_m1e3 --method ours --lrs 1e-4,3e-4,1e-3 --squeeze 2 \
           --data ../data --outdir ../runs/sympnet_lattices
"""
import argparse, json, math, os, time
import numpy as np
import torch
from symplecticadam import Jmat, defect
from symplecticadam.sp import random_unitary_sp, squeeze as sqz, sp_inv
from batched import METHODS, BAdam, BSymp, BRSGDe
from hamsys import SYSTEMS
from run_sympnet_batched import BNet

torch.set_default_dtype(torch.float64)


def coord_change(n, s):
    ga = torch.Generator().manual_seed(99)
    return random_unitary_sp(n, gen=ga) @ sqz(torch.exp(s * torch.linspace(-1, 1, n))) @ random_unitary_sp(n, gen=ga)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--lrs", required=True)
    ap.add_argument("--lr_euclid", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--squeeze", type=float, default=0.0)
    ap.add_argument("--data", default="../data")
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.outdir, exist_ok=True)
    lrs_list = [float(x) for x in a.lrs.split(",")]
    K = len(lrs_list)
    D = np.load(os.path.join(a.data, f"{a.system}.npz"))
    n = int(D["n"])
    Jc = Jmat(n)
    Xtr, Ytr = torch.tensor(D["Xtr"]), torch.tensor(D["Ytr"])
    Xva, Yva = torch.tensor(D["Xva"]), torch.tensor(D["Yva"])
    Xte, Yte = torch.tensor(D["Xte"]), torch.tensor(D["Yte"])
    test_traj = torch.tensor(D["test_traj"])
    A = torch.eye(2 * n)
    if a.squeeze > 0:
        A = coord_change(n, a.squeeze)
        Xtr, Ytr, Xva, Yva, Xte, Yte = [Z @ A.T for Z in (Xtr, Ytr, Xva, Yva, Xte, Yte)]
        test_traj = test_traj @ A.T
    Ainv = sp_inv(A, Jc)
    kind, okind, opts = METHODS[a.method]
    net = BNet(n, a.blocks, kind, Jc, K, a.width or 2 * n)  # built on the CPU: same init as before
    dev = torch.device(a.device)
    if dev.type != "cpu":
        for l in net.lin:
            l.P = torch.nn.Parameter(l.P.data.to(dev))
            l.J = l.J.to(dev)
        net.bias = [torch.nn.Parameter(b.data.to(dev)) for b in net.bias]
        for gm in net.grad:
            for key in ("Kw", "b", "a"):
                gm[key] = torch.nn.Parameter(gm[key].data.to(dev))
        torch.set_default_device(dev)
    J = Jc.to(dev)
    net.J = J
    lrs = torch.tensor(lrs_list, device=dev)
    Xtr, Ytr, Xva, Yva, Xte, Yte = [Z.to(dev) for Z in (Xtr, Ytr, Xva, Yva, Xte, Yte)]
    test_traj_d = test_traj.to(dev)
    penalty = opts.get("penalty", 0.0)
    eu = net.euclid_params()
    eu_opt = torch.optim.Adam(eu, lr=a.lr_euclid)
    if okind == "adam":
        rep_opts, sp_opts = [BAdam(l.P, lrs) for l in net.lin], []
    elif okind == "rsgd_e":
        rep_opts, sp_opts = [], [BRSGDe(l.P, lrs, J) for l in net.lin]
    else:
        rep_opts, sp_opts = [], [BSymp(l.P, lrs, J, **opts) for l in net.lin]
    g = torch.Generator().manual_seed(0)
    N = Xtr.shape[0]
    alive = torch.ones(K, dtype=torch.bool, device=dev)
    hist = [[] for _ in range(K)]
    best = [dict(val=float("inf")) for _ in range(K)]
    allp = [l.P for l in net.lin] + eu
    eye2n = torch.eye(2 * n, device=dev)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(N, generator=g, device="cpu").to(dev)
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
            try:
                for o in rep_opts + sp_opts:
                    o.step()
            except torch.linalg.LinAlgError:
                # the covariance of a diverging run became singular; with one step size per job this
                # is that run's divergence, so it is recorded like any other non-finite run
                if K > 1:
                    raise
                alive[:] = False
                break
            with torch.no_grad():
                for l in net.lin:
                    bad = ~torch.isfinite(l.P.data.flatten(1)).all(1)
                    if bad.any():
                        alive &= ~bad
                        for p in allp:
                            p.data[bad] = 0.0
                        for l2 in net.lin:
                            if kind in ("free", "sp"):
                                l2.P.data[bad] = eye2n
        if not bool(alive.any()):
            break
        if ep % a.eval_every == 0 or ep == a.epochs:
            with torch.no_grad():
                va = ((net.forward(Xva) - Yva) ** 2).mean((-2, -1)).cpu()
                te = ((net.forward(Xte) - Yte) ** 2).mean((-2, -1)).cpu()
            for k in range(K):
                if not bool(alive[k]) or not math.isfinite(va[k].item()):
                    alive[k] = False
                    continue
                hist[k].append(dict(epoch=ep, val=va[k].item(), test=te[k].item(), sec=time.time() - t0))
                if va[k].item() < best[k]["val"]:
                    best[k] = dict(val=va[k].item(), test=te[k].item(), epoch=ep, state=net.state(k))
    sysobj = SYSTEMS[a.system]()
    H0 = getattr(sysobj, "H0", None)
    suffix = f"_s{a.squeeze:g}" if a.squeeze > 0 else ""
    for k in range(K):
        res = dict(system=a.system, method=a.method, lr=lrs_list[k], lr_euclid=a.lr_euclid, epochs=a.epochs,
                   blocks=a.blocks, act="grad", width=a.width, squeeze=a.squeeze, device=a.device,
                   status="ok" if bool(alive[k]) else "non-finite", hist=hist[k], sec=(time.time() - t0) / K)
        if "state" in best[k]:
            st = best[k].pop("state")
            with torch.no_grad():
                x0 = test_traj_d[:, 0]
                xs = [x0]
                x = x0
                for _ in range(test_traj_d.shape[1] - 1):
                    x = net.single_forward(st, x)
                    if not torch.isfinite(x).all():
                        break
                    xs.append(x)
                R = torch.stack(xs, 1).cpu()
                L = R.shape[1]
                err = ((R - test_traj[:, :L]) ** 2).sum(-1).mean(0)
                err = torch.nan_to_num(err, nan=1e12, posinf=1e12).clamp(max=1e12)
                Ro = R @ Ainv.T                          # back to the original coordinates
                To = test_traj @ Ainv.T
                E_true = sysobj.H(To[:, :1].numpy())
                with np.errstate(all="ignore"):
                    E_pred = sysobj.H(np.clip(Ro.numpy(), -1e6, 1e6))
                E_pred = np.nan_to_num(E_pred, nan=1e12, posinf=1e12, neginf=1e12)
                P = net.single_forward(st, Xte).cpu()
                Yc = Yte.cpu()
                Po, Yo = P @ Ainv.T, Yc @ Ainv.T
                res["test_rel"] = (((Po - Yo) ** 2).sum(1).mean() / (Yo ** 2).sum(1).mean()).item()
                eRm = ((Ro[:, :L] - To[:, :L]) ** 2).sum(-1) / (To[:, :L] ** 2).sum(-1)
                res["rollout_rel"] = torch.nan_to_num(eRm.mean(0), nan=1e12, posinf=1e12).clamp(max=1e12).tolist()
                if H0 is not None:
                    Hq = torch.tensor(H0, device="cpu")
                    Lh = torch.linalg.cholesky(0.5 * (Hq + Hq.T))
                    d = ((Po - Yo) @ Lh).pow(2).sum(1)
                    res["test_energy_rel"] = (d.mean() / (Yo @ Lh).pow(2).sum(1).mean()).item()
                    eR = (((Ro[:, :L] - To[:, :L]) @ Lh) ** 2).sum(-1) / ((To[:, :L] @ Lh) ** 2).sum(-1)
                    res["rollout_energy_rel"] = torch.nan_to_num(eR.mean(0), nan=1e12, posinf=1e12).clamp(max=1e12).tolist()
                res.update(best=best[k], rollout_mse=err.tolist(), rollout_len=L,
                           energy_err=np.abs(E_pred - E_true).mean(0).tolist(),
                           defect=max(defect(S.cpu(), Jc) for S in st["S"]))
        name = f"{a.system}{suffix}{a.tag}__{a.method}__{lrs_list[k]:g}.json"
        json.dump(res, open(os.path.join(a.outdir, name), "w"))
    print(a.system, a.squeeze, a.method, "done", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
