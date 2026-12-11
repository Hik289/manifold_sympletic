"""Batched version of run_teacher.py: trains one method at several step sizes in lockstep (same data,
same mini-batches) and writes one result file per step size, in the same format as run_teacher.py.

usage: python run_teacher_batched.py --setting chain8_m1e4_t0.1 --method ours --lrs 1e-4,3e-4,1e-3 \
           --outdir ../runs/teacher
"""
import argparse, json, math, os, re, time
import torch
from symplecticadam import Jmat, expm, sp_inv, defect, random_unitary_sp, squeeze as sqz
from batched import METHODS, Rep, BAdam, BSymp, BRSGDe
from run_teacher import chain_teacher

torch.set_default_dtype(torch.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--lrs", required=True)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--ntrain", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    lrs_list = [float(x) for x in a.lrs.split(",")]
    K = len(lrs_list)
    lrs = torch.tensor(lrs_list)
    mt = re.match(r"chain(\d+)_m([0-9.e+-]+?)_t([0-9.]+?)(?:_s([0-9.]+))?$", a.setting)
    n, ratio, frac = int(mt.group(1)), float(mt.group(2)), float(mt.group(3))
    sq = float(mt.group(4)) if mt.group(4) else 0.0
    J = Jmat(n)
    H, Ss, w, dt = chain_teacher(n, ratio, frac, gen=11)
    g = torch.Generator().manual_seed(12)
    L = torch.linalg.cholesky(torch.linalg.inv(H))
    ntr, nva, nte = a.ntrain, 1024, 1024
    X = torch.randn(ntr + nva + nte, 2 * n, generator=g) @ L.T
    Y = X @ Ss.T
    scale = Y.std(0, keepdim=True)
    Yn = Y + a.noise * scale * torch.randn(Y.shape, generator=g)
    Xtr, Ytr = X[:ntr], Yn[:ntr]
    Xva, Yva = X[ntr:ntr + nva], Yn[ntr:ntr + nva]
    Xte, Yte = X[ntr + nva:], Y[ntr + nva:]
    if sq > 0:
        ga = torch.Generator().manual_seed(99)
        A = random_unitary_sp(n, gen=ga) @ sqz(torch.exp(sq * torch.linspace(-1, 1, n))) @ random_unitary_sp(n, gen=ga)
        Ai = sp_inv(A, J)
        Xtr, Ytr, Xva, Yva, Xte, Yte = [Z @ A.T for Z in (Xtr, Ytr, Xva, Yva, Xte, Yte)]
        Ss = A @ Ss @ Ai
        H = Ai.T @ H @ Ai
    ynorm = (Ytr ** 2).sum(1).mean()

    kind, okind, opts = METHODS[a.method]
    rep = Rep(K, n, kind, J)
    penalty = opts.get("penalty", 0.0)
    if okind == "adam":
        opt = BAdam(rep.P, lrs)
    elif okind == "rsgd_e":
        opt = BRSGDe(rep.P, lrs, J)
    else:
        o = dict(opts)
        opt = BSymp(rep.P, lrs, J, **o)

    def errs(Xs, Ys):
        with torch.no_grad():
            S = rep()
            return (((Xs @ S.transpose(-1, -2) - Ys) ** 2).sum(-1).mean(-1) / ynorm)  # (K,)

    hist = [[] for _ in range(K)]
    best = [dict(val=float("inf")) for _ in range(K)]
    alive = torch.ones(K, dtype=torch.bool)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(ntr, generator=g)
        for i in range(0, ntr, a.batch):
            idx = perm[i:i + a.batch]
            S = rep()
            res = Xtr[idx] @ S.transpose(-1, -2) - Ytr[idx]          # (K, B, 2n)
            loss_k = (res ** 2).sum(-1).mean(-1) / ynorm               # (K,)
            if penalty > 0:
                D = S.transpose(-1, -2) @ J @ S - J
                loss_k = loss_k + penalty * (D ** 2).sum((-2, -1))
            rep.P.grad = None
            loss_k.sum().backward()
            with torch.no_grad():
                bad = ~torch.isfinite(rep.P.grad).flatten(1).all(1)
                rep.P.grad[bad] = 0.0
            if isinstance(opt, BSymp):
                if opt.precond is not None:
                    opt.observe(Xtr[idx])
            try:
                opt.step()
            except torch.linalg.LinAlgError:
                # the covariance of a diverging run became singular; with one step size per job this is
                # that run's divergence, recorded like any other non-finite run
                if K > 1:
                    raise
                alive[:] = False
                break
            with torch.no_grad():
                Pf = rep.P.data.flatten(1)
                dead = ~torch.isfinite(Pf).all(1) | (Pf.abs().max(1).values > 1e12)
                if dead.any():
                    alive &= ~dead
                    rep.P.data[dead] = torch.eye(2 * n).expand_as(rep.P.data[dead]) if kind in ("free", "sp") \
                        else torch.zeros_like(rep.P.data[dead])
        if not bool(alive.any()):
            break
        if ep % a.eval_every == 0 or ep == a.epochs:
            va, te = errs(Xva, Yva), errs(Xte, Yte)
            S = rep().detach()
            for k in range(K):
                if not alive[k]:
                    continue
                hist[k].append(dict(epoch=ep, val=va[k].item(), test=te[k].item(), sec=time.time() - t0))
                if math.isfinite(va[k].item()) and va[k].item() < best[k]["val"]:
                    best[k] = dict(val=va[k].item(), test=te[k].item(), epoch=ep, S=S[k].clone())
    Hh = torch.linalg.cholesky(H)
    for k in range(K):
        res = dict(setting=a.setting, method=a.method, lr=lrs_list[k], epochs=a.epochs, batch=a.batch,
                   status="ok" if alive[k] else "non-finite", hist=hist[k], dt=dt, omega=w.tolist(),
                   sec=(time.time() - t0) / K)
        if "S" in best[k]:
            Sk = best[k].pop("S")
            res["best"] = best[k]
            res["rel_param_err"] = (torch.linalg.matrix_norm(Sk - Ss) / torch.linalg.matrix_norm(Ss)).item()
            res["defect"] = defect(Sk, J)
            res["energy_param_err"] = (((Xte @ (Sk - Ss).T) @ Hh) ** 2).sum(1).mean().sqrt().item() / \
                (((Xte @ Ss.T) @ Hh) ** 2).sum(1).mean().sqrt().item()
            x0 = Xte[:256]
            xs, xh = x0.clone(), x0.clone()
            E0 = 0.5 * ((x0 @ H) * x0).sum(1)
            roll, energy = {}, {}
            for kk in range(1, 10001):
                xs = xs @ Ss.T
                xh = xh @ Sk.T
                if kk in (1, 10, 30, 100, 300, 1000, 3000, 10000):
                    e = (((xh - xs) @ Hh) ** 2).sum(1).sqrt() / ((xs @ Hh) ** 2).sum(1).sqrt()
                    roll[kk] = float(torch.nan_to_num(e, nan=1e12, posinf=1e12).clamp(max=1e12).mean())
                    Ek = 0.5 * ((xh @ H) * xh).sum(1)
                    energy[kk] = float(torch.nan_to_num((Ek - E0).abs() / E0, nan=1e12, posinf=1e12).clamp(max=1e12).mean())
            res["rollout"], res["energy"] = roll, energy
            res["spectral_radius"] = torch.linalg.eigvals(Sk).abs().max().item()
        out = os.path.join(a.outdir, f"{a.setting}__{a.method}__{lrs_list[k]:g}.json")
        json.dump(res, open(out, "w"))
    print(a.setting, a.method, "done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
