"""Identify the flow map of a linear Hamiltonian system (a chain of masses and springs) from noisy
thermal snapshots.  The teacher S* = exp(dt J H) is symplectic; the model is one symplectic matrix.

Setting names: chain{n}_m{mass ratio}_t{sampling fraction}, e.g. chain8_m1e4_t0.45.  The sampling
fraction is dt divided by the shortest period; values near 0.5 put the fastest mode near the
Nyquist angle pi, where the Cayley transform is singular.

usage: python run_teacher.py --setting chain8_m1e4_t0.45 --method ours --lr 1e-2 --out run.json
"""
import argparse, json, math, re, time
import numpy as np
import torch
from symplecticadam import Jmat, expm, sp_inv, defect
from train_lib import SymplecticLinear, Trainer, METHODS

torch.set_default_dtype(torch.float64)


def chain_teacher(n, mass_ratio, frac, gen):
    """Masses m_i (log-spaced over the ratio, shuffled), springs k_i in [0.5, 2], fixed ends."""
    g = torch.Generator().manual_seed(gen)
    m = torch.exp(torch.linspace(-0.5, 0.5, n) * math.log(mass_ratio))
    m = m[torch.randperm(n, generator=g)]
    k = 0.5 + 1.5 * torch.rand(n + 1, generator=g)
    K = torch.diag(k[:-1] + k[1:]) - torch.diag(k[1:-1], 1) - torch.diag(k[1:-1], -1)
    H = torch.block_diag(K, torch.diag(1.0 / m))
    # angular frequencies: sqrt of generalized eigenvalues of (K, M)
    Mh = torch.diag(m ** -0.5)
    w = torch.linalg.eigvalsh(Mh @ K @ Mh).clamp(min=0).sqrt()
    dt = frac * 2 * math.pi / w.max().item()
    J = Jmat(n)
    S = expm(dt * J @ H)
    return H, S, w, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--ntrain", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    mt = re.match(r"chain(\d+)_m([0-9.e+-]+?)_t([0-9.]+?)(?:_s([0-9.]+))?$", a.setting)
    n, ratio, frac = int(mt.group(1)), float(mt.group(2)), float(mt.group(3))
    sq = float(mt.group(4)) if mt.group(4) else 0.0
    J = Jmat(n)
    H, Ss, w, dt = chain_teacher(n, ratio, frac, gen=11)
    g = torch.Generator().manual_seed(12)
    # thermal states: Gibbs measure exp(-x^T H x / 2), covariance H^{-1}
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
        # same physics in other canonical coordinates: x' = A x with a random symplectic A of squeeze e^{sq}
        from symplecticadam import random_unitary_sp, squeeze as sqz
        ga = torch.Generator().manual_seed(99)
        A = random_unitary_sp(n, gen=ga) @ sqz(torch.exp(sq * torch.linspace(-1, 1, n))) @ random_unitary_sp(n, gen=ga)
        Ai = sp_inv(A, J)
        Xtr, Ytr, Xva, Yva, Xte, Yte = [Z @ A.T for Z in (Xtr, Ytr, Xva, Yva, Xte, Yte)]
        Ss = A @ Ss @ Ai
        H = Ai.T @ H @ Ai
    ynorm = (Ytr ** 2).sum(1).mean()
    assert sq == 0 or ynorm > 0  # Euclidean loss in canonical coordinates, normalized once

    layer = SymplecticLinear(n, METHODS[a.method][0], J, bias=False)
    tr = Trainer(layer, a.method, a.lr, 1e-3, J)

    def err(Xs, Ys):
        with torch.no_grad():
            return (((layer(Xs) - Ys) ** 2).sum(1).mean() / ynorm).item()

    hist, best, status = [], dict(val=float("inf")), "ok"
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(ntr, generator=g)
        for i in range(0, ntr, a.batch):
            idx = perm[i:i + a.batch]
            loss = ((layer(Xtr[idx]) - Ytr[idx]) ** 2).sum(1).mean() / ynorm
            loss = loss + tr.extra_loss()
            tr.zero_grad()
            loss.backward()
            tr.step()
        S = layer.matrix()
        if not torch.isfinite(S).all() or S.abs().max() > 1e12:
            status = "non-finite"
            break
        if ep % a.eval_every == 0 or ep == a.epochs:
            va, te = err(Xva, Yva), err(Xte, Yte)
            hist.append(dict(epoch=ep, val=va, test=te, sec=time.time() - t0))
            if va < best["val"]:
                best = dict(val=va, test=te, epoch=ep, S=layer.matrix().detach().clone())
    res = dict(setting=a.setting, method=a.method, lr=a.lr, epochs=a.epochs, status=status, hist=hist,
               dt=dt, omega=w.tolist(), sec=time.time() - t0)
    if "S" in best:
        S = best.pop("S")
        res["best"] = best
        res["rel_param_err"] = (torch.linalg.matrix_norm(S - Ss) / torch.linalg.matrix_norm(Ss)).item()
        res["defect"] = defect(S, J)
        # parameter error in the energy norm: ||(S - S*) x||_H / ||S* x||_H averaged over thermal states
        Hh = torch.linalg.cholesky(H)  # H = Hh Hh^T, ||v||_H = ||Hh^T v||
        res["energy_param_err"] = (((Xte @ (S - Ss).T) @ Hh) ** 2).sum(1).mean().sqrt().item() / \
            (((Xte @ Ss.T) @ Hh) ** 2).sum(1).mean().sqrt().item()
        # long rollouts from thermal test states: relative error (energy norm) and energy error vs horizon
        x0 = Xte[:256]
        xs, xh = x0.clone(), x0.clone()
        E0 = 0.5 * ((x0 @ H) * x0).sum(1)
        roll, energy = {}, {}
        for k in range(1, 10001):
            xs = xs @ Ss.T
            xh = xh @ S.T
            if k in (1, 10, 30, 100, 300, 1000, 3000, 10000):
                e = (((xh - xs) @ Hh) ** 2).sum(1).sqrt() / ((xs @ Hh) ** 2).sum(1).sqrt()
                roll[k] = float(torch.nan_to_num(e, nan=1e12, posinf=1e12).clamp(max=1e12).mean())
                Ek = 0.5 * ((xh @ H) * xh).sum(1)
                energy[k] = float(torch.nan_to_num((Ek - E0).abs() / E0, nan=1e12, posinf=1e12).clamp(max=1e12).mean())
        res["rollout"], res["energy"] = roll, energy
        # spectral radius of the learned map (1 for an exactly stable symplectic map)
        res["spectral_radius"] = torch.linalg.eigvals(S).abs().max().item()
    json.dump(res, open(a.out, "w"))
    print(json.dumps({k: v for k, v in res.items() if k not in ("hist", "omega")}))


if __name__ == "__main__":
    main()
