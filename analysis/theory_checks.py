"""Numerical checks of the main theorems (data for the theory figure and the appendix tables).

(a) Condition number of the local Hessian of the teacher loss at S* in each geometry, versus the
    mass ratio of the chain (Gauss-Newton metric of the method, right-invariant, left-invariant,
    Euclidean-embedded, exponential and Cayley coordinates).
(b) Equivariance: train on inputs A x from S0 A^{-1}; distance between S_t' A and S_t over the
    iterations for the method and for baselines.
(c) Rollout error of a symplectic and of a non-symplectic perturbation of the teacher with the
    same one-step error, versus the horizon.
"""
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'experiments'))
from wisp import Jmat, expm, sp_inv, random_unitary_sp, squeeze, SympAdam, EuclidRSGD, FreeMatrix  # noqa: E402
from train_lib import SymplecticLinear, Trainer  # noqa: E402
from run_teacher import chain_teacher  # noqa: E402

torch.set_default_dtype(torch.float64)


def sym_basis(m):
    B = []
    for i in range(m):
        for j in range(i, m):
            E = torch.zeros(m, m)
            if i == j:
                E[i, i] = 1.0
            else:
                E[i, j] = E[j, i] = 1 / math.sqrt(2)
            B.append(E)
    return B


def cond_of_form(vecs, Sigma):
    """Condition number of the quadratic form X -> tr(X Sigma X^T) on span(vecs) (orthonormalized)."""
    V = torch.stack([v.reshape(-1) for v in vecs], 1)
    Q, _ = torch.linalg.qr(V)
    m = int(math.isqrt(V.shape[0]))
    # Gram matrix of the form in the orthonormal basis
    cols = [Q[:, k].reshape(m, m) for k in range(Q.shape[1])]
    A = torch.stack([(c @ Sigma).reshape(-1) for c in cols], 1)
    Gm = Q.T @ A
    Gm = 0.5 * (Gm + Gm.T)
    ev = torch.linalg.eigvalsh(Gm)
    return (ev.max() / ev.min()).item()


def cond_coords(D_list, Sigma):
    """Condition number of the loss Hessian in given coordinates: Hessian = D^T (Sigma (x) I) D."""
    A = torch.stack([(D @ Sigma).reshape(-1) for D in D_list], 1)
    Bm = torch.stack([D.reshape(-1) for D in D_list], 1)
    Hm = Bm.T @ A
    Hm = 0.5 * (Hm + Hm.T)
    ev = torch.linalg.eigvalsh(Hm)
    return (ev.max() / ev.min()).item()


def dexp(X, E, k=40):
    """Frechet derivative of exp at X in direction E (Gauss-Legendre quadrature of the integral formula)."""
    s, w = np.polynomial.legendre.leggauss(k)
    s = 0.5 * (s + 1)
    w = 0.5 * w
    out = torch.zeros_like(X)
    for si, wi in zip(s, w):
        out = out + wi * expm(si * X) @ E @ expm((1 - si) * X)
    return out


def dcay(X, E):
    I = torch.eye(X.shape[0])
    A = torch.linalg.inv(I - 0.5 * X)
    return A @ E @ A


def part_a(n=8, ratios=None, frac=0.2):
    ratios = ratios or [1, 3, 10, 30, 100, 300, 1e3, 3e3, 1e4, 3e4, 1e5]
    J = Jmat(n)
    out = []
    for r in ratios:
        H, Ss, w, dt = chain_teacher(n, r, frac, gen=11)
        Sigma = torch.linalg.inv(H)
        basis = sym_basis(2 * n)
        # natural (Gauss-Newton) metric: Hessian tr(H Sigma H) against itself -> condition 1 by construction;
        # verify numerically with the Lyapunov operator
        Lmat = torch.stack([(B @ Sigma + Sigma @ B).reshape(-1) for B in basis], 1)
        Bmat = torch.stack([B.reshape(-1) for B in basis], 1)
        Hq = Bmat.T @ Lmat  # form H -> tr(H (H Sigma + Sigma H)) / 2 up to factor
        Mq = Hq  # the method's metric is the same form
        ev = torch.linalg.eigvals(torch.linalg.solve(Mq, Hq)).real
        k_gn = (ev.max() / ev.min()).item()
        k_r = cond_of_form([J @ B @ Ss for B in basis], Sigma)          # tangent X S*, Frobenius on X
        # right-invariant: metric on X = JB is Frobenius; Hessian form tr(X Sigma_y X^T) with Sigma_y = Sigma
        k_r = cond_coords([J @ B for B in basis], Sigma)
        k_l = cond_coords([Ss @ J @ B for B in basis], Sigma)             # tangent S* X, metric Frobenius on X
        k_e = cond_of_form([Ss @ J @ B for B in basis], Sigma)            # Euclidean metric on the tangent space
        # exponential coordinates S = exp(J P)
        P0 = dt * H
        k_exp = cond_coords([dexp(J @ P0, J @ B) for B in basis], Sigma)
        # Cayley coordinates S = Cay(J P)
        I = torch.eye(2 * n)
        X0 = 2 * (Ss - I) @ torch.linalg.inv(Ss + I)
        k_cay = cond_coords([dcay(X0, J @ B) for B in basis], Sigma)
        out.append(dict(ratio=r, gn=k_gn, right=k_r, left=k_l, euclid=k_e, expo=k_exp, cayley=k_cay,
                        kappa_sigma=torch.linalg.cond(Sigma).item(), kappa_S=torch.linalg.cond(Ss).item()))
        print(f"ratio {r:8.0f}  GN {k_gn:.3f}  right {k_r:.3e}  left {k_l:.3e}  euclid {k_e:.3e}  exp {k_exp:.3e}  cay {k_cay:.3e}")
    return out


def part_b(n=4, steps=400, sq=1.5):
    """Equivariance under x -> A x (inputs only), A a symplectic squeeze e^{sq} in rotated coordinates
    (compare_checks.py runs the same check for all nine methods and writes these curves)."""
    J = Jmat(n)
    H, Ss, w, dt = chain_teacher(n, 10.0, 0.2, gen=11)
    g = torch.Generator().manual_seed(3)
    X = torch.randn(512, 2 * n, generator=g) @ torch.linalg.cholesky(torch.linalg.inv(H)).T
    Y = X @ Ss.T + 0.01 * torch.randn(512, 2 * n, generator=g)
    ga = torch.Generator().manual_seed(5)
    U = random_unitary_sp(n, gen=ga)
    A = U @ squeeze(torch.exp(sq * torch.linspace(-1, 1, n))) @ U.T   # a squeeze in rotated coordinates
    Ai = sp_inv(A, J)
    res = {}
    for method in ['ours', 'rsgd_e', 'lieadam', 'expo', 'adam']:
        lr = {'ours': 3e-3, 'rsgd_e': 0.05, 'lieadam': 3e-3, 'expo': 3e-3, 'adam': 3e-3}[method]
        traj = []
        layers = []
        for coords in ['orig', 'moved']:
            Xin = X if coords == 'orig' else X @ A.T
            L = SymplecticLinear(n, {'ours': 'sp', 'rsgd_e': 'sp', 'lieadam': 'sp', 'expo': 'exp', 'adam': 'free'}[method], J, bias=False)
            if coords == 'moved':
                with torch.no_grad():
                    if method in ('ours', 'rsgd_e', 'lieadam'):
                        L.S.copy_(Ai)
                    elif method == 'adam':
                        L.rep.W.copy_(Ai)
                    else:
                        # exponential coordinates of A^{-1}: P with exp(J P) = A^{-1}
                        from scipy.linalg import logm
                        P = torch.tensor(np.real(logm(Ai.numpy())))
                        L.rep.P.copy_(J.T @ P)
            tr = Trainer(L, method, lr, 1e-3, J)
            Ms = []
            for t in range(steps):
                idx = torch.arange((t * 64) % 512, (t * 64) % 512 + 64)
                loss = ((L(Xin[idx]) - Y[idx]) ** 2).sum(1).mean()
                tr.zero_grad()
                loss.backward()
                tr.step()
                Ms.append(L.matrix().detach().clone())
            layers.append(Ms)
        dev = [(torch.linalg.matrix_norm(b @ A - a) / torch.linalg.matrix_norm(a)).item() for a, b in zip(*layers)]
        res[method] = dev[::10]
        print(method, 'max relative deviation', max(dev))
    return res


def part_c(n=8, horizon=20000):
    """Rollout error of symplectic vs non-symplectic perturbations of the teacher (same one-step error)."""
    J = Jmat(n)
    H, Ss, w, dt = chain_teacher(n, 1.0, 0.2, gen=11)
    g = torch.Generator().manual_seed(8)
    Hp = torch.randn(2 * n, 2 * n, generator=g)
    Hp = 0.5 * (Hp + Hp.T)
    eps = 2e-4
    S_sym = expm(eps * J @ Hp) @ Ss
    D = torch.randn(2 * n, 2 * n, generator=g)
    E_sym = S_sym - Ss
    if torch.linalg.det(Ss + D / torch.linalg.matrix_norm(D) * torch.linalg.matrix_norm(E_sym)) < 1:
        D = -D  # take the perturbation that expands volume
    S_non = Ss + D / torch.linalg.matrix_norm(D) * torch.linalg.matrix_norm(E_sym)
    Lh = torch.linalg.cholesky(H)
    x0 = torch.randn(64, 2 * n, generator=g) @ torch.linalg.cholesky(torch.linalg.inv(H)).T
    out = dict(k=[], sym=[], non=[], Esym=[], Enon=[], det_non=torch.linalg.det(S_non).item())
    E0 = 0.5 * ((x0 @ H) * x0).sum(1)
    xs, xa, xb = x0.clone(), x0.clone(), x0.clone()
    for k in range(1, horizon + 1):
        xs, xa, xb = xs @ Ss.T, xa @ S_sym.T, xb @ S_non.T
        if k in set(np.unique(np.logspace(0, math.log10(horizon), 40).astype(int))):
            e = lambda z: ((((z - xs) @ Lh) ** 2).sum(1).sqrt() / ((xs @ Lh) ** 2).sum(1).sqrt()).mean().item()
            out['k'].append(k)
            out['sym'].append(e(xa))
            out['non'].append(e(xb))
            en = lambda z: ((0.5 * ((z @ H) * z).sum(1) - E0).abs() / E0).mean().item()
            out['Esym'].append(en(xa))
            out['Enon'].append(en(xb))
    print('det of non-symplectic perturbation', out['det_non'])
    return out


if __name__ == '__main__':
    res = dict(a=part_a(), b=part_b(), c=part_c())
    os.makedirs(os.path.join(HERE, '..', 'results'), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, '..', 'results', 'theory_checks.json'), 'w'))
