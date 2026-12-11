"""Measured properties of the nine methods (the comparison table of the experiments).

(1) Constraint defect ||S^T J S - J||_F of the final weight, chain with mass ratio 1e4 and tau = 0.1
    (best step size by validation error; read from the run records).
(2) Equivariance gap: train on inputs A x from S_1 A^{-1} and on x from S_1 = I with the same batches;
    largest relative distance ||S'_t A - S_t||_F / ||S_t||_F over 400 steps (n = 4, squeeze 1.5).
(3) Condition number of the loss Hessian at the teacher (n = 8, mass ratio 1e4, tau = 0.2) in the
    coordinates or metric in which each method takes its steps (nonzero eigenvalues for the redundant
    triangular coordinates).
"""
import gzip
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'experiments'))
sys.path.insert(0, HERE)
from wisp import Jmat, expm, sp_inv, random_unitary_sp, squeeze  # noqa: E402
from wisp.params import TriParam  # noqa: E402
from train_lib import SymplecticLinear, Trainer  # noqa: E402
from run_teacher import chain_teacher  # noqa: E402
from theory_checks import sym_basis, cond_of_form, cond_coords, dexp, dcay  # noqa: E402

torch.set_default_dtype(torch.float64)
METHODS = ['adam', 'penalty', 'cayley', 'expo', 'tri', 'rsgd_l', 'lieadam', 'rsgd_e', 'ours']
REP = {'adam': 'free', 'penalty': 'free', 'cayley': 'cayley', 'expo': 'exp', 'tri': 'tri',
       'rsgd_l': 'sp', 'lieadam': 'sp', 'rsgd_e': 'sp', 'ours': 'sp'}
LR = {'adam': 3e-3, 'penalty': 3e-3, 'cayley': 3e-3, 'expo': 3e-3, 'tri': 3e-3,
      'rsgd_l': 1e-3, 'lieadam': 3e-3, 'rsgd_e': 0.05, 'ours': 3e-3}


def defects():
    runs = {}
    path = os.path.join(HERE, '..', 'results', 'chains_exact.jsonl.gz')
    for line in gzip.open(path, 'rt'):
        r = json.loads(line)
        if r['setting'] != 'chain8_m1e4_t0.1' or 'best' not in r or not math.isfinite(r['best']['val']):
            continue
        k = r['method']
        if k not in runs or r['best']['val'] < runs[k]['best']['val']:
            runs[k] = r
    return {k: runs[k]['defect'] for k in METHODS}


def fit_tri(target, n, nfac=6, iters=4000):
    """Coordinates of the triangular parametrization that represent `target` (least squares)."""
    m = TriParam(n, nfac)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        m.P.copy_(0.01 * torch.randn(m.P.shape, generator=g))
    opt = torch.optim.LBFGS(m.parameters(), lr=1, max_iter=iters, tolerance_grad=1e-15, tolerance_change=1e-18,
                            history_size=50, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = ((m() - target) ** 2).sum()
        loss.backward()
        return loss
    for _ in range(5):
        opt.step(closure)
    err = (m() - target).norm().item() / target.norm().item()
    return m, err


def equivariance(n=4, steps=400, sq=1.5):
    J = Jmat(n)
    H, Ss, w, dt = chain_teacher(n, 10.0, 0.2, gen=11)
    g = torch.Generator().manual_seed(3)
    X = torch.randn(512, 2 * n, generator=g) @ torch.linalg.cholesky(torch.linalg.inv(H)).T
    Y = X @ Ss.T + 0.01 * torch.randn(512, 2 * n, generator=g)
    ga = torch.Generator().manual_seed(5)
    U = random_unitary_sp(n, gen=ga)
    A = U @ squeeze(torch.exp(sq * torch.linspace(-1, 1, n))) @ U.T   # a squeeze in rotated coordinates
    Ai = sp_inv(A, J)
    I = torch.eye(2 * n)
    out, fit_err, curves = {}, {}, {}
    for method in METHODS:
        layers = []
        for coords in ['orig', 'moved']:
            Xin = X if coords == 'orig' else X @ A.T
            L = SymplecticLinear(n, REP[method], J, bias=False)
            if coords == 'moved':
                with torch.no_grad():
                    if REP[method] == 'sp':
                        L.S.copy_(Ai)
                    elif REP[method] == 'free':
                        L.rep.W.copy_(Ai)
                    elif REP[method] == 'exp':
                        from scipy.linalg import logm
                        L.rep.P.copy_(J.T @ torch.tensor(np.real(logm(Ai.numpy()))))
                    elif REP[method] == 'cayley':
                        Xc = 2 * (Ai - I) @ torch.linalg.inv(Ai + I)
                        L.rep.P.copy_(J.T @ Xc)
                    else:
                        m, err = fit_tri(Ai, n)
                        fit_err[method] = err
                        L.rep.P.copy_(m.P.detach())
                fit_err.setdefault(method, (L.matrix() - Ai).norm().item() / Ai.norm().item())
            tr = Trainer(L, method, LR[method], 1e-3, J)
            Ms = []
            for t in range(steps):
                idx = torch.arange((t * 64) % 512, (t * 64) % 512 + 64)
                loss = ((L(Xin[idx]) - Y[idx]) ** 2).sum(1).mean() + tr.extra_loss()
                tr.zero_grad()
                loss.backward()
                tr.step()
                Ms.append(L.matrix().detach().clone())
            layers.append(Ms)
        dev = [(torch.linalg.matrix_norm(b @ A - a) / torch.linalg.matrix_norm(a)).item() for a, b in zip(*layers)]
        out[method] = max(dev)
        curves[method] = dev[::10]
        print(f'{method:8s} equivariance gap {out[method]:.3e}  (initial representation error {fit_err[method]:.1e})')
    return out, fit_err, curves


def conditioning(n=8, ratio=1e4, frac=0.2):
    J = Jmat(n)
    H, Ss, w, dt = chain_teacher(n, ratio, frac, gen=11)
    Sigma = torch.linalg.inv(H)
    basis = sym_basis(2 * n)
    m2 = 2 * n
    full = []
    for i in range(m2):
        for j in range(m2):
            E = torch.zeros(m2, m2)
            E[i, j] = 1.0
            full.append(E)
    k = {}
    k['adam'] = cond_coords(full, Sigma)
    # penalty: q(V) = tr(V Sigma V^T) + lam ||V^T J S + S^T J V||^2 at S = S*, lam = 1 (loss scaled as in training)
    lam = 1.0
    A1 = torch.stack([(E @ Sigma).reshape(-1) for E in full], 1)
    B1 = torch.stack([E.reshape(-1) for E in full], 1)
    Hf = B1.T @ A1
    P = torch.stack([(E.T @ J @ Ss + Ss.T @ J @ E).reshape(-1) for E in full], 1)
    Hp = Hf + lam * P.T @ P
    ev = torch.linalg.eigvalsh(0.5 * (Hp + Hp.T))
    k['penalty'] = (ev.max() / ev.min()).item()
    P0 = dt * H
    k['expo'] = cond_coords([dexp(J @ P0, J @ B) for B in basis], Sigma)
    I = torch.eye(m2)
    X0 = 2 * (Ss - I) @ torch.linalg.inv(Ss + I)
    k['cayley'] = cond_coords([dcay(X0, J @ B) for B in basis], Sigma)
    k['rsgd_l'] = k['lieadam'] = cond_coords([Ss @ J @ B for B in basis], Sigma)
    k['rsgd_e'] = cond_of_form([Ss @ J @ B for B in basis], Sigma)
    k['ours'] = 1.0   # Gauss-Newton metric equals the Hessian (checked in theory_checks.part_a)
    # triangular coordinates: Jacobian of the parametrization at a representation of S*
    m, err = fit_tri(Ss, n)
    print('triangular representation error of the teacher', err)
    theta = m.P.detach().clone().requires_grad_(True)

    # Jacobian w.r.t. the symmetric coordinates of each factor
    nf = m.P.shape[0]
    iu = torch.triu_indices(n, n)
    cols = []
    for f in range(nf):
        for a, b in zip(iu[0].tolist(), iu[1].tolist()):
            E = torch.zeros(nf, n, n)
            E[f, a, b] = 1.0
            E[f, b, a] = 1.0
            cols.append(E)
    def fwd(Pf):
        mm = TriParam(n, nf)
        with torch.no_grad():
            mm.P.copy_(Pf)
        return mm()
    base = m.P.detach()
    Jac = []
    for E in cols:
        h = 1e-6
        Jac.append(((fwd(base + h * E) - fwd(base - h * E)) / (2 * h)).reshape(-1))
    Jac = torch.stack(Jac, 1)
    # Hessian of tr((S - S*) Sigma (S - S*)^T) in these coordinates: Jac^T (I kron Sigma) Jac (row-major vec)
    Kron = torch.tensor(np.kron(np.eye(m2), Sigma.numpy()))
    Ht = Jac.T @ Kron @ Jac
    ev = torch.linalg.eigvalsh(0.5 * (Ht + Ht.T))
    nz = ev[ev > ev.max() * 1e-10]
    k['tri'] = (nz.max() / nz.min()).item()
    print('triangular coordinates: %d of %d eigenvalues nonzero' % (len(nz), len(ev)))
    for key in METHODS:
        print(f'{key:8s} kappa {k[key]:.3e}')
    return k, err


ROW_ORDER = ['adam', 'penalty', 'cayley', 'expo', 'tri', 'rsgd_l', 'lieadam', 'rsgd_e', 'ours']


def sci(x):
    """Two significant digits; scientific notation outside [0.01, 10)."""
    if x == 1:
        return '$1$'
    if 0.01 <= x < 10:
        return f'${x:.2f}$'
    e = int(math.floor(math.log10(x)))
    m = x / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f'${m:.1f}{{\\times}}10^{{{e}}}$'


def write_rows(D):
    """LaTeX rows of the comparison table (methods as columns) in results/tables/compare_rows.tex."""
    rows = [('Defect', D['defect']), ('Gap', D['equivariance']), (r'$\kappa$ at $S_\star$', D['kappa'])]
    out = [name + ' & ' + ' & '.join(sci(v[m]) for m in ROW_ORDER) + r'\\' for name, v in rows]
    os.makedirs(os.path.join(HERE, '..', 'results', 'tables'), exist_ok=True)
    open(os.path.join(HERE, '..', 'results', 'tables', 'compare_rows.tex'), 'w').write('\n'.join(out) + '\n')
    print('| | ' + ' | '.join(ROW_ORDER) + ' |')
    print('| :-- |' + ' :--: |' * len(ROW_ORDER))
    for name, v in rows:
        print(f'| {name} | ' + ' | '.join(f'{v[m]:.2g}' for m in ROW_ORDER) + ' |')


if __name__ == '__main__':
    out_path = os.path.join(HERE, '..', 'results', 'compare_checks.json')
    if '--rows' in sys.argv:   # only rebuild the table rows from the shipped measurements
        write_rows(json.load(open(out_path)))
        raise SystemExit(0)
    d = defects()
    for key in METHODS:
        print(f'{key:8s} defect {d[key]:.3e}')
    eq, fit_err, curves = equivariance()
    # the theory figure (panel b) shows the same runs
    tc_path = os.path.join(HERE, '..', 'results', 'theory_checks.json')
    tc = json.load(open(tc_path))
    tc['b'] = curves
    json.dump(tc, open(tc_path, 'w'))
    kap, tri_err = conditioning()
    D = dict(defect=d, equivariance=eq, kappa=kap, fit_err=fit_err, tri_teacher_err=tri_err)
    json.dump(D, open(out_path, 'w'), indent=1)
    write_rows(D)
