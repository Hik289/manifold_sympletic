"""Numerical checks of identities and bounds of the theory (random instances); writes the LaTeX rows to
results/tables/checks_rows.tex and prints a Markdown table."""
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'experiments'))
from symplecticadam import Jmat, expm, proj_sp, sp_inv, defect, random_sym, random_unitary_sp, squeeze  # noqa: E402
from symplecticadam.optim import _lyap_solve  # noqa: E402
from run_teacher import chain_teacher  # noqa: E402

torch.set_default_dtype(torch.float64)
g = torch.Generator().manual_seed(2027)
TRIALS = 200


def rand_sp(n, scale=0.8):
    J = Jmat(n)
    return expm(J @ random_sym(2 * n, scale, gen=g)) @ random_unitary_sp(n, gen=g)


def rows():
    out = []
    # 1. projection onto the Lie algebra
    e1 = e2 = 0.0
    for _ in range(TRIALS):
        n = int(torch.randint(1, 6, (1,), generator=g))
        J = Jmat(n)
        A = torch.randn(2 * n, 2 * n, generator=g)
        P = proj_sp(A, J)
        e1 = max(e1, (torch.linalg.matrix_norm(proj_sp(P, J) - P) / torch.linalg.matrix_norm(P)).item())
        H = random_sym(2 * n, gen=g)
        e2 = max(e2, abs(torch.sum((A - P) * (J @ H)).item()) / (torch.linalg.matrix_norm(A) * torch.linalg.matrix_norm(H)).item())
    out.append((r'$\Pi$ is idempotent; $A-\Pi(A)\perp\spa(2n)$', r'\Cref{lem:c-proj}', max(e1, e2)))
    # 2. geodesics and canonical updates stay symplectic
    e = 0.0
    for _ in range(TRIALS):
        n = int(torch.randint(1, 6, (1,), generator=g))
        J = Jmat(n)
        S = rand_sp(n)
        X = J @ random_sym(2 * n, 0.5, gen=g)
        for T in (expm(X - X.T) @ expm(X.T) @ S, expm(-X) @ S):
            e = max(e, defect(T, J))
    out.append((r'$e^{X-X^\top}e^{X^\top}S$ and $e^{-JU}S$ lie in $\Sp(2n)$', r'\Cref{cor:d-right-geodesic,thm:f-symplectic}', e))
    # 3. Lyapunov solve
    e = 0.0
    for _ in range(TRIALS):
        m = 2 * int(torch.randint(1, 6, (1,), generator=g))
        L = torch.randn(m, m, generator=g)
        C = L @ L.T + 1e-2 * torch.eye(m)
        F = random_sym(m, gen=g)
        H = _lyap_solve(C, 2 * F)
        e = max(e, (torch.linalg.matrix_norm(H @ C + C @ H - 2 * F) / torch.linalg.matrix_norm(F)).item())
    out.append((r'$\widetilde HC+C\widetilde H=2F$ (eigenvector formula)', r'\Cref{thm:f-natural}', e))
    # 4. bounds of the natural Hamiltonian
    worst = 0.0
    for _ in range(TRIALS):
        m = 2 * int(torch.randint(1, 6, (1,), generator=g))
        L = torch.randn(m, m, generator=g)
        C = L @ L.T + 1e-2 * torch.eye(m)
        F = random_sym(m, gen=g)
        H = _lyap_solve(C, 2 * F)
        ev = torch.linalg.eigvalsh(C)
        r1 = torch.linalg.matrix_norm(H).item() / (torch.linalg.matrix_norm(F).item() / ev.min().item())
        r2 = (torch.linalg.matrix_norm(F).item() ** 2 / ev.max().item()) / torch.sum(F * H).item()
        worst = max(worst, r1, r2)
    out.append((r'$\fnorm{\widetilde H}\le\fnorm F/\lambda_{\min}(C)$, $\inner F{\widetilde H}\ge\fnorm F^2/\lambda_{\max}(C)$',
                r'\Cref{lem:f-hbound,lem:f-descent-dir}', worst, 'ratio'))
    # 5. squeeze step bound
    worst = 0.0
    for _ in range(TRIALS):
        n = int(torch.randint(1, 6, (1,), generator=g))
        J = Jmat(n)
        S = rand_sp(n, 1.5)
        U = random_sym(2 * n, gen=g)
        Up = 0.5 * (U + J @ U @ J)
        eta = float(torch.rand(1, generator=g)) * 0.5
        s0 = torch.log(torch.linalg.svdvals(S))
        s1 = torch.log(torch.linalg.svdvals(expm(-eta * J @ U) @ S))
        worst = max(worst, (s1 - s0).abs().max().item() / (eta * torch.linalg.matrix_norm(Up, ord=2).item()))
    out.append((r'$|\Delta\log\sigma_i|\le\eta\opnorm{U_\pp}$ for one canonical step', r'\Cref{thm:e-squeeze-step}', worst, 'ratio'))
    # 6. thermal stationarity and Gauss-Newton exactness at the teacher
    e = 0.0
    kap = 0.0
    for r in [1, 1e2, 1e4]:
        H, Ss, w, dt = chain_teacher(8, r, 0.2, gen=11)
        Sig = torch.linalg.inv(H)
        e = max(e, (torch.linalg.matrix_norm(Ss @ Sig @ Ss.T - Sig) / torch.linalg.matrix_norm(Sig)).item())
    out.append((r'$S_\star\Sigma S_\star^\top=\Sigma$ for chains with mass ratio $1,10^2,10^4$', r'\Cref{lem:h-stationary}', e))
    th = json.load(open(os.path.join(HERE, '..', 'results', 'theory_checks.json')))
    kap = max(abs(x['gn'] - 1.0) for x in th['a'])
    out.append((r'condition number of $f$ at $S_\star$ in the metric of \our{} equals $1$ (11 mass ratios)',
                r'\Cref{thm:h-gauss-newton}', kap))
    dev = max(th['b']['ours'])
    out.append((r'equivariance under $x\mapsto Ax$ (400 steps, squeeze $e^{1.5}$)', r'\Cref{thm:f-equivariance}', dev))
    # 7. local rate of the full-batch natural step
    worst = 0.0
    n = 8
    J = Jmat(n)
    for r in [1, 1e2, 1e4]:
        H, Ss, w, dt = chain_teacher(n, r, 0.2, gen=11)
        Sig = torch.linalg.inv(H)
        for eta in [0.1, 0.25]:
            A = random_sym(2 * n, gen=g)
            S = expm(1e-4 * J @ A) @ Ss
            prev = None
            for t in range(4):
                G = 2 * (S - Ss) @ Sig
                F = 0.5 * (J.T @ G @ S.T + (J.T @ G @ S.T).T)
                Ht = _lyap_solve(S @ Sig @ S.T, 2 * F)
                S = expm(-eta * J @ (0.5 * (Ht + Ht.T))) @ S
                err = torch.linalg.matrix_norm((S - Ss) @ torch.linalg.cholesky(Sig)).item()
                if prev is not None:
                    worst = max(worst, abs(err / prev - (1 - 2 * eta)))
                prev = err
    out.append((r'local contraction factor $1-2\eta$ of full-batch \our{} ($\eta=0.1,0.25$; three mass ratios)',
                r'\Cref{thm:h-local-rate}', worst))
    # 8. determinant lower bound for non-symplectic maps: sup_x0 e_k = ||H^{1/2}(S^k - S*^k)H^{-1/2}||_2
    worst = 0.0
    for r in [1, 1e2, 1e4]:
        H, Ss, w, dt = chain_teacher(8, r, 0.2, gen=11)
        Hh = torch.linalg.cholesky(H)  # H = Hh Hh^T
        for _ in range(20):
            S = Ss @ (torch.eye(16) + 2e-3 * torch.randn(16, 16, generator=g))
            d = abs(torch.linalg.det(S).item())
            for k in (10, 100, 1000):
                lb = abs(d ** (k / 16) - 1)
                D = torch.linalg.matrix_power(S, k) - torch.linalg.matrix_power(Ss, k)
                sup = torch.linalg.matrix_norm(Hh.T @ D @ torch.linalg.inv(Hh.T), ord=2).item()
                worst = max(worst, lb / sup)
    out.append((r'$\sup_{x_0}e_k(S;x_0)\ge\bigl|\lvert\det S\rvert^{k/2n}-1\bigr|$ for perturbed chain maps ($k=10,10^2,10^3$)',
                r'\Cref{thm:i-nonsymplectic}', worst, 'ratio'))
    return out


def fmt(v, kind='err'):
    if kind == 'ratio':
        return f'{v:.3f}'
    if v == 0:
        return '$0$'
    e = int(math.floor(math.log10(v)))
    return f'${v / 10 ** e:.1f}{{\\times}}10^{{{e}}}$'


if __name__ == '__main__':
    lines = []
    print('| Identity or bound | Result | Value |')
    print('| :-- | :-- | :-- |')
    for row in rows():
        text, ref, val = row[:3]
        kind = row[3] if len(row) > 3 else 'err'
        col = 'max.\\ ratio' if kind == 'ratio' else 'max.\\ error'
        lines.append(f'{text} & {ref} & {fmt(val, kind)}\\\\')
        print('| ' + ' | '.join(c.replace('|', '\\|') for c in (text, ref, fmt(val, kind))) + ' |')
    os.makedirs(os.path.join(HERE, '..', 'results', 'tables'), exist_ok=True)
    open(os.path.join(HERE, '..', 'results', 'tables', 'checks_rows.tex'), 'w').write('\n'.join(lines) + '\n')
