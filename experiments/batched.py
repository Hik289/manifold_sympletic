"""Batched versions of every method: K independent copies of one symplectic matrix, one per step size,
trained in lockstep on the same mini-batches.  Each copy follows exactly the update of the unbatched
method (symplecticadam.optim / torch.optim.Adam); only the arithmetic is shared.
"""
import math
import torch
from symplecticadam import Jmat, expm, cayley, sp_inv, proj_sp, cartan_split, tr

METHODS = {
    "adam":     ("free", "adam", {}),
    "penalty":  ("free", "adam", {"penalty": 1.0}),
    "cayley":   ("cayley", "adam", {}),
    "expo":     ("exp", "adam", {}),
    "tri":      ("tri", "adam", {}),
    "rsgd_e":   ("sp", "rsgd_e", {}),
    "rsgd_l":   ("sp", "symp", dict(side="left", moment2="none", step="geodesic")),
    "lieadam":  ("sp", "symp", dict(side="left", moment2="elem", step="cayley")),
    "ours":     ("sp", "symp", dict(side="right", moment2="split", step="exp", precond="lyap")),
    "ours_noprec":  ("sp", "symp", dict(side="right", moment2="split", step="exp")),
    "ours_scalar":  ("sp", "symp", dict(side="right", moment2="scalar", step="exp", precond="lyap")),
    "ours_geo":     ("sp", "symp", dict(side="right", moment2="split", step="geodesic", precond="lyap")),
    "ours_cayley":  ("sp", "symp", dict(side="right", moment2="split", step="cayley", precond="lyap")),
    "ours_nomom":   ("sp", "symp", dict(side="right", moment2="split", step="exp", precond="lyap", b1=0.0)),
    "ours_elem":    ("sp", "symp", dict(side="right", moment2="elem", step="exp", precond="lyap")),
}


def _sym(A):
    return 0.5 * (A + tr(A))


def lyap_solve(M, R):
    """Solve M H + H M = R for SPD M (batched over leading dims)."""
    lam, Q = torch.linalg.eigh(M)
    Rt = tr(Q) @ R @ Q
    return Q @ (Rt / (lam.unsqueeze(-1) + lam.unsqueeze(-2))) @ tr(Q)


class Rep(torch.nn.Module):
    """K copies of a symplectic matrix in a given representation; forward returns (K, 2n, 2n)."""

    def __init__(self, K, n, kind, J, nfac=6, dtype=torch.float64):
        super().__init__()
        self.K, self.n, self.kind, self.J = K, n, kind, J
        I = torch.eye(2 * n, dtype=dtype).expand(K, 2 * n, 2 * n).clone()
        if kind in ("free", "sp"):
            self.P = torch.nn.Parameter(I)
        elif kind in ("cayley", "exp"):
            self.P = torch.nn.Parameter(torch.zeros(K, 2 * n, 2 * n, dtype=dtype))
        elif kind == "tri":
            self.P = torch.nn.Parameter(torch.zeros(K, nfac, n, n, dtype=dtype))

    def forward(self):
        if self.kind in ("free", "sp"):
            return self.P
        if self.kind == "cayley":
            return cayley(self.J @ _sym(self.P))
        if self.kind == "exp":
            return torch.linalg.matrix_exp(self.J @ _sym(self.P))
        n = self.n
        K = self.K
        I = torch.eye(n, dtype=self.P.dtype).expand(K, n, n)
        Z = torch.zeros(K, n, n, dtype=self.P.dtype)
        S = torch.eye(2 * n, dtype=self.P.dtype).expand(K, 2 * n, 2 * n)
        for k in range(self.P.shape[1]):
            A = _sym(self.P[:, k])
            if k % 2 == 0:
                F = torch.cat([torch.cat([I, A], 2), torch.cat([Z, I], 2)], 1)
            else:
                F = torch.cat([torch.cat([I, Z], 2), torch.cat([A, I], 2)], 1)
            S = S @ F
        return S


def _bc(lrs, like):
    return lrs.view(-1, *([1] * (like.dim() - 1)))


class BAdam:
    """torch.optim.Adam (defaults) with one learning rate per copy along dim 0."""

    def __init__(self, p, lrs, betas=(0.9, 0.999), eps=1e-8):
        self.p, self.lrs, self.b1, self.b2, self.eps, self.t = p, lrs, betas[0], betas[1], eps, 0
        self.m = torch.zeros_like(p)
        self.v = torch.zeros_like(p)

    @torch.no_grad()
    def step(self):
        g = self.p.grad
        self.t += 1
        self.m.mul_(self.b1).add_(g, alpha=1 - self.b1)
        self.v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        denom = (self.v.sqrt() / math.sqrt(bc2)).add_(self.eps)
        self.p.sub_(_bc(self.lrs, self.p) / bc1 * self.m / denom)


class BSymp:
    """Batched SympAdam (symplecticadam.optim.SympAdam) for parameters of shape (K, 2n, 2n)."""

    def __init__(self, p, lrs, J, side, moment2, step, precond=None, b1=0.9, b2=0.999, eps=1e-8,
                 beta_c=0.99, damping=1e-3):
        self.p, self.lrs, self.J = p, lrs, J
        self.side, self.moment2, self.stepkind, self.precond = side, moment2, step, precond
        self.b1, self.b2, self.eps, self.beta_c, self.damping = b1, b2, eps, beta_c, damping
        K, m2 = p.shape[0], p.shape[-1]
        n = m2 // 2
        self.dk, self.dp = n * n, n * n + n
        self.t, self.nc = 0, 0
        self.m = torch.zeros_like(p)
        z = torch.zeros(K, 1, 1, dtype=p.dtype)
        self.v, self.vk, self.vp = z.clone(), z.clone(), z.clone()
        self.vH = torch.zeros_like(p)
        self.Cin = torch.zeros(m2, m2, dtype=p.dtype)

    @torch.no_grad()
    def observe(self, x):
        """x: (B, 2n) inputs shared by all copies, or (K, B, 2n) per-copy inputs."""
        C = tr(x) @ x / x.shape[-2]
        if C.dim() == 3 and self.Cin.dim() == 2:
            self.Cin = self.Cin.expand_as(C).clone()
        self.Cin.mul_(self.beta_c).add_(C, alpha=1 - self.beta_c)
        self.nc += 1

    @torch.no_grad()
    def step(self):
        S, G, J = self.p.data, self.p.grad, self.J
        X = proj_sp(tr(S) @ G, J) if self.side == "left" else proj_sp(G @ tr(S), J)
        if self.precond is not None and self.nc > 0:
            Cin = self.Cin / (1 - self.beta_c ** self.nc)
            C = S @ Cin @ tr(S)
            C = _sym(C)
            trc = torch.diagonal(C, dim1=-2, dim2=-1).sum(-1).view(-1, 1, 1)
            C = C + self.damping * trc / C.shape[-1] * torch.eye(C.shape[-1], dtype=C.dtype)
            Kh = _sym(tr(J) @ X)
            H = _sym(lyap_solve(C, 2.0 * Kh))
            X = J @ H
        self.t += 1
        t, b1, b2, eps = self.t, self.b1, self.b2, self.eps
        self.m.mul_(b1).add_(X, alpha=1 - b1)
        mhat = self.m / (1 - b1 ** t)
        if self.moment2 == "none":
            U = mhat
        elif self.moment2 == "scalar":
            self.v = b2 * self.v + (1 - b2) * (X * X).sum((-2, -1), keepdim=True) / (self.dk + self.dp)
            U = mhat / ((self.v / (1 - b2 ** t)).sqrt() + eps)
        elif self.moment2 == "split":
            xk, xp = cartan_split(X)
            self.vk = b2 * self.vk + (1 - b2) * (xk * xk).sum((-2, -1), keepdim=True) / self.dk
            self.vp = b2 * self.vp + (1 - b2) * (xp * xp).sum((-2, -1), keepdim=True) / self.dp
            mk, mp = cartan_split(mhat)
            U = mk / ((self.vk / (1 - b2 ** t)).sqrt() + eps) + mp / ((self.vp / (1 - b2 ** t)).sqrt() + eps)
        else:  # elem
            Hh = tr(J) @ X
            self.vH.mul_(b2).add_(Hh * Hh, alpha=1 - b2)
            mH = tr(J) @ mhat
            U = J @ (mH / ((self.vH / (1 - b2 ** t)).sqrt() + eps))
        A = _bc(self.lrs, U) * U
        if self.stepkind == "geodesic":
            if self.side == "left":
                Snew = S @ expm(-tr(A)) @ expm(-(A - tr(A)))
            else:
                Snew = expm(-(A - tr(A))) @ expm(-tr(A)) @ S
        elif self.stepkind == "cayley":
            Snew = S @ cayley(-A) if self.side == "left" else cayley(-A) @ S
        else:
            Snew = S @ expm(-A) if self.side == "left" else expm(-A) @ S
        self.p.data.copy_(Snew)


class BRSGDe:
    """Batched EuclidRSGD (symplecticadam.optim.EuclidRSGD)."""

    def __init__(self, p, lrs, J, momentum=0.9):
        self.p, self.lrs, self.J, self.mom, self.buf = p, lrs, J, momentum, None

    def project(self, S, Z):
        A = S @ self.J
        M = tr(A) @ A
        R = tr(A) @ Z
        R = R + tr(R)
        H = _sym(lyap_solve(M, R))
        return A @ H

    @torch.no_grad()
    def step(self):
        S = self.p.data
        g = self.project(S, self.p.grad)
        b = g if self.buf is None else self.project(S, self.mom * self.buf) + g
        self.buf = b
        xi = -_bc(self.lrs, b) * b
        Om = proj_sp(sp_inv(S, self.J) @ xi, self.J)
        self.p.data.copy_(S @ cayley(Om))
