"""Optimizers for parameters constrained to the real symplectic group Sp(2n).

Every optimizer reads the Euclidean gradient p.grad of a 2n x 2n parameter p whose value is
symplectic and writes a new symplectic value into p.data.
"""
import math
import torch
from .sp import proj_sp, tr, geo_left, geo_right, cayley, expm, sp_inv, cartan_split


class SympAdam:
    """Adam in the Lie algebra sp(2n) of the symplectic group.

    side      'right': right-invariant metric, gradient X = Pi(G S^T), step S <- Geo_R(S, -lr U)
              'left' : left-invariant metric,  gradient X = Pi(S^T G), step S <- Geo_L(S, -lr U)
    moment2   'split' : one second moment for the rotation part k and one for the squeeze part p
              'scalar': one second moment for the whole matrix
              'elem'  : entrywise second moment in the coordinates H = J^T X (not U(n)-equivariant)
              'none'  : no second moment (Riemannian SGD with momentum)
    step      'geodesic' (exact closed-form geodesic), 'cayley', or 'exp' (group exponential)
    """

    def __init__(self, params, J, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, side="right",
                 moment2="split", step="geodesic", precond=None, beta_c=0.99, damping=1e-3):
        self.params = list(params)
        self.J, self.lr, self.b1, self.b2, self.eps = J, lr, betas[0], betas[1], eps
        self.side, self.moment2, self.stepkind = side, moment2, step
        self.precond, self.beta_c, self.damping = precond, beta_c, damping
        self.state = [dict(t=0) for _ in self.params]
        n2 = J.shape[0]
        n = n2 // 2
        self.dk, self.dp = n * n, n * n + n  # dimensions of k = u(n) and p

    @torch.no_grad()
    def observe(self, i, x):
        """Record the inputs x (batch x 2n) of symplectic parameter i (exponential moving average of x x^T)."""
        st = self.state[i]
        C = tr(x) @ x / x.shape[0]
        if "Cin" not in st:
            st["Cin"], st["nc"] = torch.zeros_like(C), 0
        st["Cin"].mul_(self.beta_c).add_(C, alpha=1 - self.beta_c)
        st["nc"] += 1

    @torch.no_grad()
    def precondition(self, st, S, X):
        """Natural direction in sp(2n) for the output-covariance metric <N,N> = tr(N C N^T), C = S Cin S^T.

        With X = J K and N = J H the condition Pi(N C) = X is the Lyapunov equation H C + C H = 2 K.
        """
        if self.precond is None or "Cin" not in st:
            return X
        Cin = st["Cin"] / (1 - self.beta_c ** st["nc"])
        C = S @ Cin @ tr(S)
        C = 0.5 * (C + tr(C))
        C = C + self.damping * torch.trace(C) / C.shape[0] * torch.eye(C.shape[0], dtype=C.dtype, device=C.device)
        K = tr(self.J) @ X
        K = 0.5 * (K + tr(K))
        H = _lyap_solve(C, 2.0 * K)
        H = 0.5 * (H + tr(H))
        return self.J @ H

    @torch.no_grad()
    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def trivialize(self, S, G):
        return proj_sp(tr(S) @ G, self.J) if self.side == "left" else proj_sp(G @ tr(S), self.J)

    @torch.no_grad()
    def direction(self, st, X):
        b1, b2, eps = self.b1, self.b2, self.eps
        st["t"] += 1
        t = st["t"]
        if "m" not in st:
            st["m"] = torch.zeros_like(X)
        st["m"].mul_(b1).add_(X, alpha=1 - b1)
        mhat = st["m"] / (1 - b1 ** t)
        if self.moment2 == "none":
            return mhat
        if self.moment2 == "scalar":
            st["v"] = b2 * st.get("v", 0.0) + (1 - b2) * float((X * X).sum()) / (self.dk + self.dp)
            return mhat / (math.sqrt(st["v"] / (1 - b2 ** t)) + eps)
        if self.moment2 == "split":
            xk, xp = cartan_split(X)
            st["vk"] = b2 * st.get("vk", 0.0) + (1 - b2) * float((xk * xk).sum()) / self.dk
            st["vp"] = b2 * st.get("vp", 0.0) + (1 - b2) * float((xp * xp).sum()) / self.dp
            mk, mp = cartan_split(mhat)
            return mk / (math.sqrt(st["vk"] / (1 - b2 ** t)) + eps) + \
                mp / (math.sqrt(st["vp"] / (1 - b2 ** t)) + eps)
        if self.moment2 == "elem":
            H = tr(self.J) @ X
            if "vH" not in st:
                st["vH"] = torch.zeros_like(H)
            st["vH"].mul_(b2).add_(H * H, alpha=1 - b2)
            mH = tr(self.J) @ mhat
            return self.J @ (mH / ((st["vH"] / (1 - b2 ** t)).sqrt() + eps))
        raise ValueError(self.moment2)

    @torch.no_grad()
    def move(self, S, A):
        """Move S along -A (A in sp(2n)) with the chosen step map."""
        if self.stepkind == "geodesic":
            return geo_left(S, -A) if self.side == "left" else geo_right(S, -A)
        if self.stepkind == "cayley":
            return S @ cayley(-A) if self.side == "left" else cayley(-A) @ S
        if self.stepkind == "exp":
            return S @ expm(-A) if self.side == "left" else expm(-A) @ S
        raise ValueError(self.stepkind)

    @torch.no_grad()
    def step(self):
        for p, st in zip(self.params, self.state):
            if p.grad is None:
                continue
            X = self.trivialize(p.data, p.grad)
            X = self.precondition(st, p.data, X)
            U = self.direction(st, X)
            p.data.copy_(self.move(p.data, self.lr * U))


def _lyap_solve(M, R):
    """Solve M H + H M = R for symmetric positive definite M (eigendecomposition)."""
    lam, Q = torch.linalg.eigh(M)
    Rt = tr(Q) @ R @ Q
    return Q @ (Rt / (lam.unsqueeze(0) + lam.unsqueeze(1))) @ tr(Q)


class EuclidRSGD:
    """Riemannian SGD with heavy-ball momentum for the Euclidean (embedded) metric on Sp(2n).

    Riemannian gradient = Frobenius projection of G onto T_S Sp = {S J H : H = H^T};
    retraction R_S(xi) = S Cay(S^{-1} xi); momentum is carried over by projection
    (vector transport by projection).  This is the geometry used by Gao, Son, Absil and Stykel.
    """

    def __init__(self, params, J, lr=1e-2, momentum=0.9):
        self.params, self.J, self.lr, self.mom = list(params), J, lr, momentum
        self.buf = [None for _ in self.params]

    @torch.no_grad()
    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def project(self, S, Z):
        A = S @ self.J
        M = tr(A) @ A
        R = tr(A) @ Z
        R = R + tr(R)  # 2 sym(A^T Z)
        H = _lyap_solve(M, R)
        H = 0.5 * (H + tr(H))
        return A @ H

    @torch.no_grad()
    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            S = p.data
            g = self.project(S, p.grad)
            b = g if self.buf[i] is None else self.project(S, self.mom * self.buf[i]) + g
            self.buf[i] = b
            xi = -self.lr * b
            Om = sp_inv(S, self.J) @ xi
            Om = proj_sp(Om, self.J)
            p.data.copy_(S @ cayley(Om))
