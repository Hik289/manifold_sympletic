"""Linear algebra on the real symplectic group Sp(2n) = {S : S^T J S = J}.

Conventions: phase-space vectors are x = (q, p) with q, p in R^n, and
J = [[0, I], [-I, 0]].  The Lie algebra is sp(2n) = {J H : H = H^T}.
"""
import torch


def Jmat(n, dtype=torch.float64, device="cpu"):
    I = torch.eye(n, dtype=dtype, device=device)
    Z = torch.zeros(n, n, dtype=dtype, device=device)
    return torch.cat([torch.cat([Z, I], 1), torch.cat([-I, Z], 1)], 0)


def tr(A):
    return A.transpose(-1, -2)


def proj_sp(A, J):
    """Frobenius-orthogonal projection of a 2n x 2n matrix onto sp(2n)."""
    return 0.5 * (A + J @ tr(A) @ J)


def sp_inv(S, J):
    """Inverse of a symplectic matrix, S^{-1} = J^T S^T J."""
    return -J @ tr(S) @ J


def defect(S, J):
    """Relative symplectic defect ||S^T J S - J||_F / ||J||_F."""
    return (torch.linalg.matrix_norm(tr(S) @ J @ S - J) / torch.linalg.matrix_norm(J)).item()


def expm(A):
    return torch.linalg.matrix_exp(A)


def cayley(A):
    """Cayley transform (I - A/2)^{-1}(I + A/2); maps sp(2n) into Sp(2n)."""
    I = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
    return torch.linalg.solve(I - 0.5 * A, I + 0.5 * A)


def geo_left(S, V):
    """Geodesic of the left-invariant metric <SX,SY>=tr(X^T Y): S e^{V^T} e^{V-V^T}."""
    return S @ expm(tr(V)) @ expm(V - tr(V))


def geo_right(S, X):
    """Geodesic of the right-invariant metric <XS,YS>=tr(X^T Y): e^{X-X^T} e^{X^T} S."""
    return expm(X - tr(X)) @ expm(tr(X)) @ S


def cartan_split(X):
    """sp(2n) = k + p with k = skew part (rotations, u(n)) and p = symmetric part (squeezes)."""
    k = 0.5 * (X - tr(X))
    return k, X - k


def random_sym(n, scale=1.0, gen=None, dtype=torch.float64):
    A = torch.randn(n, n, generator=gen, dtype=dtype)
    return scale * 0.5 * (A + A.T)


def random_unitary_sp(n, gen=None, dtype=torch.float64):
    """Random element of Sp(2n) cap O(2n) ~ U(n): [[A, B], [-B, A]] with A + iB unitary."""
    Z = torch.randn(n, n, generator=gen, dtype=torch.complex128) if dtype == torch.float64 else \
        torch.randn(n, n, generator=gen, dtype=torch.complex64)
    Q, R = torch.linalg.qr(Z)
    d = torch.diagonal(R)
    Q = Q * (d / d.abs()).unsqueeze(0)
    A, B = Q.real.to(dtype), Q.imag.to(dtype)
    return torch.cat([torch.cat([A, B], 1), torch.cat([-B, A], 1)], 0)


def squeeze(lam):
    """Diagonal symplectic squeeze diag(Lambda, Lambda^{-1})."""
    return torch.diag(torch.cat([lam, 1.0 / lam]))


def rotation_blocks(theta):
    """exp(J diag(theta,theta)) = [[cos, sin], [-sin, cos]] blockwise (n independent oscillators)."""
    c, s = torch.diag(torch.cos(theta)), torch.diag(torch.sin(theta))
    return torch.cat([torch.cat([c, s], 1), torch.cat([-s, c], 1)], 0)
