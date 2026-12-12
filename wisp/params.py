"""Parametrized symplectic layers (baselines trained with Euclidean Adam).

Each module returns a 2n x 2n matrix S(theta).  Only 'free' and 'penalty' can leave Sp(2n).
"""
import torch
import torch.nn as nn
from .sp import expm, cayley, tr


def _sym(P):
    return 0.5 * (P + tr(P))


class FreeMatrix(nn.Module):
    """Unconstrained matrix (Euclidean Adam; optional soft penalty on the symplectic defect)."""

    def __init__(self, S0):
        super().__init__()
        self.W = nn.Parameter(S0.clone())

    def forward(self):
        return self.W


class CayleyParam(nn.Module):
    """S = Cay(J sym(P)); cannot represent matrices with eigenvalue -1."""

    def __init__(self, n, J, dtype=torch.float64):
        super().__init__()
        self.J = J
        self.P = nn.Parameter(torch.zeros(2 * n, 2 * n, dtype=dtype))

    def forward(self):
        return cayley(self.J @ _sym(self.P))


class ExpParam(nn.Module):
    """S = exp(J sym(P)); the group exponential is not onto Sp(2n)."""

    def __init__(self, n, J, dtype=torch.float64):
        super().__init__()
        self.J = J
        self.P = nn.Parameter(torch.zeros(2 * n, 2 * n, dtype=dtype))

    def forward(self):
        return expm(self.J @ _sym(self.P))


class TriParam(nn.Module):
    """Product of unit triangular symplectic factors [[I,A],[0,I]] and [[I,0],[B,I]] (A, B symmetric).

    This is the linear module of LA-SympNets (Jin et al., 2020); five factors reach all of Sp(2n)
    (Jin et al., 2022).
    """

    def __init__(self, n, nfac=6, dtype=torch.float64):
        super().__init__()
        self.n = n
        self.P = nn.Parameter(torch.zeros(nfac, n, n, dtype=dtype))

    def forward(self):
        n = self.n
        I = torch.eye(n, dtype=self.P.dtype, device=self.P.device)
        Z = torch.zeros(n, n, dtype=self.P.dtype, device=self.P.device)
        S = torch.eye(2 * n, dtype=self.P.dtype, device=self.P.device)
        for k in range(self.P.shape[0]):
            A = _sym(self.P[k])
            if k % 2 == 0:
                F = torch.cat([torch.cat([I, A], 1), torch.cat([Z, I], 1)], 0)
            else:
                F = torch.cat([torch.cat([I, Z], 1), torch.cat([A, I], 1)], 0)
            S = S @ F
        return S
