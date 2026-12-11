"""Fast checks of the optimizer: exact symplecticity, Lyapunov solve and input equivariance."""
import torch

from symplecticadam import SymplecticAdam, Jmat
from symplecticadam.optim import _lyap_solve

torch.set_default_dtype(torch.float64)


def defect(S, J):
    return torch.linalg.matrix_norm(S.T @ J @ S - J).item()


def test_lyapunov_solve():
    g = torch.Generator().manual_seed(0)
    L = torch.randn(6, 6, generator=g)
    C = L @ L.T + 0.1 * torch.eye(6)
    F = torch.randn(6, 6, generator=g)
    F = F + F.T
    H = _lyap_solve(C, 2 * F)
    assert torch.allclose(H @ C + C @ H, 2 * F, atol=1e-10)


def _run(A, steps=50):
    """Train a symplectic layer on a linear target with inputs A x; returns the iterates."""
    n = 2
    J = Jmat(n)
    g = torch.Generator().manual_seed(1)
    target = torch.linalg.matrix_exp(0.3 * J @ torch.diag(torch.tensor([1.0, 2.0, 1.5, 0.5])))
    S = torch.nn.Parameter(torch.linalg.inv(A))
    opt = SymplecticAdam([S], lr=1e-2)
    out = []
    for _ in range(steps):
        x = torch.randn(64, 2 * n, generator=g)
        xin = x @ A.T
        loss = ((xin @ S.T - x @ target.T) ** 2).mean()
        S.grad = None
        loss.backward()
        opt.observe(0, xin.detach())
        opt.step()
        out.append(S.detach().clone())
    return out, J


def test_exactly_symplectic():
    S, J = _run(torch.eye(4))
    assert max(defect(s, J) for s in S) < 1e-10


def test_canonical_equivariance():
    n = 2
    J = Jmat(n)
    A = torch.linalg.matrix_exp(J @ torch.diag(torch.tensor([0.8, -0.4, 0.3, 1.1])))
    S1, _ = _run(torch.eye(4))
    S2, _ = _run(A)
    for a, b in zip(S1, S2):
        assert torch.linalg.matrix_norm(b @ A - a) / torch.linalg.matrix_norm(a) < 1e-8
