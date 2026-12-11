"""WISP: covariance-preconditioned adaptive training of symplectic weights with canonical updates."""
from .sp import *  # noqa: F401,F403
from .optim import SympAdam, EuclidRSGD
from .params import FreeMatrix, CayleyParam, ExpParam, TriParam
from .sp import Jmat

__version__ = "1.0.0"


class WISP(SympAdam):
    """WISP with the configuration used in the paper.

    The force F = sym(J^T G S^T) is preconditioned by the output covariance C = S C_in S^T through the
    Lyapunov equation H C + C H = 2F, separate adaptive moments are kept for the rotation and squeeze parts of H, and the
    weight moves by the canonical update S <- exp(-lr J U) S, so every iterate is exactly symplectic.

    Call ``observe(i, x)`` with the inputs ``x`` (batch x 2n) of parameter ``i`` before ``step()``.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, beta_c=0.99, damping=1e-3, J=None):
        params = list(params)
        if J is None:
            J = Jmat(params[0].shape[0] // 2, dtype=params[0].dtype, device=params[0].device)
        super().__init__(params, J, lr=lr, betas=betas, eps=eps, side="right", moment2="split", step="exp",
                         precond="lyap", beta_c=beta_c, damping=damping)


__all__ = ["WISP", "SympAdam", "EuclidRSGD", "FreeMatrix", "CayleyParam", "ExpParam", "TriParam", "Jmat"]
