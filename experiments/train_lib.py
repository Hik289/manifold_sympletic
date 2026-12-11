"""Shared model pieces and the optimizer registry used by every experiment.

A method decides (i) how each symplectic matrix of a model is represented and (ii) how it is
updated.  Euclidean parameters (biases, activation scales) always use Adam with the same
learning rate for every method, so the comparison isolates the treatment of the symplectic
weights.
"""
import math
import torch
import torch.nn as nn
from symplecticadam import (Jmat, SympAdam, EuclidRSGD, FreeMatrix, CayleyParam, ExpParam, TriParam,
                     defect)

# name -> (representation, optimizer kind, options)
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
    # ablations of ours
    "ours_noprec":  ("sp", "symp", dict(side="right", moment2="split", step="exp")),
    "ours_scalar":  ("sp", "symp", dict(side="right", moment2="scalar", step="exp", precond="lyap")),
    "ours_geo":     ("sp", "symp", dict(side="right", moment2="split", step="geodesic", precond="lyap")),
    "ours_cayley":  ("sp", "symp", dict(side="right", moment2="split", step="cayley", precond="lyap")),
    "ours_nomom":   ("sp", "symp", dict(side="right", moment2="split", step="exp", precond="lyap", betas=(0.0, 0.999))),
    "ours_elem":    ("sp", "symp", dict(side="right", moment2="elem", step="exp", precond="lyap")),
    "ours_d1e2":    ("sp", "symp", dict(side="right", moment2="split", step="exp", precond="lyap", damping=1e-2)),
    "ours_d1e1":    ("sp", "symp", dict(side="right", moment2="split", step="exp", precond="lyap", damping=1e-1)),
    "ours_d1e4":    ("sp", "symp", dict(side="right", moment2="split", step="exp", precond="lyap", damping=1e-4)),
}


class SymplecticLinear(nn.Module):
    """x -> S x (+ b) with S in Sp(2n) represented according to `kind`."""

    def __init__(self, n, kind, J, bias=True, nfac=6, dtype=torch.float64):
        super().__init__()
        self.n, self.kind = n, kind
        I = torch.eye(2 * n, dtype=dtype)
        if kind == "free":
            self.rep = FreeMatrix(I)
        elif kind == "cayley":
            self.rep = CayleyParam(n, J, dtype)
        elif kind == "exp":
            self.rep = ExpParam(n, J, dtype)
        elif kind == "tri":
            self.rep = TriParam(n, nfac, dtype)
        elif kind == "sp":
            self.S = nn.Parameter(I.clone())
        else:
            raise ValueError(kind)
        self.b = nn.Parameter(torch.zeros(2 * n, dtype=dtype)) if bias else None
        self.last_input = None

    def matrix(self):
        return self.S if self.kind == "sp" else self.rep()

    def forward(self, x):
        if self.training:
            self.last_input = x.detach()
        y = x @ self.matrix().transpose(0, 1)
        return y + self.b if self.b is not None else y


def split_params(model):
    """Symplectic manifold parameters vs Euclidean parameters (incl. parametrization coordinates)."""
    sp_layers = [m for m in model.modules() if isinstance(m, SymplecticLinear) and m.kind == "sp"]
    sp_params = [m.S for m in sp_layers]
    ids = set(id(p) for p in sp_params)
    eu_params = [p for p in model.parameters() if id(p) not in ids]
    return sp_layers, sp_params, eu_params


class Trainer:
    """Wraps the optimizers of one method; call step() after loss.backward()."""

    def __init__(self, model, method, lr, lr_euclid, J):
        rep, kind, opts = METHODS[method]
        self.model, self.method, self.J, self.kind = model, method, J, kind
        self.penalty = opts.get("penalty", 0.0)
        self.sp_layers, sp_params, eu_params = split_params(model)
        self.lin_layers = [m for m in model.modules() if isinstance(m, SymplecticLinear)]
        rep_params = []
        if kind == "adam":
            # coordinates of the symplectic representation get the tuned learning rate
            rep_ids = set()
            for m in self.lin_layers:
                for p in m.rep.parameters():
                    rep_params.append(p)
                    rep_ids.add(id(p))
            other = [p for p in eu_params if id(p) not in rep_ids]
            groups = [dict(params=rep_params, lr=lr)]
            if other:
                groups.append(dict(params=other, lr=lr_euclid))
            self.eu_opt = torch.optim.Adam(groups)
            self.sp_opt = None
        else:
            self.eu_opt = torch.optim.Adam(eu_params, lr=lr_euclid) if eu_params else None
            if kind == "rsgd_e":
                self.sp_opt = EuclidRSGD(sp_params, J, lr=lr)
            else:
                o = dict(opts)
                betas = o.pop("betas", (0.9, 0.999))
                self.sp_opt = SympAdam(sp_params, J, lr=lr, betas=betas, **o)

    def extra_loss(self):
        if self.penalty <= 0:
            return 0.0
        J = self.J
        return self.penalty * sum(((m.matrix().T @ J @ m.matrix() - J) ** 2).sum() for m in self.lin_layers)

    def zero_grad(self):
        if self.eu_opt is not None:
            self.eu_opt.zero_grad(set_to_none=True)
        if self.sp_opt is not None:
            self.sp_opt.zero_grad()

    def step(self):
        if self.sp_opt is not None and isinstance(self.sp_opt, SympAdam) and self.sp_opt.precond:
            for i, m in enumerate(self.sp_layers):
                if m.last_input is not None:
                    self.sp_opt.observe(i, m.last_input)
        if self.eu_opt is not None:
            self.eu_opt.step()
        if self.sp_opt is not None:
            self.sp_opt.step()

    def max_defect(self):
        with torch.no_grad():
            return max(defect(m.matrix(), self.J) for m in self.lin_layers)
