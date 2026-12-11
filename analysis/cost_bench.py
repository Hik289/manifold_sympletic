"""Time per optimizer step (one symplectic weight, one CPU thread) for every method and size."""
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'experiments'))
from symplecticadam import Jmat  # noqa: E402
from train_lib import SymplecticLinear, Trainer  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
METHODS = ['adam', 'penalty', 'cayley', 'expo', 'tri', 'rsgd_l', 'lieadam', 'rsgd_e', 'ours']


def bench(n, method, reps=200, batch=256):
    J = Jmat(n)
    kind = {'adam': 'free', 'penalty': 'free', 'cayley': 'cayley', 'expo': 'exp', 'tri': 'tri'}.get(method, 'sp')
    layer = SymplecticLinear(n, kind, J, bias=False)
    tr = Trainer(layer, method, 1e-3 if method not in ('rsgd_e', 'rsgd_l') else 0.1, 1e-3, J)
    x = torch.randn(batch, 2 * n)
    y = torch.randn(batch, 2 * n)
    for _ in range(10):
        loss = ((layer(x) - y) ** 2).mean() + tr.extra_loss()
        tr.zero_grad()
        loss.backward()
        tr.step()
    t0 = time.perf_counter()
    for _ in range(reps):
        loss = ((layer(x) - y) ** 2).mean() + tr.extra_loss()
        tr.zero_grad()
        loss.backward()
        tr.step()
    return (time.perf_counter() - t0) / reps * 1e3


if __name__ == '__main__':
    res = {}
    for n in [4, 8, 16, 32]:
        for m in METHODS:
            res[f'{n}_{m}'] = bench(n, m)
            print(n, m, f'{res[f"{n}_{m}"]:.3f} ms')
    json.dump(res, open(os.path.join(HERE, '..', 'results', 'cost.json'), 'w'))
