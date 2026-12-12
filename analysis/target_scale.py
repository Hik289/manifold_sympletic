"""Normalization of the relative test errors of the SympNet experiments: for every system and squeeze s, the mean
squared entry of the test targets in the observed coordinates x' = A x (A of experiments/run_sympnet_squeezed.py).

usage: python target_scale.py [--data ../data] [--out ../results/target_scale.json]
The datasets are written by experiments/make_data.py; the values of systems without a dataset are kept.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'experiments'))
from run_sympnet_squeezed import coord_change  # noqa: E402

torch.set_default_dtype(torch.float64)
SYSTEMS = ['fput_alpha_m1e3', 'toda_m1e3', 'klein_gordon_m1e3', 'pendulum', 'double_pendulum', 'henon_heiles',
           'three_body', 'fput']
SQUEEZES = [0, 1, 2, 3]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', default=os.path.join(HERE, '..', 'data'))
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results', 'target_scale.json'))
    a = ap.parse_args()
    found = [sy for sy in SYSTEMS if os.path.exists(os.path.join(a.data, f'{sy}.npz'))]
    if not found:
        print(f'skipping target_scale: no datasets in {os.path.relpath(a.data)} '
              '(write them with experiments/make_data.py, see the README)')
        return
    if len(found) < len(SYSTEMS):
        print('no datasets of ' + ', '.join(sy for sy in SYSTEMS if sy not in found) + ': their values are kept')
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for sy in found:
        D = np.load(os.path.join(a.data, f'{sy}.npz'))
        n = int(D['n'])
        Y = torch.tensor(D['Yte'])
        for s in SQUEEZES:
            Ys = Y @ coord_change(n, s).T if s > 0 else Y
            out[f'{sy}_s{s}'] = (Ys ** 2).mean().item()
            print(f'{sy}_s{s}', out[f'{sy}_s{s}'])
    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=1)
        fh.write('\n')


if __name__ == '__main__':
    main()
