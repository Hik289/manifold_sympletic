"""Training curves: clean test error of the learned map versus epoch for chosen teacher settings."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import style
from results import best_runs

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures')
METHODS = ['adam', 'penalty', 'cayley', 'expo', 'tri', 'rsgd_l', 'lieadam', 'rsgd_e', 'ours']


def main(kind='teacher', settings=('chain8_m1e2_t0.1', 'chain8_m1e4_t0.1'), name='fig_curves'):
    style.setup()
    B = best_runs(kind)
    fig, axes = plt.subplots(1, len(settings), figsize=(style.COL if len(settings) == 1 else style.FULL * 0.5 * len(settings) / 1.0 * 0.5 * 2, 1.7),
                             squeeze=False)
    for ax, s in zip(axes[0], settings):
        for m in METHODS:
            r = B.get((s, m))
            if r is None or r.get('diverged'):
                continue
            ep = np.array([h['epoch'] for h in r['hist']])
            te = np.array([h['test'] for h in r['hist']])
            ax.semilogy(ep, np.maximum(te, 1e-16), color=style.COLOR[m], lw=1.5 if m == 'ours' else 0.9,
                        label=style.SHORT[m], zorder=5 if m == 'ours' else 2)
        ax.set_xlabel('epoch')
        ax.set_ylabel('test error')
        style.panel_label(ax, s.replace('chain8_', '').replace('_', ' '))
    axes[0][0].legend(fontsize=5.2, ncol=2, handlelength=1.3, columnspacing=0.6, labelspacing=0.15)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=200)


if __name__ == '__main__':
    main(*(sys.argv[1:2] or ['teacher']))
