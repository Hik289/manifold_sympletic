"""Noisy observations: relative energy error of rollouts versus the horizon at mass ratio 1e4."""
import os

import matplotlib.pyplot as plt
import numpy as np

import style
from results import best_runs

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures')
METHODS = ['adam', 'penalty', 'cayley', 'expo', 'tri', 'rsgd_l', 'lieadam', 'rsgd_e', 'ours']
KS = ['1', '3', '10', '30', '100', '300', '1000', '3000', '10000']
CAP = 10.0


def main(kind='teacher', settings=(('chain8_m1e4_t0.1', r'(a) $r=10^4$, $\tau=0.1$'),
                                   ('chain8_m1e4_t0.45', r'(b) $r=10^4$, $\tau=0.45$'))):
    style.setup()
    B = best_runs(kind)
    fig, axes = plt.subplots(1, 2, figsize=(style.COL, 1.62), sharey=True, gridspec_kw=dict(wspace=0.10))
    for ax, (s, title) in zip(axes, settings):
        for m in METHODS:
            r = B.get((s, m))
            if r is None or r.get('diverged'):
                continue
            ks = [int(k) for k in KS if k in r['energy']]
            y = np.array([r['energy'][str(k)] for k in ks], dtype=float)
            y = np.where(np.isfinite(y), y, np.nan)
            cut = y > CAP
            if cut.any():   # draw up to the first value above the cap, then stop the line
                i = int(np.argmax(cut))
                ks, y = ks[:i + 1], np.minimum(y[:i + 1], CAP)
            ax.loglog(ks, y, color=style.COLOR[m], lw=1.6 if m == 'ours' else 0.9, marker=style.MARK[m],
                      ms=2.4 if m == 'ours' else 1.8, label=style.SHORT[m], zorder=5 if m == 'ours' else 2)
        ax.set_ylim(5e-4, CAP)
        ax.set_xlabel('rollout steps $k$', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_title(title, loc='left', fontsize=7.2, fontweight='bold', pad=2)
    axes[0].set_ylabel('relative energy error', fontsize=7)
    h, l = axes[0].get_legend_handles_labels()
    l = [x if x != 'DarbouxAdam' else 'DarbouxAdam (ours)' for x in l]
    fig.legend(h, l, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.985), fontsize=5.6, handlelength=1.3,
               columnspacing=0.6, handletextpad=0.3)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, 'fig_noisy.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_noisy.png'), dpi=250)


if __name__ == '__main__':
    main()
