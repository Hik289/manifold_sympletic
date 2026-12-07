"""Figure 3 (exact flow-map data): (a) test error versus epoch at mass ratio 1e4, (b) epochs needed to reach a
test error of 1e-6 versus the mass ratio, (c) error of the learned map versus the squeeze of a canonical
change of the input and output coordinates."""
import os

import matplotlib.pyplot as plt
import numpy as np

import style
from results import best_runs, all_runs, finite

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures')
METHODS = ['adam', 'penalty', 'cayley', 'expo', 'tri', 'rsgd_l', 'lieadam', 'rsgd_e', 'ours']
SQ = ['0', '0.5', '1', '1.5', '2', '2.5', '3']
THR = 1e-12


LEG = dict(style.SHORT, ours='DarbouxAdam (ours)')


def floor(ax):
    """Grey band below the rounding floor used in the tables (values there are not ordered)."""
    ax.axhspan(1e-17, 1e-13, color='#efefef', zorder=0, lw=0)
    ax.set_ylim(bottom=max(ax.get_ylim()[0], 1e-16))


def clip(v):
    return v if v is not None and finite(v) and v < 1e6 else np.nan


def main(kind='teacher0', skind='stress0', curve_setting='chain8_m1e4_t0.1'):
    style.setup()
    B = best_runs(kind)
    S = best_runs(skind)
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL, 1.72), gridspec_kw=dict(wspace=0.40))

    ax = axes[0]
    for m in METHODS:
        r = B.get((curve_setting, m))
        if r is None or r.get('diverged'):
            continue
        ep = np.array([h['epoch'] for h in r['hist']])
        va = np.array([h['val'] for h in r['hist']])
        te = np.array([h['test'] for h in r['hist']])
        # early-stopping curve: test error of the checkpoint with the lowest validation error so far
        sel = np.array([te[int(np.argmin(va[:i + 1]))] for i in range(len(va))])
        ax.semilogy(ep, np.sqrt(np.clip(sel, 1e-32, None)), color=style.COLOR[m], lw=1.5 if m == 'ours' else 0.9,
                    marker=style.MARK[m], ms=2.6, markevery=[len(ep) - 1],
                    label=LEG[m], zorder=5 if m == 'ours' else 2)
    ax.set_xlabel('epoch')
    ax.set_ylabel('test RMSE (selected checkpoint)')
    ax.set_ylim(1e-16, 1)
    style.panel_label(ax, r'(a) Training, $r=10^4$')

    ax = axes[1]
    A = all_runs(kind)
    for m in METHODS:
        rs = sorted([r for r in A.get((curve_setting, m), []) if 'best' in r], key=lambda r: r['lr'])
        if not rs:
            continue
        lr = np.array([r['lr'] for r in rs])
        y = np.array([clip(r.get('energy_param_err')) for r in rs])
        ax.loglog(lr, y, color=style.COLOR[m], marker=style.MARK[m], ms=2.8,
                  lw=1.5 if m == 'ours' else 0.9, zorder=5 if m == 'ours' else 2)
    floor(ax)
    ax.set_xlabel('step size')
    ax.set_ylabel('error of the learned map')
    style.panel_label(ax, '(b) Step-size robustness')

    ax = axes[2]
    xs = np.array([float(s) for s in SQ])
    for m in METHODS:
        y = []
        for s in SQ:
            r = S.get((f'chain8_m1_t0.2_s{s}', m))
            y.append(np.nan if r is None or r.get('diverged') else clip(r.get('energy_param_err')))
        ax.semilogy(xs, y, color=style.COLOR[m], marker=style.MARK[m], ms=2.8,
                    lw=1.5 if m == 'ours' else 0.9, zorder=5 if m == 'ours' else 2)
    floor(ax)
    ax.set_xlabel(r'squeeze $s$ of the coordinates')
    ax.set_ylabel('error of the learned map')
    style.panel_label(ax, '(c) Canonical coordinates')
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(LEG[m]) for m in METHODS if LEG[m] in l]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc='lower center', ncol=9,
               bbox_to_anchor=(0.5, 0.995), fontsize=6.6, handlelength=1.4, columnspacing=0.9, borderaxespad=0.0)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, 'fig_teacher.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_teacher.png'), dpi=200)


if __name__ == '__main__':
    main()
