"""Figure 3 (linear mass-spring chains): (a) test error versus epoch at mass ratio 1e4 (exact data), (b) error of
the learned map versus the step size, (c) error of the learned map versus the squeeze of a canonical change of the
input and output coordinates, (d) relative energy error of rollouts of maps learned from data with one percent
noise, versus the horizon."""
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
KS = ['1', '3', '10', '30', '100', '300', '1000', '3000', '10000']
CAP = 10.0


LEG = dict(style.SHORT, ours='DarbouxAdam (ours)')


def floor(ax):
    """Grey band below the rounding floor used in the tables (values there are not ordered)."""
    ax.axhspan(1e-17, 1e-13, color='#efefef', zorder=0, lw=0)
    ax.set_ylim(bottom=max(ax.get_ylim()[0], 1e-16))


def clip(v):
    return v if v is not None and finite(v) and v < 1e6 else np.nan


def noisy_panel(ax, setting='chain8_m1e4_t0.1'):
    """Energy error of rollouts of the maps learned from noisy data; a curve ends at its first value above CAP."""
    B = best_runs('teacher')
    for m in METHODS:
        r = B.get((setting, m))
        if r is None or r.get('diverged'):
            continue
        ks = [int(k) for k in KS if k in r['energy']]
        y = np.array([r['energy'][str(k)] for k in ks], dtype=float)
        y = np.where(np.isfinite(y), y, np.nan)
        cut = y > CAP
        if cut.any():
            i = int(np.argmax(cut))
            ks, y = ks[:i + 1], np.minimum(y[:i + 1], CAP)
        ax.loglog(ks, y, **style.line(m))
    ax.set_ylim(5e-4, CAP)
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.set_xlabel('rollout steps $k$')
    ax.set_ylabel('relative energy error')
    style.panel_label(ax, r'(d) Noisy data, $r=10^4$')


def main(kind='teacher0', skind='stress0', curve_setting='chain8_m1e4_t0.1'):
    style.setup()
    B = best_runs(kind)
    S = best_runs(skind)
    fig = plt.figure(figsize=(style.FULL, 1.72))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 2.1, 1.0], wspace=0.42)
    sub = gs[1].subgridspec(1, 2, wspace=0.08)
    axb = fig.add_subplot(sub[0])
    axes = [fig.add_subplot(gs[0]), axb, fig.add_subplot(sub[1], sharey=axb), fig.add_subplot(gs[2])]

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
        ax.semilogy(ep, np.sqrt(np.clip(sel, 1e-32, None)), label=LEG[m], **style.line(m, markevery=[len(ep) - 1]))
    ax.set_xlabel('epoch')
    ax.set_ylabel('test RMSE')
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
        ax.loglog(lr, y, **style.line(m))
    floor(ax)
    ax.set_xlabel('step size')
    ax.set_ylabel('error of learned map')
    ax.set_ylim(1e-16, 1e2)
    ax.set_xticks([1e-4, 1e-2, 1])
    style.panel_label(ax, '(b) Step size')

    ax = axes[2]
    xs = np.array([float(s) for s in SQ])
    for m in METHODS:
        y = []
        for s in SQ:
            r = S.get((f'chain8_m1_t0.2_s{s}', m))
            y.append(np.nan if r is None or r.get('diverged') else clip(r.get('energy_param_err')))
        ax.semilogy(xs, y, **style.line(m))
    floor(ax)
    ax.set_ylim(1e-16, 1e2)
    ax.set_xticks([0, 1, 2, 3])
    ax.tick_params(labelleft=False)
    ax.set_xlabel(r'squeeze $s$ of the coordinates')
    style.panel_label(ax, '(c) Coordinates')
    noisy_panel(axes[3])
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(LEG[m]) for m in METHODS if LEG[m] in l]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc='lower center', ncol=9,
               bbox_to_anchor=(0.5, 0.995), fontsize=6.6, handlelength=1.4, columnspacing=0.9, borderaxespad=0.0)
    os.makedirs(OUT, exist_ok=True)
    fig.align_xlabels(axes)
    style.save(fig, os.path.join(OUT, 'fig_teacher'), style.FULL)


if __name__ == '__main__':
    main()
