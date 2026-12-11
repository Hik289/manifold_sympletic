"""Figure 3 (linear mass-spring chains): (a) test error versus epoch at mass ratio 1e4 (exact data), (b) error of
the learned map versus the step size, (c) error of the learned map versus the squeeze of a canonical change of the
input and output coordinates, (d) relative energy error of rollouts of maps learned from data with one percent
noise, versus the horizon."""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator

import style
from results import best_runs, all_runs, finite

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures')
METHODS = ['adam', 'penalty', 'cayley', 'expo', 'tri', 'rsgd_l', 'lieadam', 'rsgd_e', 'ours']
SQ = ['0', '0.5', '1', '1.5', '2', '2.5', '3']
KS = ['1', '3', '10', '30', '100', '300', '1000', '3000', '10000']
CAP = 10.0
FLOOR = 1e-13          # rounding level of the tables
INK = '#3a3a3a'
SOFT = '#7a7a7a'

LEG = dict(style.SHORT, ours='SymplecticAdam (ours)')


def pen(m, marker=True):
    """Thin, slightly transparent lines for the other methods; a thick green line on top for ours."""
    if m == 'ours':
        d = dict(color=style.COLOR[m], lw=2.0, zorder=10, solid_capstyle='round')
        if marker:
            d.update(marker='o', ms=3.4, mec='white', mew=0.55)
    else:
        d = dict(color=style.COLOR[m], lw=0.9, alpha=0.85, zorder=3, solid_capstyle='round')
        if marker:
            d.update(marker=style.MARK.get(m, 'o'), ms=2.5, mec='none')
    return d


def log_y(ax, lo, hi, ticks):
    ax.set_yscale('log')
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(NullLocator())


def frame(ax):
    ax.grid(False)
    ax.grid(True, axis='y', color='#ececec', lw=0.55, zorder=0)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#555555')
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(length=2.4, width=0.5, color='#555555', labelcolor=INK, pad=1.6)


def rounding_band(ax, label=True):
    """Light band below the rounding level of double precision (values inside it are not ordered)."""
    ax.axhspan(1e-18, FLOOR, color='#f2f2f2', zorder=0, lw=0)
    ax.axhline(FLOOR, color='#c4c4c4', lw=0.6, ls=(0, (2.5, 1.6)), zorder=1)
    if label:
        ax.text(0.97, 0.035, 'rounding level', transform=ax.transAxes, ha='right', va='bottom',
                fontsize=6.2, color=SOFT, style='italic', zorder=2)


def title(ax, tag, text):
    style.panel_label(ax, tag + ' ' + text)


def clip(v):
    return v if v is not None and finite(v) and v < 1e6 else np.nan


def training_panel(ax, B, setting):
    for m in METHODS:
        r = B.get((setting, m))
        if r is None or r.get('diverged'):
            continue
        ep = np.array([h['epoch'] for h in r['hist']])
        va = np.array([h['val'] for h in r['hist']])
        te = np.array([h['test'] for h in r['hist']])
        # early-stopping curve: test error of the checkpoint with the lowest validation error so far
        sel = np.array([te[int(np.argmin(va[:i + 1]))] for i in range(len(va))])
        idx = [int(np.argmin(np.abs(ep - e))) for e in (0, 500, 1000, 1500, 2000)]
        ax.plot(ep, np.sqrt(np.clip(sel, 1e-32, None)), markevery=sorted(set(idx)), **pen(m))
    log_y(ax, 1e-16, 3, [1e-16, 1e-12, 1e-8, 1e-4, 1])
    ax.set_xlim(-60, 2060)
    ax.set_xticks([0, 1000, 2000])
    ax.set_xlabel('epoch')
    ax.set_ylabel('test RMSE')
    title(ax, '(a)', r'Training, $r=10^4$')


def step_panel(ax, A, setting):
    for m in METHODS:
        rs = sorted([r for r in A.get((setting, m), []) if 'best' in r], key=lambda r: r['lr'])
        if not rs:
            continue
        lr = np.array([r['lr'] for r in rs])
        y = np.array([clip(r.get('energy_param_err')) for r in rs])
        ax.plot(lr, y, **pen(m))
    ax.set_xscale('log')
    ax.set_xlim(6e-5, 16)
    ax.set_xticks([1e-4, 1e-2, 1])
    ax.xaxis.set_minor_locator(NullLocator())
    log_y(ax, 1e-16, 3e2, [1e-16, 1e-12, 1e-8, 1e-4, 1])
    rounding_band(ax)
    ax.set_xlabel('step size')
    ax.set_ylabel('error of learned map')
    title(ax, '(b)', r'Step size, $r=10^4$')


def squeeze_panel(ax, S):
    xs = np.array([float(s) for s in SQ])
    for m in METHODS:
        y = []
        for s in SQ:
            r = S.get((f'chain8_m1_t0.2_s{s}', m))
            y.append(np.nan if r is None or r.get('diverged') else clip(r.get('energy_param_err')))
        ax.plot(xs, y, **pen(m))
    ax.set_xlim(-0.15, 3.15)
    ax.set_xticks([0, 1, 2, 3])
    log_y(ax, 1e-16, 3e2, [1e-16, 1e-12, 1e-8, 1e-4, 1])
    rounding_band(ax, label=False)
    ax.tick_params(labelleft=False)
    ax.set_xlabel(r'squeeze $s$ of the coordinates')
    title(ax, '(c)', 'Coordinates')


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
        ax.plot(ks, y, **pen(m))
    ax.set_xscale('log')
    ax.set_xlim(0.7, 1.45e4)
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.xaxis.set_minor_locator(NullLocator())
    log_y(ax, 6e-4, CAP * 1.6, [1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_xlabel('rollout steps $k$')
    ax.set_ylabel('relative energy error')
    title(ax, '(d)', r'Noisy data, $r=10^4$')


def main(kind='teacher0', skind='stress0', curve_setting='chain8_m1e4_t0.1'):
    style.setup()
    B = best_runs(kind)
    S = best_runs(skind)
    A = all_runs(kind)
    fig = plt.figure(figsize=(style.FULL, 1.95))
    # (b) and (c) share the error axis, so they sit side by side without a gap for tick labels
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 2.08, 1.0], wspace=0.33,
                          left=0.06, right=0.995, bottom=0.2, top=0.8)
    sub = gs[1].subgridspec(1, 2, wspace=0.07)
    axes = [fig.add_subplot(gs[0]), fig.add_subplot(sub[0]), fig.add_subplot(sub[1]), fig.add_subplot(gs[2])]
    training_panel(axes[0], B, curve_setting)
    step_panel(axes[1], A, curve_setting)
    squeeze_panel(axes[2], S)
    noisy_panel(axes[3])
    for ax in axes:
        frame(ax)
    from matplotlib.lines import Line2D
    proxies = [Line2D([], [], **pen(m)) for m in METHODS]
    fig.legend(proxies, [LEG[m] for m in METHODS], loc='lower center', ncol=9,
               bbox_to_anchor=(0.5, 0.905), fontsize=6.7, handlelength=1.7, handletextpad=0.5,
               columnspacing=1.05, borderaxespad=0.0)
    os.makedirs(OUT, exist_ok=True)
    fig.align_xlabels(axes)
    style.save(fig, os.path.join(OUT, 'fig_teacher'), style.FULL, dpi=300)


if __name__ == '__main__':
    main()
