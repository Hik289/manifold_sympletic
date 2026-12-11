"""Figure 4: SympNets on nonlinear lattices observed in squeezed canonical coordinates (full text width).

(a)-(c) relative test error of the selected checkpoint versus the squeeze s of the coordinates;
(d) training curves on FPUT-alpha at s = 3 (test error of the checkpoint with the lowest validation error so far)."""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

import style
import nonlinear as NL
from results import require

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures')
SQ = [0, 1, 2, 3]
LEG = dict(style.SHORT, ours='SymplecticAdam (ours)', ours_noprec='ours, no Lyapunov solve')
ORDER = ['adam', 'cayley', 'expo', 'tri', 'lieadam', 'rsgd_e', 'ours_noprec', 'ours']
CURVE = ('fput_alpha_m1e3', 3)


def decades(ax, lo, hi):
    """Labels every second decade, ticks at every decade."""
    dec = [10.0 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)]
    ax.yaxis.set_major_locator(FixedLocator([d for d in dec if lo <= d <= hi and round(np.log10(d)) % 2 == 1]))
    ax.yaxis.set_minor_locator(FixedLocator([d for d in dec if lo <= d <= hi]))
    ax.yaxis.set_minor_formatter(NullFormatter())


def lattice_panel(ax, T, sy, label):
    xs = np.array(SQ, dtype=float)
    for m in NL.METHODS:
        ax.semilogy(xs, [T[(sy, s, m)][0] for s in SQ], **style.line(m))
    # gap at the largest squeeze: best other method versus SymplecticAdam
    s = SQ[-1]
    o = T[(sy, s, 'ours')][0]
    b = min(T[(sy, s, m)][0] for m in NL.BASELINES)
    x = s + 0.32
    ax.annotate('', xy=(x, o), xytext=(x, b),
                arrowprops=dict(arrowstyle='<->', color='#333333', lw=0.7, shrinkA=0.5, shrinkB=0.5))
    ax.text(x + 0.09, np.sqrt(o * b), rf'{b / o:.0f}$\times$', fontsize=7.2, va='center', ha='left',
            color=style.COLOR['ours'], fontweight='bold')
    ax.set_xlim(-0.3, 4.3)
    ax.set_xticks(SQ)
    ax.set_xlabel(r'squeeze $s$')
    style.panel_label(ax, label)


def curve_panel(ax, runs):
    sy, s = CURVE
    scale = NL.SCALE[f'{sy}_s{s}']
    for m in NL.METHODS:
        r = NL.best(runs.get((sy, float(s), m), []))
        if r is None:
            continue
        ep = np.array([h['epoch'] for h in r['hist']])
        va = np.array([h['val'] for h in r['hist']])
        te = np.array([h['test'] for h in r['hist']]) / scale
        sel = np.array([te[int(np.argmin(va[:i + 1]))] for i in range(len(va))])
        ax.semilogy(ep, sel, **style.line(m, markevery=[len(ep) - 1]))
    ax.set_xlabel('epoch')
    ax.set_xlim(0, 2000)
    ax.set_xticks([0, 1000, 2000])
    style.panel_label(ax, r'(d) Training, FPUT-$\alpha$, $s=3$')


def main():
    if not require('latsq', 'fig_nonlinear'):
        return
    style.setup()
    T = NL.table('latsq', NL.LATTICES, SQ)
    runs = NL.load('latsq')
    fig = plt.figure(figsize=(style.FULL, 1.62))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.0, 1.1], wspace=0.24)
    sub = gs[0].subgridspec(1, 3, wspace=0.08)
    axes = [fig.add_subplot(sub[0])]
    axes += [fig.add_subplot(sub[i], sharey=axes[0]) for i in (1, 2)]
    labels = [r'(a) FPUT-$\alpha$', '(b) Toda', '(c) Klein–Gordon']
    for ax, sy, lab in zip(axes, NL.LATTICES, labels):
        lattice_panel(ax, T, sy, lab)
    axes[0].set_ylabel('relative test error')
    lo = min(T[k][0] for k in T) / 2.5
    hi = max(T[k][0] for k in T) * 2.5
    axes[0].set_ylim(lo, hi)
    decades(axes[0], lo, hi)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    axd = fig.add_subplot(gs[1])
    curve_panel(axd, runs)
    axd.set_ylabel('relative test error')
    lo_d, hi_d = axd.get_ylim()
    axd.yaxis.set_major_locator(FixedLocator([10.0 ** e for e in range(-6, 1) if lo_d <= 10.0 ** e <= hi_d]))
    axd.yaxis.set_minor_formatter(NullFormatter())
    handles = [Line2D([], [], **{k: v for k, v in style.line(m).items() if k != 'zorder'}) for m in ORDER]
    fig.legend(handles, [LEG[m] for m in ORDER], loc='lower center', ncol=8, bbox_to_anchor=(0.5, 0.985),
               fontsize=6.5, handlelength=1.9, columnspacing=0.85, handletextpad=0.35, borderaxespad=0.0)
    os.makedirs(OUT, exist_ok=True)
    fig.align_xlabels(axes + [axd])
    style.save(fig, os.path.join(OUT, 'fig_nonlinear'), style.FULL, dpi=300)
    for sy in NL.LATTICES:
        print(sy, ' '.join(f's{s}: ours {T[(sy, s, "ours")][0]:.2e} gain {NL.ratio(T, sy, s):.2f}x' for s in SQ))


if __name__ == '__main__':
    main()
