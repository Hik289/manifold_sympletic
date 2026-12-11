"""Appendix figures: (1) early-stopping curves for every chain setting with exact data; (2) rollout error of the
lattice models versus the horizon."""
import os

import matplotlib.pyplot as plt
import numpy as np

import make_tables as M
import style
from results import best_runs, require

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures')


def curves():
    """Test RMSE of the checkpoint selected by validation error versus epoch, for the seven chain settings."""
    style.setup()
    B = best_runs('teacher0')
    cols = M.TEACHER_COLS
    fig, axes = plt.subplots(2, 4, figsize=(style.FULL, 3.15), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.10, hspace=0.42))
    axes = axes.ravel()
    letters = 'abcdefg'
    for i, (ax, (s, r, tau)) in enumerate(zip(axes, cols)):
        for m in M.METHODS:
            run = B.get((s, m))
            if run is None or run.get('diverged'):
                continue
            ep = np.array([h['epoch'] for h in run['hist']])
            va = np.array([h['val'] for h in run['hist']])
            te = np.array([h['test'] for h in run['hist']])
            sel = np.array([te[int(np.argmin(va[:j + 1]))] for j in range(len(va))])
            ax.semilogy(ep, np.sqrt(np.clip(sel, 1e-32, None)), color=style.COLOR[m],
                        lw=1.5 if m == 'ours' else 0.85, zorder=5 if m == 'ours' else 2,
                        marker=style.MARK[m], ms=2.4, markevery=[len(ep) - 1], label=style.SHORT[m])
        ax.axhspan(1e-17, 1e-13, color='#efefef', zorder=0, lw=0)
        title = (f'({letters[i]}) $r={r.strip("$")},\\ \\tau={tau.strip("$")}$' if not s.startswith('chain16')
                 else f'({letters[i]}) $n=16,\\ r=10^2$')
        style.panel_label(ax, title)
        ax.set_ylim(1e-16, 1)
        ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1])
        ax.set_xticks([0, 1000, 2000])
    axes[-1].axis('off')
    h, l = axes[0].get_legend_handles_labels()
    l = [x if x != 'SymplecticAdam' else 'SymplecticAdam (ours)' for x in l]
    axes[-1].legend(h, l, loc='center', bbox_to_anchor=(0.5, 0.42), fontsize=7, ncol=1, handlelength=1.6)
    for ax in axes[4:7]:
        ax.set_xlabel('epoch')
    axes[3].tick_params(labelbottom=True)
    for ax in (axes[0], axes[4]):
        ax.set_ylabel('test RMSE')
    os.makedirs(OUT, exist_ok=True)
    style.save(fig, os.path.join(OUT, 'fig_app_curves'), style.FULL)


def lattice_rollouts(system='fput_alpha_m1e4'):
    """Rollout state error and energy error versus the number of steps for the lattice of the main text."""
    if not require('lattice', 'fig_app_lattice'):
        return
    style.setup()
    B = best_runs('lattice')
    e0 = M.E0_MEAN.get(system) or 1.0
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL, 1.9), gridspec_kw=dict(wspace=0.28))
    for m in M.LATTICE_METHODS:
        run = B.get((system, m))
        if run is None or run.get('diverged') or 'rollout_energy_rel' not in run:
            continue
        lw = 1.5 if m == 'ours' else 0.9
        y = np.array(run['rollout_energy_rel'])
        k = np.arange(len(y))
        y = np.where(y < 1e6, y, np.nan)
        axes[0].loglog(k[1:], np.sqrt(y[1:]), color=style.COLOR[m], lw=lw, label=style.SHORT[m],
                       zorder=5 if m == 'ours' else 2)
        e = np.array(run['energy_err']) / e0
        e = np.where(e < 1e3, e, np.nan)
        axes[1].loglog(k[1:], e[1:], color=style.COLOR[m], lw=lw, zorder=5 if m == 'ours' else 2)
    axes[0].set_ylabel('relative state error')
    axes[1].set_ylabel('relative energy error')
    for ax, t in zip(axes, ['(a) Rollout error', '(b) Energy error']):
        ax.set_xlabel('rollout steps $k$')
        style.panel_label(ax, t)
    h, l = axes[0].get_legend_handles_labels()
    l = [x if x != 'SymplecticAdam' else 'SymplecticAdam (ours)' for x in l]
    fig.legend(h, l, loc='lower center', ncol=len(l), bbox_to_anchor=(0.5, 0.99), fontsize=6.8, handlelength=1.4,
               columnspacing=0.9)
    fig.savefig(os.path.join(OUT, 'fig_app_lattice.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_app_lattice.png'), dpi=200)


if __name__ == '__main__':
    curves()
    lattice_rollouts()
