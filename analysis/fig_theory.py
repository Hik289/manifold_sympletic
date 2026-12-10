"""Figure 2: numerical checks of the main theorems (data from theory_checks.py)."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import style

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures')


def main():
    style.setup()
    D = json.load(open(os.path.join(HERE, '..', 'results', 'theory_checks.json')))
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL, 1.65), gridspec_kw=dict(wspace=0.42))

    # (a) condition numbers at the teacher solution, with the predictions of Theorem 4.7
    ax = axes[0]
    a = D['a']
    r = np.array([x['ratio'] for x in a])
    ks = np.array([x['kappa_sigma'] for x in a])
    kS = np.array([x['kappa_S'] for x in a])
    # predictions of the theorem (described in the caption, not in the legend)
    ax.fill_between(r, ks, ks * kS ** 2, color=style.COLOR['rsgd_l'], alpha=0.16, lw=0, zorder=0)
    ax.loglog(r, ks, color='#9a9a9a', lw=3.2, alpha=0.45, solid_capstyle='round', zorder=1)
    rows = [('gn', style.SHORT['ours'] + ' (ours)', style.COLOR['ours'], 'o', '-'),
            ('right', style.SHORT['rsgd_e'], style.COLOR['rsgd_e'], 's', '-'),
            ('expo', style.SHORT['expo'], style.COLOR['expo'], 'P', '--'),
            ('cayley', style.SHORT['cayley'], style.COLOR['cayley'], 'X', '--'),
            ('left', style.SHORT['rsgd_l'], style.COLOR['rsgd_l'], 'v', '-')]
    for key, lab, c, mk, ls in rows:
        y = np.array([x[key] for x in a])
        ax.loglog(r, y, ls, color=c, marker=mk, ms=2.6, label=lab, lw=1.9 if key == 'gn' else 0.95, zorder=10 if key == 'gn' else 3)
    ax.set_xlabel('mass ratio of the chain')
    ax.set_ylabel(r'condition number at $S_\star$')
    ax.set_ylim(0.3, 1e18)
    ax.set_yticks([1, 1e4, 1e8, 1e12, 1e16])
    ax.legend(loc='upper left', fontsize=6.3, handlelength=1.5, labelspacing=0.15, borderaxespad=0.1, ncol=1)
    style.panel_label(ax, '(a) Conditioning')

    # (b) equivariance under a canonical change of the input coordinates
    ax = axes[1]
    b = D['b']
    for m in ['adam', 'expo', 'lieadam', 'rsgd_e', 'ours']:
        y = np.maximum(np.array(b[m]), 1e-16)
        t = np.arange(len(y)) * 10
        ax.semilogy(t, y, color=style.COLOR[m], lw=1.9 if m == 'ours' else 0.95,
                    label=style.SHORT[m] + (' (ours)' if m == 'ours' else ''))
    ax.set_xlabel('iteration')
    ax.set_ylabel(r'$\Vert S_t^{\prime}A-S_t\Vert_F/\Vert S_t\Vert_F$')
    ax.set_ylim(1e-16, 10)
    ax.legend(loc='center right', fontsize=6.3, handlelength=1.4, labelspacing=0.15, ncol=1, borderaxespad=0.1)
    style.panel_label(ax, '(b) Equivariance')

    # (c) rollout error of symplectic vs non-symplectic perturbations, with the lower bound of Theorem 4.9
    ax = axes[2]
    c = D['c']
    k = np.array(c['k'])
    n = 8
    lb = np.abs(c['det_non'] ** (k / (2 * n)) - 1)
    ax.loglog(k, c['sym'], color=style.COLOR['ours'], lw=1.9, label='state, symplectic')
    ax.loglog(k, c['Esym'], '--', color=style.COLOR['ours'], lw=1.1, label='energy, symplectic')
    ax.loglog(k, c['non'], color=style.COLOR['expo'], lw=1.0, label=r'state, $\det S=1+\delta$')
    ax.loglog(k, c['Enon'], '--', color=style.COLOR['expo'], lw=0.9, label=r'energy, $\det S=1+\delta$')
    ax.loglog(k, lb, ':', color='#333333', lw=1.0, label='lower bound')
    ax.set_xlabel('rollout horizon $k$')
    ax.set_ylabel('relative error')
    ax.set_ylim(1e-5, 1e4)
    ax.legend(loc='upper left', fontsize=6.3, handlelength=1.8, labelspacing=0.15, borderaxespad=0.1)
    style.panel_label(ax, '(c) Rollouts')
    os.makedirs(OUT, exist_ok=True)
    style.save(fig, os.path.join(OUT, 'fig_theory'), style.FULL)


if __name__ == '__main__':
    main()
