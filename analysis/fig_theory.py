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

    # (a) condition numbers at the teacher solution
    ax = axes[0]
    a = D['a']
    r = np.array([x['ratio'] for x in a])
    rows = [('gn', r'DarbouxAdam metric', style.COLOR['ours'], 'o', '-'),
            ('right', 'Euclidean / right-inv.', style.COLOR['rsgd_e'], 's', '-'),
            ('expo', 'exponential coord.', style.COLOR['expo'], 'P', '--'),
            ('cayley', 'Cayley coord.', style.COLOR['cayley'], 'X', '--'),
            ('left', 'left-invariant', style.COLOR['rsgd_l'], 'v', '-')]
    for key, lab, c, mk, ls in rows:
        y = np.array([x[key] for x in a])
        ax.loglog(r, y, ls, color=c, marker=mk, ms=3, label=lab, lw=1.3 if key == 'gn' else 1.0)
    ax.set_xlabel('mass ratio of the chain')
    ax.set_ylabel(r'condition number at $S_\star$')
    ax.set_ylim(0.5, 1e10)
    ax.legend(loc='upper left', fontsize=5.8, handlelength=1.6, labelspacing=0.25, borderaxespad=0.1)
    style.panel_label(ax, '(a) Conditioning')

    # (b) equivariance under a canonical change of the input coordinates
    ax = axes[1]
    b = D['b']
    for m in ['adam', 'expo', 'lieadam', 'rsgd_e', 'ours']:
        y = np.maximum(np.array(b[m]), 1e-16)
        t = np.arange(len(y)) * 10
        ax.semilogy(t, y, color=style.COLOR[m], lw=1.3 if m == 'ours' else 1.0,
                    label=style.SHORT[m])
    ax.set_xlabel('iteration')
    ax.set_ylabel(r'$\Vert S_t^{\prime}A-S_t\Vert_F/\Vert S_t\Vert_F$')
    ax.set_ylim(1e-16, 10)
    ax.legend(loc='center right', fontsize=5.8, handlelength=1.4, labelspacing=0.25, ncol=1)
    style.panel_label(ax, '(b) Equivariance')

    # (c) rollout error of symplectic vs non-symplectic perturbations
    ax = axes[2]
    c = D['c']
    k = np.array(c['k'])
    ax.loglog(k, c['sym'], color=style.COLOR['ours'], lw=1.3, label='state error, symplectic')
    ax.loglog(k, c['non'], color=style.COLOR['expo'], lw=1.0, label=r'state error, $\det S=1+\delta$')
    ax.loglog(k, c['Esym'], '--', color=style.COLOR['ours'], lw=1.1, label='energy error, symplectic')
    ax.loglog(k, c['Enon'], '--', color=style.COLOR['expo'], lw=0.9, label=r'energy error, $\det S=1+\delta$')
    ax.set_xlabel('rollout horizon $k$')
    ax.set_ylabel('relative error')
    ax.legend(loc='upper left', fontsize=5.4, handlelength=1.8, labelspacing=0.2)
    style.panel_label(ax, '(c) Rollouts')
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, 'fig_theory.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_theory.png'), dpi=200)


if __name__ == '__main__':
    main()
