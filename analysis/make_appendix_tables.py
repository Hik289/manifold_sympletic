"""LaTeX tables for the experimental appendix (all values from the raw runs, best validation step size)."""
import json
import math
import os

import make_tables as M
from results import best_runs, all_runs, finite, require

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results', 'tables')


def cell_sci(v, best=None, floor=False):
    """floor=True: errors below the rounding floor print as the green check of Table 3 and are not bolded.
    Bold marks every entry that ties with the best value at the printed precision."""
    fmt = M.fmt_mark if floor else M.fmt_sci
    t = fmt(v)
    if v is None or not finite(v) or best is None or t.startswith((r'\floorok', r'\failval')):
        return t
    if floor and best < M.FLOOR:
        return t
    return r'\best{' + t + '}' if t == fmt(best) else t


def block(kind, key, fmt='sci', cols=M.TEACHER_COLS, floor=False):
    B = best_runs(kind)
    A = all_runs(kind)
    lines = []
    vals = {}
    for m in M.METHODS:
        for s, *_ in cols:
            r = B.get((s, m))
            if key == 'epochs':
                # fastest run over the step-size grid
                es = [M.epochs_to(rr) for rr in A.get((s, m), []) if 'best' in rr]
                es = [e for e in es if e is not None]
                vals[(s, m)] = min(es) if es else None
            elif key == 'eparam':
                vals[(s, m)] = M.metric(r, 'eparam')
            else:
                vals[(s, m)] = M.metric(r, key)
    for m in M.METHODS:
        cells = []
        for s, *_ in cols:
            v = vals[(s, m)]
            col = [vals[(s, mm)] for mm in M.METHODS if vals[(s, mm)] is not None and finite(vals[(s, mm)])]
            best = min(col) if col else None
            if key == 'epochs':
                t = str(v) if v is not None else r'$>$2000'
                cells.append(r'\best{' + t + '}' if v is not None and v == best else t)
            else:
                cells.append(cell_sci(v, best, floor))
        bg = r'\rowcolor{oursbg}' if m == 'ours' else ''
        lines.append(bg + M.ROWNAME[m] + ' & ' + ' & '.join(cells) + r'\\')
    return '\n'.join(lines)


def lr_table(kinds=('teacher0', 'teacher', 'stress0')):
    """Selected step size per method and task family (median over settings), in scientific notation."""
    import math as _m

    def f(v):
        if v >= 1:
            return f'${v:g}$'
        e = int(_m.floor(_m.log10(v) + 1e-9))
        mant = v / 10 ** e
        return f'$10^{{{e}}}$' if abs(mant - 1) < 1e-6 else f'${mant:g}{{\\times}}10^{{{e}}}$'

    rows = []
    for m in M.METHODS:
        cells = []
        for k in kinds:
            B = best_runs(k)
            lrs = sorted(r['lr'] for (s, mm), r in B.items() if mm == m and not r.get('diverged'))
            cells.append(f(lrs[len(lrs) // 2]) if lrs else '')
        bg = r'\rowcolor{oursbg}' if m == 'ours' else ''
        rows.append(bg + M.ROWNAME[m] + ' & ' + ' & '.join(cells) + r'\\')
    return '\n'.join(rows)


def stress_rows(kind='stress0'):
    cols = [(f'chain8_m1_t0.2_s{s}', s) for s in ['0', '0.5', '1', '1.5', '2', '2.5', '3']]
    return block(kind, 'eparam', cols=cols, floor=True)


def cost_rows():
    C = json.load(open(os.path.join(HERE, '..', 'results', 'cost.json')))
    rows = []
    for m in M.METHODS:
        cells = [f'{C[f"{n}_{m}"]:.2f}' for n in [4, 8, 16, 32]]
        bg = r'\rowcolor{oursbg}' if m == 'ours' else ''
        rows.append(bg + M.ROWNAME[m] + ' & ' + ' & '.join(cells) + r'\\')
    return '\n'.join(rows)


if __name__ == '__main__':
    outs = {
        'app_teacher0_epochs_rows.tex': block('teacher0', 'epochs'),
        'app_teacher_noisy_rows.tex': block('teacher', 'eparam'),
        'app_teacher_noisy_roll_rows.tex': block('teacher', 'roll1000'),
        'app_teacher_noisy_energy_rows.tex': block('teacher', 'energy10000'),
        'app_stress_rows.tex': stress_rows('stress0'),
        'app_lr_rows.tex': lr_table(),
        'app_cost_rows.tex': cost_rows(),
        'ablation_rows.tex': M.ablation_table('teacher0'),
        'ablation_main_rows.tex': M.ablation_table('teacher0', counts_only=True),
    }
    if require('lattice', 'app_lattice_roll_rows.tex'):
        outs['app_lattice_roll_rows.tex'] = M.lattice_table('rollE100')[0]
    os.makedirs(OUT, exist_ok=True)
    for f, t in outs.items():
        open(os.path.join(OUT, f), 'w').write(t + '\n')
        print('wrote', f)
