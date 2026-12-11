"""Write the LaTeX result tables and macros from the raw runs (best validation step size per method)."""
import math
import os

from results import best_runs, finite
import style

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results', 'tables')

TEACHER_COLS = [
    ('chain8_m1_t0.1', r'$1$', r'$0.1$'),
    ('chain8_m1_t0.45', r'$1$', r'$0.45$'),
    ('chain8_m1e2_t0.1', r'$10^2$', r'$0.1$'),
    ('chain8_m1e2_t0.45', r'$10^2$', r'$0.45$'),
    ('chain8_m1e4_t0.1', r'$10^4$', r'$0.1$'),
    ('chain8_m1e4_t0.45', r'$10^4$', r'$0.45$'),
    ('chain16_m1e2_t0.2', r'$10^2$', r'$0.2$'),
]
METHODS = ['adam', 'penalty', 'cayley', 'expo', 'tri', 'rsgd_l', 'lieadam', 'rsgd_e', 'ours']
ROWNAME = {
    'adam': 'Adam', 'penalty': 'Adam + penalty', 'cayley': 'Cayley coord.',
    'expo': 'Exp. coord.', 'tri': 'Triangular', 'rsgd_l': 'RSGD-L',
    'lieadam': 'LieAdam', 'rsgd_e': 'RSGD-E', 'ours': r'\textbf{\our{}}',
}


def fmt_pct(x):
    """Percent with at most two decimals; values below 0.01% in scientific form."""
    if x is None or not finite(x):
        return r'\failval{div.}'
    p = 100 * x
    if p >= 100:
        return r'\failval{$>$100}'
    if p >= 10:
        return f'{p:.1f}'
    if p >= 0.1:
        return f'{p:.2f}'
    e = int(math.floor(math.log10(p)))
    return f'${p / 10 ** e:.1f}{{\\times}}10^{{{e}}}$'


FLOOR = 1e-13  # relative errors below this are at the level of rounding errors


def fmt_floor(x):
    if x is not None and finite(x) and x < FLOOR:
        return r'$<\!10^{-13}$'
    return fmt_sci(x)


def fmt_mark(x):
    """Errors below the rounding floor tie for the best value: the number in bold. Other errors: the number."""
    if x is not None and finite(x) and x < FLOOR:
        return r'\best{' + fmt_sci(x) + '}'
    return fmt_sci(x)


def fmt_sci(x):
    """Compact scientific notation with one decimal, e.g. 7.9e-14 -> $7.9{\times}10^{-14}$."""
    if x is None or not finite(x):
        return r'\failval{div.}'
    if x >= 0.995:
        return r'\failval{$>$1}'
    e = int(math.floor(math.log10(x)))
    m = x / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f'${m:.1f}{{\\times}}10^{{{e}}}$'


def factor(x):
    """Ratio of two errors: two significant digits below ten, an integer above."""
    if x is None or not finite(x) or x <= 0:
        return '--'
    if x >= 9.95:
        return f'{x:.0f}$\\times$'
    e = math.floor(math.log10(x))
    r = round(x, 1 - e)
    if math.floor(math.log10(r)) != e:
        e += 1
        r = round(x, 1 - e)
    return f'{r:.{max(1 - e, 0)}f}$\\times$'


def epochs_to(r, thr=1e-16):
    """First evaluated epoch whose selected test error (relative MSE) is at most thr; 1e-16 is a test RMSE of 1e-8."""
    if r is None or r.get('diverged') or 'hist' not in r:
        return None
    return next((h['epoch'] for h in r['hist'] if h['test'] <= thr), None)


def metric(r, key):
    if r is None or r.get('diverged'):
        return None
    if key == 'eparam':
        return r.get('energy_param_err')
    if key.startswith('roll'):
        return r['rollout'].get(key[4:])
    if key.startswith('energy'):
        return r['energy'].get(key[6:])
    return r['best'][key]


def teacher_table(key='eparam', kind='teacher', fmt=None, floor_count=False):
    fmt = fmt or fmt_pct
    B = best_runs(kind)
    vals = {(s, m): metric(B.get((s, m)), key) for s, _, _ in TEACHER_COLS for m in METHODS}
    lines = []
    for m in METHODS:
        cells = []
        for s, _, _ in TEACHER_COLS:
            v = vals[(s, m)]
            col = [max(vals[(s, mm)], FLOOR) for mm in METHODS if vals[(s, mm)] is not None and finite(vals[(s, mm)])]
            best = min(col) if col else None
            txt = fmt(v)
            # bold every entry that ties with the best at the printed precision; none if the best is at the floor
            if (v is not None and finite(v) and best is not None and best > FLOOR and txt == fmt(best)
                    and not txt.startswith((r'\best', r'\failval'))):
                txt = r'\best{' + txt + '}'
            cells.append(txt)
        bg = r'\rowcolor{oursbg}' if m == 'ours' else ''
        if floor_count:
            # number of settings in which the method reaches the rounding level
            k = sum(1 for s, _, _ in TEACHER_COLS if vals[(s, m)] is not None and finite(vals[(s, m)]) and vals[(s, m)] < FLOOR)
            kt = f'{k}/{len(TEACHER_COLS)}'
            cells.append(r'\best{' + kt + '}' if k == len(TEACHER_COLS) else kt)
        lines.append(bg + ROWNAME[m] + ' & ' + ' & '.join(cells) + r'\\')
    if floor_count:
        return '\n'.join(lines), vals
    # factor of improvement over the best baseline (errors below the rounding floor count as the floor)
    red = []
    for s, _, _ in TEACHER_COLS:
        o = vals[(s, 'ours')]
        others = [vals[(s, mm)] for mm in METHODS if mm != 'ours' and vals[(s, mm)] is not None and finite(vals[(s, mm)])]
        if o and others:
            red.append(factor(max(min(others), FLOOR) / max(o, FLOOR)))
        else:
            red.append('n/a')
    lines.append(r'\midrule')
    lines.append(r'Best baseline / \our{} & ' + ' & '.join(red) + r'\\')
    return '\n'.join(lines), vals


if __name__ == '__main__':
    import sys
    kind = sys.argv[1] if len(sys.argv) > 1 else 'teacher0'
    t, vals = teacher_table(kind=kind, fmt=fmt_mark, floor_count=(kind == 'teacher0'))
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, f'{kind}_rows.tex'), 'w').write(t + '\n')
    print(t)


LATTICE_COLS = [('fput_alpha_m1e3', r'FPUT-$\alpha$'), ('toda_m1e3', 'Toda'), ('klein_gordon_m1e3', 'Klein--Gordon'),
                ('fput_alpha_m1e4', r'FPUT-$\alpha$, $10^4$')]
LATTICE_METHODS = ['adam', 'cayley', 'expo', 'tri', 'lieadam', 'rsgd_e', 'ours']


def lattice_metric(r, key):
    if r is None or r.get('diverged') or 'best' not in r:
        return None
    if key == 'testE':
        return r.get('test_energy_rel')
    if key.startswith('rollE'):
        k = int(key[5:])
        ro = r.get('rollout_energy_rel')
        return ro[min(k, len(ro) - 1)] if ro else None
    return r['best'].get(key)


def lattice_table(key='testE'):
    B = best_runs('lattice')
    vals = {(s, m): lattice_metric(B.get((s, m)), key) for s, _ in LATTICE_COLS for m in LATTICE_METHODS}
    lines = []
    for m in LATTICE_METHODS:
        cells = []
        for s, _ in LATTICE_COLS:
            v = vals[(s, m)]
            col = [vals[(s, mm)] for mm in LATTICE_METHODS if vals[(s, mm)] is not None and finite(vals[(s, mm)])]
            best = min(col) if col else None
            txt = fmt_sci(v)
            if v is not None and best is not None and txt == fmt_sci(best) and not txt.startswith(r'\failval'):
                txt = r'\best{' + txt + '}'
            cells.append(txt)
        bg = r'\rowcolor{oursbg}' if m == 'ours' else ''
        lines.append(bg + ROWNAME[m] + ' & ' + ' & '.join(cells) + r'\\')
    red = []
    for s, _ in LATTICE_COLS:
        o = vals[(s, 'ours')]
        others = [vals[(s, mm)] for mm in LATTICE_METHODS if mm != 'ours' and vals[(s, mm)] is not None and finite(vals[(s, mm)])]
        red.append(factor(min(others) / o) if o and others else 'n/a')
    lines.append(r'\midrule')
    lines.append(r'Best baseline / \our{} & ' + ' & '.join(red) + r'\\')
    return '\n'.join(lines), vals


ABL_ROWS = [('ours', r'\textbf{\our{} (full)}'), ('ours_noprec', 'no Lyapunov solve'),
            ('ours_scalar', 'one second moment'), ('ours_elem', 'entrywise moment'),
            ('ours_nomom', 'no momentum'), ('ours_geo', 'geodesic step'), ('ours_cayley', 'Cayley step')]
ABL_COLS = [('chain8_m1e2_t0.45', r'$r=10^2$, $\tau=0.45$'), ('chain8_m1e4_t0.1', r'$r=10^4$, $\tau=0.1$'),
            ('chain16_m1e2_t0.2', r'$n=16$, $r=10^2$')]


ABL_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


def ablation_table(kind='teacher0', counts_only=False):
    """Error at the selected step size, and how many step sizes of the grid reach the rounding floor.

    counts_only: only the counts (main-text table), the largest count of each column in bold."""
    B = best_runs(kind)
    from results import all_runs
    A = all_runs(kind)
    lines = []
    for m, name in ABL_ROWS:
        cells = []
        for s, _ in ABL_COLS:
            r = B.get((s, m))
            v = metric(r, 'eparam')
            if not counts_only:
                cells.append(fmt_mark(v))
            # count on the common grid of six step sizes (extensions beyond it only serve the selection)
            rs = [x for x in A.get((s, m), []) if 'best' in x and any(abs(x['lr'] - g) < 1e-12 for g in ABL_GRID)]
            k = sum(1 for x in rs if x.get('energy_param_err') is not None and x['energy_param_err'] < FLOOR)
            cells.append(f'{k}/{len(rs)}')
        bg = r'\rowcolor{oursbg}' if m == 'ours' else ''
        lines.append((bg, name, cells))
    if counts_only:
        top = [max(int(c[j].split('/')[0]) for _, _, c in lines) for j in range(len(ABL_COLS))]
        lines = [(bg, name, [r'\best{' + x + '}' if int(x.split('/')[0]) == top[j] else x for j, x in enumerate(c)])
                 for bg, name, c in lines]
    return '\n'.join(bg + name + ' & ' + ' & '.join(c) + r'\\' for bg, name, c in lines)


FOCUS_COLS = [('testE', 'one-step'), ('rollE100', 'rollout, $k=100$'), ('energy1000', 'energy, $k=1000$'),
              ('defect', 'defect')]


# mean initial energy of the test trajectories (normalizes the energy error)
E0_MEAN = {'fput_alpha_m1e4': 0.31408, 'toda_m1e4': None, 'klein_gordon_m1e4': None}


def focus_metric(r, key):
    """One-step and rollout errors as relative RMS errors in the energy norm (the records store their squares),
    the energy error relative to the mean initial energy, and the symplectic defect."""
    if r is None or r.get('diverged') or 'best' not in r:
        return None
    if key == 'energy1000':
        e = r.get('energy_err')
        v = e[min(1000, len(e) - 1)] if e else None
        e0 = E0_MEAN.get(r.get('system'))
        return v / e0 if v is not None and e0 else v
    if key == 'defect':
        return r.get('defect')
    v = lattice_metric(r, key)
    return math.sqrt(v) if v is not None and finite(v) else v


def lattice_focus_table(system='fput_alpha_m1e4'):
    """One lattice, several metrics: one-step and rollout errors in the energy norm, energy error, defect."""
    B = best_runs('lattice')
    vals = {(m, k): focus_metric(B.get((system, m)), k) for m in LATTICE_METHODS for k, _ in FOCUS_COLS}
    lines = []
    for m in LATTICE_METHODS:
        cells = []
        for k, _ in FOCUS_COLS:
            v = vals[(m, k)]
            col = [vals[(mm, k)] for mm in LATTICE_METHODS if vals[(mm, k)] is not None and finite(vals[(mm, k)])]
            txt = fmt_sci(v)
            if k != 'defect' and v is not None and col and v == min(col):
                txt = r'\best{' + txt + '}'
            cells.append(txt)
        bg = r'\rowcolor{oursbg}' if m == 'ours' else ''
        lines.append(bg + ROWNAME[m] + ' & ' + ' & '.join(cells) + r'\\')
    return '\n'.join(lines), vals
