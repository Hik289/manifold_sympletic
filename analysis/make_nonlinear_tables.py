"""Rows of the appendix tables for the SympNet experiments (nonlinear lattices and classical systems).

Every cell is the metric of the step size with the lowest validation error.  Relative test errors are given
in units of 1e-5 with two significant digits.  Bold: best among the six baselines and DarbouxAdam (the
ablation row is not ranked).  Last row: best baseline divided by DarbouxAdam."""
import math
import os

import nonlinear as NL
from results import require

HERE = os.path.dirname(os.path.abspath(__file__))
SEC = os.path.join(HERE, '..', 'results', 'tables')
ROWNAME = {
    'adam': 'Adam', 'cayley': 'Cayley coord.', 'expo': 'Exp. coord.',
    'tri': 'Triangular', 'lieadam': 'LieAdam', 'rsgd_e': 'RSGD-E',
    'ours_noprec': r'\our{}, no Lyapunov solve', 'ours': r'\textbf{\our{} (ours)}',
}
RANKED = NL.BASELINES + ['ours']
DIV = r'\failval{div.}'


def two_sig(x):
    """Two significant digits, no exponent: 0.069, 0.69, 6.9, 69, 690, 6900, 69000."""
    if x is None or not math.isfinite(x):
        return DIV
    e = math.floor(math.log10(x))
    r = round(x, 1 - e)
    if math.floor(math.log10(r)) != e:     # rounding carried into the next decade, e.g. 0.9996 -> 1.0
        e += 1
        r = round(x, 1 - e)
    if r >= 10:
        return f'{int(round(r)):d}'
    return f'{r:.{max(1 - e, 0)}f}'


def gain(x):
    """Ratio of two errors: two significant digits below ten, an integer above (as in Table 3)."""
    if not math.isfinite(x):
        return '--'
    return (f'{x:.0f}' if x >= 9.95 else two_sig(x)) + '$\\times$'


def rows(values, cols, scale=1e5, fmt=two_sig):
    """values[(col, method)] -> float.  Returns the LaTeX rows."""
    out = []
    best = {c: min((values[(c, m)] for m in RANKED if math.isfinite(values[(c, m)])), default=None) for c in cols}
    for m in NL.METHODS:
        if m == 'ours_noprec':
            out.append(r'\midrule')
        cells = []
        for c in cols:
            v = values[(c, m)]
            t = fmt(v * scale) if math.isfinite(v) else DIV
            if m in RANKED and best[c] is not None and math.isfinite(v) and t == fmt(best[c] * scale):
                t = r'\best{' + t + '}'
            cells.append(t)
        bg = r'\rowcolor{oursbg}' if m == 'ours' else ''
        out.append(bg + ROWNAME[m] + ' & ' + ' & '.join(cells) + r'\\')
    g = []
    for c in cols:
        o = values[(c, 'ours')]
        bs = [values[(c, m)] for m in NL.BASELINES if math.isfinite(values[(c, m)])]
        g.append(gain(min(bs) / o) if bs and math.isfinite(o) else '--')
    out.append(r'\midrule')
    out.append(r'Best baseline / \our{} & ' + ' & '.join(g) + r'\\')
    return '\n'.join(out) + '\n'


def metric_values(kind, systems, squeezes, metric):
    R = NL.load(kind)
    vals = {}
    for sy in systems:
        for s in squeezes:
            for m in NL.METHODS:
                b = NL.best(R.get((sy, float(s), m), []))
                if b is None:
                    v = float('nan')
                elif metric == 'rel_test':
                    v = NL.rel_test(b, sy, s)
                elif metric == 'energy':
                    v = b.get('test_energy_rel', float('nan'))
                elif metric.startswith('roll'):
                    k = int(metric[4:])
                    ro = b.get('rollout_rel') or []
                    v = ro[k] if k < len(ro) and ro[k] < 10.0 else float('nan')   # relative error above 10: left the energy shell
                vals[((sy, s), m)] = v
    return vals


def classic_rows(squeezes=(0, 2, 3)):
    """Rows (system, squeeze) x columns (methods, gain) of relative test errors in units of 1e-5."""
    vals = metric_values('classic', NL.CLASSIC, list(squeezes), 'rel_test')
    out = []
    for i, sy in enumerate(NL.CLASSIC):
        if i:
            out.append(r'\midrule')
        for j, sq in enumerate(squeezes):
            row = [vals[((sy, sq), m)] for m in NL.METHODS]
            best = min(v for m, v in zip(NL.METHODS, row) if m in RANKED and math.isfinite(v))
            cells = []
            for m, v in zip(NL.METHODS, row):
                t = two_sig(v * 1e5) if math.isfinite(v) else DIV
                if m in RANKED and math.isfinite(v) and t == two_sig(best * 1e5):
                    t = r'\best{' + t + '}'
                if m == 'ours':
                    t = r'\cellcolor{oursbg}' + t
                cells.append(t)
            o = vals[((sy, sq), 'ours')]
            bs = [vals[((sy, sq), m)] for m in NL.BASELINES if math.isfinite(vals[((sy, sq), m)])]
            g = gain(min(bs) / o) if bs and math.isfinite(o) else '--'
            name = (r'\multirow{%d}{*}{%s}' % (len(squeezes), NL.SYSNAME[sy])) if j == 0 else ''
            out.append(name + f' & ${sq}$ & ' + ' & '.join(cells) + r' & ' + g + r'\\')
    return '\n'.join(out) + '\n'


def main():
    os.makedirs(SEC, exist_ok=True)
    if require('latsq', 'app_latsq_*_rows.tex'):
        lattices()
    if require('classic', 'app_classic_rows.tex'):
        open(os.path.join(SEC, 'app_classic_rows.tex'), 'w').write(classic_rows())
        print(open(os.path.join(SEC, 'app_classic_rows.tex')).read())


def lattices():
    sq = [0, 1, 2, 3]
    cols = [(sy, s) for sy in NL.LATTICES for s in sq]
    open(os.path.join(SEC, 'app_latsq_rows.tex'), 'w').write(rows(metric_values('latsq', NL.LATTICES, sq, 'rel_test'), cols))
    open(os.path.join(SEC, 'app_latsq_energy_rows.tex'), 'w').write(
        rows(metric_values('latsq', NL.LATTICES, sq, 'energy'), cols, scale=1e3))
    for k in (10,):
        open(os.path.join(SEC, f'app_latsq_roll{k}_rows.tex'), 'w').write(
            rows(metric_values('latsq', NL.LATTICES, sq, f'roll{k}'), cols, scale=1e2))


if __name__ == '__main__':
    main()
