"""Write results/tables/results_macros.tex: every number quoted in the text, computed from the raw runs."""
import math
import os

import make_tables as M
from results import best_runs, all_runs, finite, require

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results', 'tables', 'results_macros.tex')


def sci(x):
    e = int(math.floor(math.log10(x)))
    m = x / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f'{m:.1f}{{\\times}}10^{{{e}}}'


def order(x):
    """Rounded order of magnitude of a ratio, e.g. 5600 -> '10^{3.7}' or '5600'."""
    return f'{x:,.0f}'.replace(',', '\\,') if x < 1e5 else f'10^{{{math.log10(x):.1f}}}'


def best_base(B, s, key='eparam', exclude=('ours',)):
    vals = [(M.metric(B.get((s, m)), key), m) for m in M.METHODS if m not in exclude]
    vals = [(v, m) for v, m in vals if v is not None and finite(v)]
    return min(vals) if vals else (None, None)


def main():
    out = {}
    T = best_runs('teacher0')
    settings = [s for s, _, _ in M.TEACHER_COLS]
    ours = [M.metric(T.get((s, 'ours')), 'eparam') for s in settings]
    ours = [v for v in ours if v is not None]
    if ours:
        out['OursMaxErr'] = sci(max(ours))
        out['OursMinErr'] = sci(min(ours))
    for tag, s in [('RfourA', 'chain8_m1e4_t0.1'), ('RfourB', 'chain8_m1e4_t0.45'), ('RtwoA', 'chain8_m1e2_t0.1'),
                   ('RtwoB', 'chain8_m1e2_t0.45'), ('Sixteen', 'chain16_m1e2_t0.2')]:
        o = M.metric(T.get((s, 'ours')), 'eparam')
        b, bm = best_base(T, s)
        if o and b:
            out[f'Ours{tag}'] = sci(o)
            out[f'Base{tag}'] = sci(b)
            out[f'Gap{tag}'] = order(max(b, M.FLOOR) / max(o, M.FLOOR))
            out[f'BaseName{tag}'] = M.ROWNAME[bm]
    for m in ['cayley', 'expo', 'tri', 'rsgd_e', 'lieadam', 'adam', 'penalty', 'rsgd_l']:
        v = M.metric(T.get(('chain8_m1e4_t0.45', m)), 'eparam')
        if v is not None and finite(v):
            out[f'Nyq{m.replace("_", "")}'] = sci(v)
    # step-size robustness at r = 1e4
    A = all_runs('teacher0')
    rs = [r for r in A.get(('chain8_m1e4_t0.1', 'ours'), []) if 'best' in r]
    if rs:
        lrs = sorted(r['lr'] for r in rs)
        out['OursLrMin'], out['OursLrMax'] = f'{lrs[0]:g}', f'{lrs[-1]:g}'
        out['OursLrWorst'] = sci(max(r['energy_param_err'] for r in rs))
    coord = [r['energy_param_err'] for m in ('cayley', 'expo', 'tri') for r in A.get(('chain8_m1e4_t0.1', m), [])
             if 'best' in r and finite(r.get('energy_param_err'))]
    if coord:
        out['CoordMinRfourA'] = sci(min(coord))
    rs = [r for r in A.get(('chain8_m1e4_t0.1', 'rsgd_e'), []) if 'best' in r]
    if rs:
        good = [r for r in rs if r['energy_param_err'] < 1e-8]
        out['RsgdGoodCount'] = str(len(good))
    # noisy observations: epochs to reach 1.5x the final test error and energy error after 1e4 steps
    N = best_runs('teacher')
    s = 'chain8_m1e4_t0.1'

    def ep15(r):
        if r is None or r.get('diverged'):
            return None
        f = r['best']['test']
        return next((h['epoch'] for h in r['hist'] if h['test'] <= 1.5 * f), None)
    eo = ep15(N.get((s, 'ours')))
    eb = [ep15(N.get((s, m))) for m in M.METHODS if m != 'ours']
    eb = [e for e in eb if e is not None]
    if eo and eb:
        out['NoisyEpOurs'], out['NoisyEpBase'] = str(eo), str(min(eb))
    v = M.metric(N.get((s, 'ours')), 'energy10000')
    b, bm = best_base(N, s, 'energy10000')
    if v and b:
        out['NoisyEnergyOurs'], out['NoisyEnergyBase'] = sci(v), sci(b)
    a = M.metric(N.get((s, 'adam')), 'energy10000')
    if a:
        out['NoisyEnergyAdam'] = sci(a)
    # stress test
    S = best_runs('stress0')
    for sq, tag in [('3', 'Three'), ('0', 'Zero'), ('2', 'Two'), ('2.5', 'TwoHalf')]:
        st = f'chain8_m1_t0.2_s{sq}'
        o = M.metric(S.get((st, 'ours')), 'eparam')
        b, bm = best_base(S, st)
        if o and b:
            out[f'Stress{tag}Ours'], out[f'Stress{tag}Base'] = sci(o), sci(b)
            out[f'Stress{tag}BaseName'] = M.ROWNAME[bm]
    # lattices
    L = best_runs('lattice') if require('lattice', 'the Lattice* macros') else {}
    gaps = []
    for s, name in M.LATTICE_COLS:
        o = M.lattice_metric(L.get((s, 'ours')), 'testE')
        vals = [M.lattice_metric(L.get((s, m)), 'testE') for m in M.LATTICE_METHODS if m != 'ours']
        vals = [v for v in vals if v is not None and finite(v)]
        if o and vals:
            gaps.append(min(vals) / o)
    if gaps:
        out['LatticeWins'] = str(sum(g > 1.03 for g in gaps))
        out['LatticeN'] = str(len(gaps))
        out['LatticeGapMax'] = f'{max(gaps):.1f}'
    lines = [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(out.items())]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
