"""Results of the SympNet experiments (nonlinear lattices and classical systems).

Runs are keyed by (system, squeeze, method); for every key the step size with the lowest validation
error is selected, and its test metrics are reported.  The relative test error is the test MSE in the
observed coordinates divided by the mean squared entry of the test targets in those coordinates
(results/target_scale.json, written by target_scale.py from the datasets and the coordinate change of
experiments/run_sympnet_squeezed.py)."""
import collections
import json
import math
import os

from results import records

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = json.load(open(os.path.join(HERE, '..', 'results', 'target_scale.json')))

LATTICES = ['fput_alpha_m1e3', 'toda_m1e3', 'klein_gordon_m1e3']
CLASSIC = ['pendulum', 'double_pendulum', 'henon_heiles', 'three_body', 'fput']
METHODS = ['adam', 'cayley', 'expo', 'tri', 'lieadam', 'rsgd_e', 'ours_noprec', 'ours']
BASELINES = ['adam', 'cayley', 'expo', 'tri', 'lieadam', 'rsgd_e']
SYSNAME = {
    'fput_alpha_m1e3': r'FPUT-$\alpha$', 'toda_m1e3': 'Toda', 'klein_gordon_m1e3': 'Klein--Gordon',
    'pendulum': 'Pendulum', 'double_pendulum': 'Double pendulum', 'henon_heiles': r'H\'enon--Heiles',
    'three_body': 'Three-body', 'fput': 'FPUT',
}


def _finite(x):
    return x is not None and math.isfinite(x) and x < 1e11


def load(kind):
    runs = collections.defaultdict(list)
    for r in records(kind):
        runs[(r['system'], float(r.get('squeeze', 0.0)), r['method'])].append(r)
    return runs


def best(runs):
    """Run with the lowest validation error among the finished ones; None if all diverged."""
    ok = [r for r in runs if r.get('status') == 'ok' and 'best' in r and _finite(r['best']['val'])]
    return min(ok, key=lambda r: r['best']['val']) if ok else None


def rel_test(r, system, s):
    if r is None:
        return float('nan')
    return r['best']['test'] / SCALE[f'{system}_s{int(s)}']


def table(kind, systems, squeezes):
    """{(system, s, method): (relative test error, run)}"""
    R = load(kind)
    out = {}
    for sy in systems:
        for s in squeezes:
            for m in METHODS:
                b = best(R.get((sy, float(s), m), []))
                out[(sy, s, m)] = (rel_test(b, sy, s), b)
    return out


def ratio(T, sy, s):
    """Best baseline error divided by the error of SymplecticAdam."""
    o = T[(sy, s, 'ours')][0]
    bs = [T[(sy, s, m)][0] for m in BASELINES if math.isfinite(T[(sy, s, m)][0])]
    return min(bs) / o if bs and math.isfinite(o) else float('nan')
