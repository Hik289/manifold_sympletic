"""Load the run records and select, for every (setting, method), the step size with the best
validation error. The reported numbers are the test metrics of that run.

A family of runs is read from runs/<name>/ when that folder exists (after a reproduction), and otherwise from the
packed records results/<name>.jsonl.gz shipped with the repository (one JSON line per run)."""
import collections
import gzip
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDS = os.path.join(HERE, "..", "results")
RUNS = os.path.join(HERE, "..", "runs")
BIG = 1e11
# kind (name used in the analysis code) -> family name of the run folder and of the packed records
FAMILIES = {"teacher0": "chains_exact", "teacher": "chains_noisy", "stress0": "coordinates_exact",
            "stress": "coordinates_noisy", "latsq": "sympnet_lattices", "classic": "sympnet_classic"}


def records(kind):
    """Run records of one family: the raw run folder if it exists, otherwise the packed file in results/."""
    name = FAMILIES.get(kind, kind)
    folder = os.path.join(RUNS, name)
    if os.path.isdir(folder):
        for f in sorted(os.listdir(folder)):
            if f.endswith(".json"):
                try:
                    with open(os.path.join(folder, f)) as fh:
                        yield json.load(fh)
                except (OSError, ValueError):
                    continue
        return
    path = os.path.join(RECORDS, name + ".jsonl.gz")
    if os.path.exists(path):
        with gzip.open(path, "rt") as fh:
            for line in fh:
                yield json.loads(line)


def available(kind):
    """True if run records of this family exist."""
    return next(records(kind), None) is not None


def require(kind, what):
    """True if run records of this family exist; otherwise print why `what` is skipped."""
    if available(kind):
        return True
    name = FAMILIES.get(kind, kind)
    note = "" if kind in FAMILIES else "; an earlier experiment that is not part of the paper, its records are not shipped"
    print(f"skipping {what}: no run records of '{name}' (neither runs/{name}/ nor results/{name}.jsonl.gz{note})")
    return False


def _load(kind):
    runs = collections.defaultdict(list)
    for r in records(kind):
        key = r.get("setting") or r.get("system")
        runs[(key, r["method"])].append(r)
    return runs


def finite(x):
    return x is not None and math.isfinite(x) and x < BIG


def best_runs(kind):
    """{(setting, method): best run}; a run counts only if it finished and its validation error is finite."""
    out = {}
    for k, rs in _load(kind).items():
        ok = [r for r in rs if "best" in r and finite(r["best"]["val"])]
        out[k] = min(ok, key=lambda r: r["best"]["val"]) if ok else dict(rs[0], diverged=True)
    return out


def all_runs(kind):
    return _load(kind)


def settings(kind):
    return sorted(set(k for k, _ in _load(kind)))
