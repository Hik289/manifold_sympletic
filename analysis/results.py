"""Load the run records and select, for every (setting, method), the step size with the best
validation error. The reported numbers are the test metrics of that run."""
import collections
import gzip
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDS = os.path.join(HERE, "..", "results")
RUNS = os.path.join(HERE, "..", "runs")
BIG = 1e11
FAMILIES = {"teacher0": "chains_exact", "teacher": "chains_noisy", "stress0": "coordinates_exact",
            "stress": "coordinates_noisy"}


def _records(kind):
    """Run records of one family: the packed file in results/, or the raw run folder if it exists."""
    name = FAMILIES.get(kind, kind)
    folder = os.path.join(RUNS, name)
    if os.path.isdir(folder):
        for f in sorted(os.listdir(folder)):
            if f.endswith(".json"):
                try:
                    yield json.load(open(os.path.join(folder, f)))
                except Exception:
                    continue
        return
    path = os.path.join(RECORDS, name + ".jsonl.gz")
    if os.path.exists(path):
        with gzip.open(path, "rt") as fh:
            for line in fh:
                yield json.loads(line)


def _load(kind):
    runs = collections.defaultdict(list)
    for r in _records(kind):
        key = r.get("setting") or r.get("system")
        runs[(key, r["method"])].append(r)
    return runs


def finite(x):
    return x is not None and math.isfinite(x) and x < BIG


def best_runs(kind):
    """{(setting, method): run with the best validation error}; runs that diverged are marked."""
    out = {}
    for k, rs in _load(kind).items():
        ok = [r for r in rs if "best" in r and finite(r["best"]["val"])]
        out[k] = min(ok, key=lambda r: r["best"]["val"]) if ok else dict(rs[0], diverged=True)
    return out


def all_runs(kind):
    return _load(kind)
