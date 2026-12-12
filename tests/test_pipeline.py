"""Fast checks of the experiment pipeline: the step-size grids of the shipped run records and two-epoch runs of the
training scripts on tiny data."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")
sys.path.insert(0, EXP)
import make_jobs  # noqa: E402


def run(args, cwd=EXP):
    env = dict(os.environ, PYTHONPATH=ROOT, OMP_NUM_THREADS="1")
    subprocess.run([sys.executable] + args, cwd=cwd, env=env, check=True, capture_output=True, text=True)


@pytest.mark.parametrize("family,name", [("chains", "chains_exact"), ("chains", "chains_noisy"),
                                         ("coordinates", "coordinates_exact"),
                                         ("sympnet_lattices", "sympnet_lattices"),
                                         ("sympnet_classic", "sympnet_classic")])
def test_recorded_grids_extend_base_grids(family, name):
    """Every recorded grid is the base grid of the paper plus edge extensions."""
    paper = make_jobs.paper_grid(name)
    base = {(s, None if q is None else float(q), m): v for (s, q, m), v in make_jobs.base_grid(family).items()}
    assert set(paper) == set(base)
    assert all(set(base[k]) <= set(paper[k]) for k in base)


def test_teacher_runner(tmp_path):
    run(["run_teacher_batched.py", "--setting", "chain8_m1e2_t0.45", "--method", "ours", "--lrs", "1e-3,1e-2",
         "--noise", "0", "--epochs", "2", "--eval_every", "1", "--outdir", str(tmp_path)])
    r = json.load(open(tmp_path / "chain8_m1e2_t0.45__ours__0.01.json"))
    assert r["status"] == "ok" and r["defect"] < 1e-10 and "energy_param_err" in r


def test_sympnet_runner(tmp_path):
    run(["make_data.py", str(tmp_path), "pendulum", "--quick"])
    run(["run_sympnet_squeezed.py", "--system", "pendulum", "--method", "ours", "--lrs", "1e-3", "--squeeze", "2",
         "--epochs", "2", "--eval_every", "1", "--data", str(tmp_path), "--outdir", str(tmp_path)])
    r = json.load(open(tmp_path / "pendulum_s2__ours__0.001.json"))
    assert r["status"] == "ok" and r["defect"] < 1e-10 and r["squeeze"] == 2.0
