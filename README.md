<div align="center">
  <h1>SymplecticAdam: Covariance-Whitened Adaptive Optimization on the Symplectic Group</h1>
  <p>
    <a href="#-citation"><img alt="ICML 2027" src="https://img.shields.io/badge/ICML-2027-4b44ce.svg"></a>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
    <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg"></a>
    <a href="https://pytorch.org"><img alt="PyTorch 1.12+" src="https://img.shields.io/badge/PyTorch-1.12%2B-EE4C2C.svg"></a>
    <a href="tests"><img alt="Tests" src="https://img.shields.io/badge/tests-pytest-0A9EDC.svg"></a>
  </p>
  <p>Official code for an optimizer that trains symplectic weights with canonical updates: every iterate is exactly symplectic, and the steps do not depend on the canonical coordinates of the data.</p>
  <p align="center">
    <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
    <a href="#-theory"><b>Theory</b></a> &nbsp;·&nbsp;
    <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
    <a href="#-installation"><b>Installation</b></a> &nbsp;·&nbsp;
    <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
    <a href="#-reproducing-the-experiments"><b>Reproducing the Experiments</b></a> &nbsp;·&nbsp;
    <a href="#-citation"><b>Citation</b></a>
  </p>
</div>

> Learned flow maps of Hamiltonian systems keep phase-space volume and energy over long rollouts only if they are
> symplectic. Physical coordinates, however, are squeezed by masses and units, and every fixed metric on the
> symplectic group inherits this squeeze. SymplecticAdam measures its steps in the Gauss–Newton metric of the layer
> outputs and moves the weight along the flow of a quadratic Hamiltonian, so its iterates stay exactly symplectic
> and its conditioning does not depend on the physics.

<p align="center">
  <img src="assets/main_figure.png" width="96%" alt="One step of SymplecticAdam on a symplectic weight">
</p>
<p align="center"><sub><b>One step of SymplecticAdam.</b> Top: steps 1–5 on a symplectic weight. Bottom: level sets in
squeezed coordinates under a fixed metric and under the Lyapunov metric, the input moments kept between steps, and the
guarantees. Tiles show the sign patterns of the matrices for <i>n</i> = 3.</sub></p>

## 📌 At a Glance

| Question | Answer |
| :-- | :-- |
| **Problem** | Train weights $S$ with $S^\top JS=J$ (SympNet modules, canonical transformations, linear Hamiltonian models) when the canonical coordinates of the data are squeezed. |
| **Method** | Force $F=\mathrm{sym}(J^\top GS^\top)$, Lyapunov preconditioning $\widetilde HC+C\widetilde H=2F$ with the output covariance $C$, Adam moments of the rotation and squeeze parts, canonical update $S\leftarrow e^{-\eta JU}S$. |
| **Guarantees** | Exact symplecticity for every step size, equivariance under canonical changes of the input coordinates, condition number one at linear Hamiltonian teachers, rollout error linear in the horizon. |
| **Cost per step** | One symmetric eigendecomposition and one matrix exponential of size $2n$. |
| **Fast check** | `python -m pytest tests -q` |
| **Reproduction** | `bash scripts/reproduce_chains.sh`, `bash scripts/reproduce_coordinates.sh` (each with `NOISE=0.01` for noisy data), `bash scripts/reproduce_sympnets.sh lattices` |

## 🧩 Method

A symplectic weight acts on phase-space vectors $x=(q,p)\in\mathbb{R}^{2n}$ and satisfies $S^\top JS=J$, where $J$
maps $(q,p)$ to $(p,-q)$. Every tangent direction of the symplectic group is a Hamiltonian
matrix $JH$ with $H$ symmetric, so SymplecticAdam works with symmetric matrices throughout.

1. **Force.** Moving the layer outputs by the flow $e^{\epsilon JH}$ changes the loss at the rate
   $\langle F,H\rangle$ with $F=\mathrm{sym}(J^\top GS^\top)$, where $G$ is the Euclidean gradient.
2. **Lyapunov solve.** The output covariance $C=S\widehat C_{\mathrm{in}}S^\top$ defines the Gauss–Newton metric
   $\langle H,H\rangle_C=\mathrm{tr}(HCH)$. Its gradient $\widetilde H$ solves $\widetilde HC+C\widetilde H=2F$ and is computed from one
   eigendecomposition of $C$.
3. **Moments.** Momentum of the symmetric matrices $\widetilde H_t$ needs no transport. The rotation part
   $\widetilde H_{\mathfrak k}=\frac12(\widetilde H-J\widetilde HJ)$ and the squeeze part
   $\widetilde H_{\mathfrak p}=\frac12(\widetilde H+J\widetilde HJ)$ get separate second moments.
4. **Canonical update.** $S_{t+1}=e^{-\eta_tJU_t}S_t$ is the time-$\eta_t$ flow of the quadratic Hamiltonian
   $\frac12x^\top U_tx$, so every iterate is symplectic for every step size.

## 📐 Theory

The paper proves the following results; the appendix has complete proofs.

| Property | SymplecticAdam | Other ways to train symplectic weights |
| :-- | :-- | :-- |
| Constraint $S^\top JS=J$ | exact for every step size | exact (Riemannian), drifts (penalty) |
| Inputs $x\mapsto Ax$, $A$ symplectic | iterates $S_tA^{-1}$, exactly | not equivariant |
| Metric | Fisher information $\sigma^{-2}\mathrm{tr}(HCH)$ of a symplectic layer | fixed metric |
| Condition number at the teacher | $1$ | $\kappa(\Sigma)$, at least the mass ratio of a chain |
| Local iterations to accuracy $\varepsilon$ | contraction $1-\eta$ at every mass ratio | at least $\frac{\kappa(\Sigma)-1}{4}\log\frac{1}{2\varepsilon}$ |
| Change of $\log\sigma_i(S)$ per step | at most $\eta\Vert U_{\mathfrak p}\Vert_2$ | unbounded for additive steps |
| Rollout error after $k$ steps | at most linear in $k$ | at least $\vert\vert\det S\vert^{k/2n}-1\vert$ if $\vert\det S\vert\neq1$ |
| Statistics | attains the Cramér–Rao bound $\sigma^2n(2n+1)/m$ | $\sigma^2\cdot4n^2/m$ without the constraint |

## 📊 Results

All methods train the same model on the same data for 2000 epochs from the identity. The step size of every method
is selected by validation error from its grid, and each configuration is trained once.

**Mass–spring chains with exact data.** Relative error of the learned map in the energy norm; $r$ is the mass
ratio and $\tau$ the sampling interval as a fraction of the shortest period. Bold: errors below $10^{-13}$, the level
of double-precision rounding, which count as equal. Floor: number of the seven settings at the rounding level.

| Method | $r=1$, $\tau=0.1$ | $r=1$, $\tau=0.45$ | $r=10^2$, $\tau=0.1$ | $r=10^2$, $\tau=0.45$ | $r=10^4$, $\tau=0.1$ | $r=10^4$, $\tau=0.45$ | $n=16$, $r=10^2$ | Floor |
| :-- | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| Adam, unconstrained | **1.7e-16** | **1.5e-16** | 5.9e-8 | 9.7e-11 | 3.4e-7 | 1.4e-5 | 2.4e-7 | 2/7 |
| Adam + penalty | 2.3e-6 | 2.9e-11 | 1.5e-5 | 5.5e-6 | 7.6e-4 | 6.8e-3 | 6.8e-5 | 0/7 |
| Cayley coordinates | **5.6e-16** | 1.5e-1 | 7.4e-13 | 4.9e-5 | 6.7e-10 | 2.7e-2 | 1.6e-13 | 1/7 |
| Exponential coordinates | **3.4e-16** | 2.9e-2 | 1.5e-9 | 4.2e-5 | 2.1e-6 | 2.7e-2 | 2.7e-9 | 1/7 |
| Triangular factors | 2.4e-8 | **1.6e-15** | 2.2e-8 | **6.7e-15** | 2.4e-5 | 9.5e-8 | 1.0e-7 | 2/7 |
| RSGD, left-invariant | **9.3e-14** | 1.7e-13 | 4.1e-13 | 1.5e-12 | 1.6e-1 | &gt;1 | 2.3e-13 | 1/7 |
| Lie-algebra Adam | **3.6e-14** | **1.5e-14** | 3.5e-9 | **3.3e-14** | 3.4e-12 | 3.4e-11 | **3.2e-14** | 4/7 |
| RSGD, Euclidean | **1.2e-14** | **8.1e-15** | **1.9e-14** | **1.4e-14** | 2.5e-10 | 1.5e-10 | **2.1e-14** | 5/7 |
| **SymplecticAdam (ours)** | **2.4e-15** | **9.9e-15** | **2.8e-15** | **1.1e-14** | **1.1e-14** | **6.6e-15** | **7.2e-15** | **7/7** |

SymplecticAdam is the only method that learns the teacher to the rounding level at every mass ratio. As the masses
spread, the condition number of every fixed geometry grows with the mass ratio and the other methods stall, while
the metric of SymplecticAdam matches the curvature of the loss at every mass ratio.

<p align="center">
  <img src="assets/fig_teacher.png" width="96%" alt="Training curves, step sizes, squeezed coordinates and noisy rollouts on mass-spring chains">
</p>

(a) SymplecticAdam reaches the rounding level at the first evaluation. (b) Every step size of the grid works, so the
step size is easy to choose. (c) In squeezed canonical coordinates $x'=Ax$ only the rounding error of the squeezed
coordinates remains, while every other method has an error above $0.1$ at $s=3$. (d) With one percent observation
noise, the exact methods keep the energy error of long rollouts bounded, and SymplecticAdam keeps it lowest.

**SympNets on nonlinear lattices.** G-SympNets with seven symplectic weights on FPUT-α, Toda and Klein–Gordon
lattices (16 sites, masses spread over a ratio of $10^3$), observed in squeezed canonical coordinates with squeeze $s$.

<p align="center">
  <img src="assets/fig_nonlinear.png" width="96%" alt="Relative test error of SympNets on nonlinear lattices versus the squeeze of the coordinates">
</p>

| Relative test error at $s=3$ ($\times10^{-5}$) | FPUT-α | Toda | Klein–Gordon |
| :-- | :--: | :--: | :--: |
| Best other method | 800 | 790 | 710 |
| SymplecticAdam without the Lyapunov solve | 180 | 170 | 230 |
| **SymplecticAdam (ours)** | **5.2** | **47** | **5.0** |
| **Gain** | **154×** | **17×** | **141×** |

The gain grows with the squeeze: a squeeze makes the input covariance of the first layer ill-conditioned, and the
Lyapunov solve whitens the force with exactly this covariance. SymplecticAdam also trains much faster (panel d).

**Ablations.** Number of the six step sizes $10^{-4},\dots,3\times10^{-2}$ at which each variant learns a chain to the
rounding level. Without the Lyapunov solve the method becomes right-invariant Riemannian Adam and fails at mass
ratio $10^4$.

| Variant | $r=10^2$, $\tau=0.45$ | $r=10^4$, $\tau=0.1$ | $n=16$, $r=10^2$ |
| :-- | :--: | :--: | :--: |
| **SymplecticAdam (full)** | 4/6 | **6/6** | **6/6** |
| no Lyapunov solve | 4/6 | 0/6 | **6/6** |
| one second moment | **6/6** | **6/6** | 5/6 |
| entrywise moment | 3/6 | 0/6 | 2/6 |
| no momentum | 4/6 | **6/6** | **6/6** |
| geodesic step | 2/6 | 3/6 | 3/6 |
| Cayley step | 3/6 | 4/6 | **6/6** |

**Noisy observations at mass ratio $10^4$.** Energy error of rollouts of the learned maps at both sampling intervals.

<p align="center">
  <img src="assets/fig_noisy.png" width="55%" alt="Energy error of rollouts with noisy observations">
</p>

**Numerical checks of the theory.** The condition number of the loss at the teacher is one in the metric of
SymplecticAdam at every mass ratio (a), its iterates in canonically transformed coordinates coincide with the
original ones to rounding error (b), and symplectic estimates have rollout errors that grow linearly rather
than geometrically (c).

<p align="center">
  <img src="assets/fig_theory.png" width="96%" alt="Numerical checks of the theory">
</p>

## 💻 Installation

```bash
git clone https://github.com/Hik289/manifold_sympletic.git
cd manifold_sympletic

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[analysis,test]"
```

## 🚀 Quick Start

```python
import torch
from symplecticadam import SymplecticAdam, Jmat

torch.set_default_dtype(torch.float64)
n = 4                                        # degrees of freedom; phase space has dimension 2n
S = torch.nn.Parameter(torch.eye(2 * n))     # a symplectic weight, here the identity
opt = SymplecticAdam([S], lr=1e-3)

for x, y in loader:                          # x, y: (batch, 2n) phase-space states
    loss = ((x @ S.T - y) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.observe(0, x)                        # inputs of parameter 0, used for the output covariance
    opt.step()                               # S stays exactly symplectic

J = Jmat(n)
print(torch.linalg.matrix_norm(S.T @ J @ S - J))   # of the order of 1e-15
```

In a network, call `observe(i, x_i)` with the input of every symplectic weight `i` before `step()`; all other
parameters can use any optimizer. `symplecticadam.SympAdam` exposes the variants of the paper (right- or
left-invariant geometry, scalar, split or entrywise second moments, exponential, geodesic or Cayley steps).

## 🔁 Reproducing the Experiments

The run records of the paper are in `results/` (one JSON line per run, with training curves and rollout errors), so
every figure and table can be rebuilt without retraining:

```bash
bash scripts/make_figures.sh     # figures in figures/, LaTeX table bodies in results/tables/, Markdown tables on stdout
```

| Paper | Script in `analysis/` | Output |
| :-- | :-- | :-- |
| Figure 1 (one step of SymplecticAdam) | `main_figure.py` | `figures/main_figure.pdf` |
| Figure 2 (numerical checks of the theory) | `fig_theory.py` | `figures/fig_theory.pdf` |
| Figure 3 (chains, squeezed coordinates, noisy rollouts) | `fig_teacher.py` | `figures/fig_teacher.pdf` |
| Figure 4 (SympNets on squeezed lattices) | `fig_nonlinear.py` | `figures/fig_nonlinear.pdf` |
| Appendix figures (training curves, noisy rollouts) | `fig_appendix.py`, `fig_noisy.py` | `figures/fig_app_curves.pdf`, `figures/fig_noisy.pdf` |
| Table of the chains with exact data | `make_tables.py` | `results/tables/teacher0_rows.tex` |
| Ablations and appendix tables of the chains | `make_appendix_tables.py` | `results/tables/ablation_*rows.tex`, `app_*_rows.tex` |
| Appendix tables of the SympNets | `make_nonlinear_tables.py` | `results/tables/app_latsq_*rows.tex`, `app_classic_rows.tex` |
| Table of numerical checks | `numerical_checks.py` | `results/tables/checks_rows.tex` |
| Numbers quoted in the text | `make_macros.py` | `results/tables/results_macros.tex` |

To retrain, each script writes a job list and runs it with `WORKERS` parallel processes of one CPU thread each. The
job lists repeat the settings, methods and step sizes of the run records: the base grid of each method (step sizes
$10^k$ and $3\cdot10^k$), extended by one decade at a time while the selected step size lay on an edge of the grid
(`--grid base` keeps the base grids only). New runs are written to `runs/<family>/`, which the analysis scripts read
instead of `results/` once it exists.

```bash
bash scripts/reproduce_chains.sh                  # mass-spring chains, exact data
NOISE=0.01 bash scripts/reproduce_chains.sh       # one percent observation noise
bash scripts/reproduce_coordinates.sh             # the balanced chain in squeezed canonical coordinates
bash scripts/reproduce_sympnets.sh                # SympNets on nonlinear lattices and classical systems
bash scripts/make_figures.sh                      # figures and tables from the new runs
```

`reproduce_sympnets.sh` first writes the datasets to `data/` (`lattices` or `classic` as first argument runs one
family, `DEVICE=cuda` trains on a GPU). The datasets alone are generated by

```bash
cd experiments
python make_data.py ../data fput_alpha_m1e3,toda_m1e3,klein_gordon_m1e3,pendulum,double_pendulum,henon_heiles,three_body,fput
```

The datasets are deterministic, except that the initial states of the Toda chain are drawn from a Gaussian whose
covariance has repeated eigenvalues, so its data, and the Toda numbers of a retraining, can differ slightly between
numerical libraries.

Every reproduction script accepts `--quick` for a two-epoch smoke test on one setting (outputs in `runs/smoke/`), and
`bash scripts/smoke_test.sh` runs the tests, all smoke tests and all figures and tables in about a minute.

| Experiment | Script | Settings | Runs | CPU time per run |
| :-- | :-- | :-- | :--: | :-- |
| Mass–spring chains | `reproduce_chains.sh` | 7 chains, 9 methods, 6 ablations on 3 chains | 576 exact, 548 noisy | about 20 s |
| Squeezed coordinates | `reproduce_coordinates.sh` | squeeze $s=0,0.5,\dots,3$, 9 methods | 374 exact, 252 noisy | about 20 s |
| SympNets on lattices | `reproduce_sympnets.sh lattices` | 3 lattices, $s=0,1,2,3$, 8 methods | 708 | about 4 min |
| SympNets on classical systems | `reproduce_sympnets.sh classic` | 5 systems, $s=0,2,3$, 8 methods | 899 | about 2 min |

The remaining inputs of the figures and tables are recomputed by

```bash
python analysis/theory_checks.py     # results/theory_checks.json (Figure 2 and the table of numerical checks)
python analysis/cost_bench.py        # results/cost.json (time per optimizer step)
python analysis/target_scale.py      # results/target_scale.json (normalization of the SympNet errors, needs data/)
```

## 📁 Repository Structure

```text
symplecticadam/                 the optimizer: SymplecticAdam, SympAdam variants, Euclidean RSGD, parametrizations,
                             symplectic linear algebra
experiments/
  run_teacher.py             linear chains: teachers, data and one training run
  run_teacher_batched.py     linear chains: one method at all step sizes of its grid in lockstep
  run_sympnet_squeezed.py    SympNets on nonlinear systems observed in squeezed canonical coordinates
  run_sympnet.py             SympNet model (run_sympnet_batched.py: its batched version)
  train_lib.py, batched.py   every method, unbatched and batched over step sizes
  hamsys.py, make_data.py    Hamiltonian systems and their flow-map datasets
  make_jobs.py, run_jobs.py  job lists of the experiments and a local parallel runner
analysis/
  results.py, nonlinear.py, catalog.py      run records and step-size selection by validation error
  main_figure.py, fig_*.py                  figures
  make_*tables.py, make_macros.py           LaTeX table bodies and the numbers quoted in the text
  numerical_checks.py, theory_checks.py     numerical checks of the theory
  cost_bench.py, target_scale.py            time per step, normalization of the SympNet errors
  summarize.py                              Markdown tables
results/                     run records (*.jsonl.gz, one JSON line per run), theory checks, timings, normalization
scripts/                     reproduction, figures and tables, smoke test
tests/                       optimizer and pipeline tests
assets/                      figures used in this README
```

The scripts write `data/`, `runs/`, `logs/`, `figures/` and `results/tables/`, which are not tracked.

## 📖 Citation

```bibtex
@inproceedings{symplecticadam2027,
  title     = {SymplecticAdam: Covariance-Whitened Adaptive Optimization on the Symplectic Group},
  author    = {SymplecticAdam contributors},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2027}
}
```

## 📜 License

This project is released under the [MIT License](LICENSE).
