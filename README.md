<div align="center">
  <h1>WISP: Covariance-Preconditioned Adaptive Training of Symplectic Weights</h1>
  <p>
    <a href="#-citation"><img alt="ICML 2027" src="https://img.shields.io/badge/ICML-2027-4b44ce.svg"></a>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
    <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg"></a>
  </p>
  <p>Official code for <b>WISP</b> (Weighted Invariant Symplectic Preconditioning), an adaptive optimizer whose iterates stay exactly symplectic and whose steps do not depend on the canonical coordinates of the data.</p>
  <p align="center">
    <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
    <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
    <a href="#-installation"><b>Installation</b></a> &nbsp;·&nbsp;
    <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
    <a href="#-reproducing-experiments"><b>Reproducing Experiments</b></a> &nbsp;·&nbsp;
    <a href="#-citation"><b>Citation</b></a>
  </p>
</div>

> Learned flow maps of Hamiltonian systems keep volume and energy over long rollouts only if they are symplectic.
> Masses and units squeeze the canonical coordinates, and every fixed metric on the symplectic group inherits the
> squeeze. WISP measures its steps in the Gauss–Newton metric of the layer outputs and moves the weight along a
> Hamiltonian flow, so every iterate is exactly symplectic and the conditioning does not depend on the physics.

<p align="center">
  <img src="assets/main_figure.png" width="96%" alt="One step of WISP on a symplectic weight">
</p>
<p align="center"><sub>One step of WISP on a symplectic weight. Left: the WISP step keeps the weight on the symplectic group, while a Euclidean step leaves it. Steps 1–4: force, Lyapunov preconditioning by the output covariance, separate moments for rotations and squeezes, canonical update. Bottom: the guarantees proved in the paper.</sub></p>

## 📌 At A Glance

| Question | Answer |
| :-- | :-- |
| **Problem** | Train weights $S$ with $S^\top JS=J$ (SympNet modules, canonical transformations, linear Hamiltonian models) when the canonical coordinates of the data are squeezed. |
| **Method** | Force $F=\mathrm{sym}(J^\top GS^\top)$, Lyapunov preconditioning $\widetilde HC+C\widetilde H=2F$ by the output covariance $C$, separate adaptive moments of the rotation and squeeze parts, canonical update $S\leftarrow e^{-\eta JU}S$. |
| **Guarantees** | Exact for every step size, equivariant under canonical changes of the inputs (also inside SympNets), condition number one at linear Hamiltonian teachers, rollout error linear in the horizon with bounded energy error, convergence without parallel transport, Cramér–Rao efficient. |
| **Cost per step** | One symmetric eigendecomposition and one matrix exponential of size $2n$. |
| **Fast check** | `python -m pytest tests -q` |
| **Reproduction** | `python analysis/summarize.py` (tables from the run records), `bash scripts/reproduce_chains.sh`, `bash scripts/reproduce_sympnets.sh` |

## 🧩 Method

A symplectic weight acts on phase-space vectors $x=(q,p)\in\mathbb{R}^{2n}$. Every tangent direction of the
symplectic group is a Hamiltonian matrix $JH$ with $H$ symmetric, so WISP works with symmetric matrices only.

1. **Force.** Moving the outputs by the flow $e^{\epsilon JH}$ changes the loss at the rate $\langle F,H\rangle$, with
   $F=\mathrm{sym}(J^\top GS^\top)$ and $G$ the Euclidean gradient.
2. **Lyapunov preconditioning.** The output covariance $C=S\widehat C_{\mathrm{in}}S^\top$ defines the Gauss–Newton metric
   $\mathrm{tr}(HCH)$, the Fisher information of a symplectic layer. Its gradient solves
   $\widetilde HC+C\widetilde H=2F$, computed from one eigendecomposition of $C$.
3. **Hamiltonian moments.** Averages of symmetric matrices need no transport. The rotation part
   $\frac12(\widetilde H-J\widetilde HJ)$ and the squeeze part $\frac12(\widetilde H+J\widetilde HJ)$ get separate second moments.
4. **Canonical update.** $S_{t+1}=e^{-\eta_tJU_t}S_t$ is the flow of the quadratic Hamiltonian $\frac12x^\top U_tx$,
   so every iterate is symplectic for every step size.

| Property | WISP | Other ways to train symplectic weights |
| :-- | :-- | :-- |
| Constraint $S^\top JS=J$ | exact for every step size | exact (Riemannian), drifts (penalty) |
| Inputs $x\mapsto Ax$, $A$ symplectic | iterates $S_tA^{-1}$, exactly | not equivariant |
| Condition number at the teacher | $1$ | at least $\kappa(\Sigma)\ge r$, the mass ratio |
| Steps to accuracy $\varepsilon$ | contraction $1-\eta$ at every mass ratio | $\Omega(\kappa(\Sigma)\log\frac1\varepsilon)$ |
| Rollout error after $k$ steps | at most linear in $k$ | at least $\vert\vert\det S\vert^{k/2n}-1\vert$ |
| Energy error over all $k$ steps | bounded by a multiple of the one-step error | grows geometrically if $\vert\det S\vert\neq1$ |
| SympNets on inputs $Ax$ | learn the same function, $\Phi_t'(Ax)=\Phi_t(x)$ | not invariant |
| Statistics | attains the Cramér–Rao bound $\sigma^2n(2n+1)/m$ | $4n^2\sigma^2/m$ without the constraint |

## 📊 Results

**Measured properties of the methods.** Defect: $\lVert S^\top JS-J\rVert_F/\lVert J\rVert_F$ of the trained weight
($r=10^4$, $\tau=0.1$). Gap: largest relative distance $\lVert S'_tA-S_t\rVert_F/\lVert S_t\rVert_F$ between the iterates
on the inputs $x$ and $Ax$ for a squeeze $A\in\mathrm{Sp}(8)$, over 400 steps. $\kappa$ at $S_\star$: condition number
of the loss at the teacher ($n=8$, $r=10^4$) in the metric or coordinates of each method.

| Method | Defect | Gap | $\kappa$ at $S_\star$ |
| :-- | :--: | :--: | :--: |
| Adam, unconstrained | 2.3e-7 | 0.44 | 1.0e4 |
| Adam + penalty | 1.4e-4 | 0.45 | 2.6e4 |
| Cayley coordinates | 2.9e-16 | 0.31 | 2.3e6 |
| Exponential coordinates | 2.5e-15 | 0.30 | 1.1e6 |
| Triangular factors | 2.4e-16 | 0.36 | 4.7e5 |
| RSGD, left-invariant | 1.7e-10 | 0.38 | 2.1e7 |
| Lie-algebra Adam | 7.3e-14 | 0.46 | 2.1e7 |
| RSGD, Euclidean | 5.3e-13 | 0.59 | 1.0e4 |
| **WISP (ours)** | 1.9e-14 | 1.7e-14 | 1 |

**Mass–spring chains with exact data.** Relative error of the learned map in the energy norm; $r$ is the mass ratio
and $\tau$ the sampling interval as a fraction of the shortest period; the last column is a chain of 16 masses.
Bold: errors below $10^{-13}$, the rounding level of double precision.

| Method | $r=1$, $\tau=0.1$ | $r=1$, $\tau=0.45$ | $r=10^2$, $\tau=0.1$ | $r=10^2$, $\tau=0.45$ | $r=10^4$, $\tau=0.1$ | $r=10^4$, $\tau=0.45$ | $n=16$, $r=10^2$ |
| :-- | :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| Adam, unconstrained | **1.7e-16** | **1.5e-16** | 5.9e-8 | 9.7e-11 | 3.4e-7 | 1.4e-5 | 2.4e-7 |
| Adam + penalty | 2.3e-6 | 2.9e-11 | 1.5e-5 | 5.5e-6 | 7.6e-4 | 6.8e-3 | 6.8e-5 |
| Cayley coordinates | **5.6e-16** | 1.5e-1 | 7.4e-13 | 4.9e-5 | 6.7e-10 | 2.7e-2 | 1.6e-13 |
| Exponential coordinates | **3.4e-16** | 2.9e-2 | 1.5e-9 | 4.2e-5 | 2.1e-6 | 2.7e-2 | 2.7e-9 |
| Triangular factors | 2.4e-8 | **1.6e-15** | 2.2e-8 | **6.7e-15** | 2.4e-5 | 9.5e-8 | 1.0e-7 |
| RSGD, left-invariant | **9.3e-14** | 1.7e-13 | 4.1e-13 | 1.5e-12 | 1.6e-1 | 1.6 | 2.3e-13 |
| Lie-algebra Adam | **3.6e-14** | **1.5e-14** | 3.5e-9 | **3.3e-14** | 3.4e-12 | 3.4e-11 | **3.2e-14** |
| RSGD, Euclidean | **1.2e-14** | **8.1e-15** | **1.9e-14** | **1.4e-14** | 2.5e-10 | 1.5e-10 | **2.1e-14** |
| **WISP (ours)** | **2.4e-15** | **9.9e-15** | **2.8e-15** | **1.1e-14** | **1.1e-14** | **6.6e-15** | **7.2e-15** |

<p align="center">
  <img src="assets/fig_teacher.png" width="96%" alt="Training curves, step sizes and squeezed coordinates on mass-spring chains">
</p>

**SympNets on nonlinear lattices.** G-SympNets with seven symplectic weights on FPUT-α, Toda and Klein–Gordon
lattices (16 sites, mass ratio $10^3$), observed in canonical coordinates squeezed by $s$.

| Relative test error at $s=3$ ($\times10^{-5}$) | FPUT-α | Toda | Klein–Gordon |
| :-- | :--: | :--: | :--: |
| Best other method | 800 | 790 | 710 |
| WISP without the Lyapunov solve | 180 | 170 | 230 |
| **WISP (ours)** | **5.2** | **47** | **5.0** |

<p align="center">
  <img src="assets/fig_nonlinear.png" width="96%" alt="Relative test error of SympNets on nonlinear lattices versus the squeeze of the coordinates">
</p>

## 📦 Repository Scope

- `wisp/`: the optimizer (`WISP`), its variants (`SympAdam`), Euclidean Riemannian SGD, the parametrizations
  used as baselines, and symplectic linear algebra.
- `experiments/`: Hamiltonian systems, datasets, every method, and the runners of the paper experiments.
- `analysis/`: result tables from the run records, measured properties of the methods, numerical checks of the
  theory and step timings.
- `results/`: run records of the paper (one JSON line per run), theory checks, timings.
- `scripts/`: reproduction and smoke test.
- `tests/`: optimizer and pipeline tests.

## 💻 Installation

```bash
git clone https://github.com/Hik289/manifold_sympletic.git
cd manifold_sympletic

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

## 🚀 Quick Start

```python
import torch
from wisp import WISP, Jmat

torch.set_default_dtype(torch.float64)
n = 4                                        # degrees of freedom; phase space has dimension 2n
S = torch.nn.Parameter(torch.eye(2 * n))     # a symplectic weight, here the identity
opt = WISP([S], lr=1e-3)

for x, y in loader:                          # x, y: (batch, 2n) phase-space states
    S.grad = None
    loss = ((x @ S.T - y) ** 2).mean()
    loss.backward()
    opt.observe(0, x)                        # inputs of weight 0, for the output covariance
    opt.step()                               # S stays exactly symplectic

J = Jmat(n)
print(torch.linalg.matrix_norm(S.T @ J @ S - J))   # of the order of 1e-15
```

In a network, call `observe(i, x_i)` with the input of every symplectic weight `i` before `step()`; all other
parameters can use any optimizer. `wisp.SympAdam` exposes the variants of the ablations (right- or left-invariant
geometry, scalar, split or entrywise second moments, exponential, geodesic or Cayley steps).

## 🧪 Reproducing Experiments

The run records of the paper are in `results/`, so the result tables can be printed without retraining:

```bash
cd analysis
python summarize.py                # chains, squeezed coordinates and SympNets, as Markdown tables
python compare_checks.py --print   # measured properties of the nine methods
```

To retrain, each script writes a job list and runs it with `WORKERS` parallel processes of one CPU thread each;
new runs go to `runs/<family>/`, which the analysis scripts read instead of `results/`.

```bash
bash scripts/reproduce_chains.sh                  # mass-spring chains, exact data
NOISE=0.01 bash scripts/reproduce_chains.sh       # one percent observation noise
bash scripts/reproduce_coordinates.sh             # the balanced chain in squeezed canonical coordinates
bash scripts/reproduce_sympnets.sh                # SympNets on nonlinear lattices and classical systems
```

Every reproduction script accepts `--quick` for a two-epoch smoke test, and `bash scripts/smoke_test.sh` runs the
tests, the smoke tests and the result tables in about a minute.

| Experiment | Script | Runs | CPU time per run |
| :-- | :-- | :--: | :-- |
| Mass–spring chains | `reproduce_chains.sh` | 576 exact, 548 noisy | about 20 s |
| Squeezed coordinates | `reproduce_coordinates.sh` | 374 exact, 252 noisy | about 20 s |
| SympNets on lattices | `reproduce_sympnets.sh lattices` | 708 | about 4 min |
| SympNets on classical systems | `reproduce_sympnets.sh classic` | 899 | about 2 min |

## ✅ Tests

```bash
python -m pytest tests -q
```

The tests check exact symplecticity of every iterate, the Lyapunov solve, equivariance under canonical changes of
the input coordinates, the step-size grids of the shipped run records, and two-epoch runs of the training scripts.

## 📁 Repository Structure

```text
.
├── wisp/               optimizer, variants, parametrizations, symplectic linear algebra
├── experiments/        systems, datasets, methods and runners
├── analysis/           result tables, measured properties, theory checks, timings
├── results/            run records of the paper
├── scripts/            reproduction and smoke test
├── tests/              optimizer and pipeline tests
├── assets/             images of this README
├── pyproject.toml
└── requirements.txt
```

## 📝 Citation

```bibtex
@inproceedings{wisp2027,
  title     = {WISP: Covariance-Preconditioned Adaptive Training of Symplectic Weights},
  author    = {WISP contributors},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2027}
}
```

## 📜 License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
