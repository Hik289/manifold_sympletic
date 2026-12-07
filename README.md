<div align="center">
  <h1>DarbouxAdam: Coordinate-Free Optimization on the Symplectic Group</h1>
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
> symplectic group inherits this squeeze. DarbouxAdam measures its steps in the Gauss–Newton metric of the layer
> outputs and moves the weight along the flow of a quadratic Hamiltonian, so its iterates stay exactly symplectic
> and its conditioning does not depend on the physics.

<p align="center">
  <img src="assets/main_figure.png" width="96%" alt="One step of DarbouxAdam on a symplectic weight">
</p>

## 📌 At a Glance

| Question | Answer |
| :-- | :-- |
| **Problem** | Train weights $S$ with $S^\top JS=J$ (SympNet modules, canonical transformations, linear Hamiltonian models) when the canonical coordinates of the data are squeezed. |
| **Method** | Force $F=\mathrm{sym}(J^\top GS^\top)$, Lyapunov preconditioning $\widetilde HC+C\widetilde H=2F$ with the output covariance $C$, Adam moments of the rotation and squeeze parts, canonical update $S\leftarrow e^{-\eta JU}S$. |
| **Guarantees** | Exact symplecticity for every step size, equivariance under canonical changes of the input coordinates, condition number one at linear Hamiltonian teachers, rollout error linear in the horizon. |
| **Cost per step** | One symmetric eigendecomposition and one matrix exponential of size $2n$. |
| **Fast check** | `python -m pytest tests -q` |
| **Reproduction** | `bash scripts/reproduce_chains.sh`, `bash scripts/reproduce_coordinates.sh` (each with `NOISE=0.01` for noisy data) |

## 🧩 Method

A symplectic weight acts on phase-space vectors $x=(q,p)\in\mathbb{R}^{2n}$ and satisfies $S^\top JS=J$, where $J$
maps $(q,p)$ to $(p,-q)$. Every tangent direction of the symplectic group is a Hamiltonian
matrix $JH$ with $H$ symmetric, so DarbouxAdam works with symmetric matrices throughout.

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

| Property | DarbouxAdam | Other ways to train symplectic weights |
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
ratio and $\tau$ the sampling interval as a fraction of the shortest period. Errors below $10^{-13}$ are at the
level of double-precision rounding.

| Method | $r=1$, $\tau=0.1$ | $r=1$, $\tau=0.45$ | $r=10^2$, $\tau=0.1$ | $r=10^2$, $\tau=0.45$ | $r=10^4$, $\tau=0.1$ | $r=10^4$, $\tau=0.45$ | $n=16$, $r=10^2$ |
| :-- | :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| Adam, unconstrained | &lt;1e-13 | &lt;1e-13 | 6.4e-8 | 9.7e-11 | 3.1e-7 | 1.4e-5 | 2.4e-7 |
| Adam + penalty | 2.3e-6 | 2.9e-11 | 1.5e-5 | 5.5e-6 | 7.6e-4 | 6.8e-3 | 6.8e-5 |
| Cayley coordinates | &lt;1e-13 | 1.5e-1 | 7.4e-13 | 4.9e-5 | 6.7e-10 | 2.7e-2 | 1.6e-13 |
| Exponential coordinates | &lt;1e-13 | 2.9e-2 | 1.5e-9 | 4.2e-5 | 2.1e-6 | 2.7e-2 | 2.7e-9 |
| Triangular factors | 2.4e-8 | &lt;1e-13 | 2.2e-8 | &lt;1e-13 | 2.4e-5 | 9.5e-8 | 1.0e-7 |
| RSGD, left-invariant | &lt;1e-13 | 1.7e-13 | 4.1e-13 | 1.5e-12 | 1.6e-1 | &gt;1 | 1.1e-12 |
| Lie-algebra Adam | &lt;1e-13 | &lt;1e-13 | 3.5e-9 | &lt;1e-13 | 3.4e-12 | 3.4e-11 | &lt;1e-13 |
| RSGD, Euclidean | &lt;1e-13 | &lt;1e-13 | &lt;1e-13 | &lt;1e-13 | 2.5e-10 | 1.5e-10 | &lt;1e-13 |
| **DarbouxAdam (ours)** | **&lt;1e-13** | **&lt;1e-13** | **&lt;1e-13** | **&lt;1e-13** | **&lt;1e-13** | **&lt;1e-13** | **&lt;1e-13** |

<p align="center">
  <img src="assets/fig_teacher.png" width="96%" alt="Training curves, step-size robustness and squeezed coordinates">
</p>

DarbouxAdam is the only method that reaches the rounding floor in every setting. As the masses spread, every fixed
geometry falls behind, and the range of good step sizes of DarbouxAdam does not shrink (middle panel). When the data
are written in squeezed canonical coordinates $x'=Ax$ (right panel), its error stays near the rounding level while
the other methods lose many orders of magnitude.

**Noisy observations and long rollouts.** With one percent observation noise every exact method reaches the
noise floor, and the differences appear over long horizons. The energy errors of unconstrained Adam and the penalty
method grow without bound, every exact method keeps the energy bounded, and DarbouxAdam keeps it lowest at mass
ratio $10^4$.

<p align="center">
  <img src="assets/fig_noisy.png" width="55%" alt="Energy error of rollouts with noisy observations">
</p>

**Numerical checks of the theory.** The condition number of the loss at the teacher is one in the metric of
DarbouxAdam at every mass ratio (left), its iterates in canonically transformed coordinates coincide with the
original ones to rounding error (middle), and symplectic estimates have rollout errors that grow linearly rather
than geometrically (right).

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
from darbouxadam import DarbouxAdam, Jmat

torch.set_default_dtype(torch.float64)
n = 4                                        # degrees of freedom; phase space has dimension 2n
S = torch.nn.Parameter(torch.eye(2 * n))     # a symplectic weight, here the identity
opt = DarbouxAdam([S], lr=1e-3)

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
parameters can use any optimizer. `darbouxadam.SympAdam` exposes the variants of the paper (right- or
left-invariant geometry, scalar, split or entrywise second moments, exponential, geodesic or Cayley steps).

## 🔁 Reproducing the Experiments

The run records of the paper are in `results/` (one JSON line per run, including training curves), so all tables
and figures can be rebuilt without retraining:

```bash
bash scripts/make_figures.sh          # figures in figures/ and Markdown tables on stdout
```

To retrain, each script writes a job list and runs it with `WORKERS` parallel processes (one CPU thread each):

```bash
bash scripts/reproduce_chains.sh                  # mass-spring chains, exact data
NOISE=0.01 bash scripts/reproduce_chains.sh       # one percent observation noise
bash scripts/reproduce_coordinates.sh             # squeezed canonical coordinates
python analysis/summarize.py                      # tables from the new runs in runs/
```

| Experiment | Settings | Runs | Time per job on one CPU thread |
| :-- | :-- | :--: | :-- |
| Mass–spring chains | 7 settings, 9 methods, 6 ablations on 3 settings | 500 per noise level | about 20 seconds |
| Squeezed coordinates | squeeze $s=0,\dots,3$, 9 methods | 252 per noise level | about 20 seconds |

## 📁 Repository Structure

```text
darbouxadam/        the optimizer (DarbouxAdam, SympAdam variants, Euclidean RSGD) and symplectic linear algebra
experiments/        linear Hamiltonian teachers, SympNets for nonlinear systems, training scripts, a job runner
analysis/           figures, tables, numerical checks of the theory and timing
results/            run records of the paper experiments
scripts/            entry points for reproduction
tests/              symplecticity, Lyapunov solve and equivariance tests
assets/             figures used in this README
```

## 📖 Citation

```bibtex
@inproceedings{darbouxadam2027,
  title     = {DarbouxAdam: Coordinate-Free Optimization on the Symplectic Group},
  author    = {DarbouxAdam contributors},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2027}
}
```

## 📜 License

This project is released under the [MIT License](LICENSE).
