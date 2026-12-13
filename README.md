<div align="center">

<h1>WISP: Covariance-Preconditioned Adaptive Training of Symplectic Weights</h1>

<p>An adaptive optimizer whose iterates stay exactly symplectic<br>and whose steps do not depend on the canonical coordinates of the data.</p>

<p>
  <a href="#citation"><img alt="ICML 2027, under review" src="https://img.shields.io/badge/ICML%202027-under%20review-1f3a68?style=flat-square"></a>
  <a href="https://www.python.org"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776ab?style=flat-square&logo=python&logoColor=white"></a>
  <a href="https://pytorch.org"><img alt="PyTorch 1.12+" src="https://img.shields.io/badge/PyTorch-1.12%2B-ee4c2c?style=flat-square&logo=pytorch&logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-2e7d32?style=flat-square"></a>
</p>

<p>
  <a href="#overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#theory"><b>Theory</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#getting-started"><b>Getting started</b></a> &nbsp;·&nbsp;
  <a href="#reproducing-the-paper"><b>Reproduction</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

</div>

<p align="center">
  <img src="assets/main_figure.png" width="100%" alt="Overview of WISP: the loss at a linear Hamiltonian teacher in the Euclidean metric and in the metric of WISP, a canonical flow on the symplectic group, and one step of the optimizer">
</p>
<p align="center"><sub><b>Overview of WISP.</b> Top: at a linear Hamiltonian teacher, the loss has elongated level sets in the Euclidean metric and round ones in the metric of WISP (left), and a step follows a canonical flow on Sp(2<i>n</i>) (right). Bottom: one step for <i>n</i>&nbsp;=&nbsp;2, from the layer to the update (top row) and from the moments kept between steps to the next update (bottom row).</sub></p>

## Overview

Learned flow maps of Hamiltonian systems conserve phase-space volume and energy over long rollouts only if they
are symplectic, so many structure-preserving models contain *symplectic weights*, matrices $S$ with $S^\top JS=J$.
Training them means optimizing over the real symplectic group, which is noncompact and has no bi-invariant metric,
and the steps of existing optimizers depend on the coordinates of the data, which are badly scaled whenever masses
or units differ.

**WISP** (Weighted Invariant Symplectic Preconditioning) represents gradients, moments and steps as quadratic
Hamiltonians. It preconditions the gradient with the layer's output covariance by solving a Lyapunov equation,
keeps separate adaptive moments for rotations and squeezes, and moves the weight along the resulting Hamiltonian
flow. Every iterate is therefore exactly symplectic, and a step costs one eigendecomposition and one matrix
exponential.

- **A coordinate-free optimizer.** We show that the metric of WISP is the Fisher information of a symplectic layer,
  so each step is a natural-gradient step, and we prove that its iterates are equivariant under canonical changes of
  coordinates, even inside networks.
- **Conditioning independent of the masses.** We prove that at linear Hamiltonian teachers WISP is perfectly
  conditioned and contracts by $1-\eta$ per step, while fixed metrics have condition number at least the ratio of the
  largest to the smallest mass.
- **Guarantees beyond one step.** We bound the rollout and energy errors of symplectic estimates over long horizons,
  prove convergence to stationary points without parallel transport, and show that the constrained least-squares
  estimate is asymptotically efficient.
- **Gains that grow with the squeeze.** We found that only WISP learns mass–spring chains to machine precision at
  every mass ratio, and that on SympNets in squeezed coordinates its test error is one to two orders of magnitude
  below that of the best alternative.

## Method

Every tangent direction of the symplectic group is a Hamiltonian matrix $JH$ with $H$ symmetric, so WISP works
with symmetric matrices only. For a layer $y=Sx$ with Euclidean gradient $G$ and output covariance $C$, a step is

```math
F=\mathrm{sym}\bigl(J^\top G S^\top\bigr),\qquad
\widetilde H C+C\widetilde H=2F,\qquad
S_{t+1}=e^{-\eta_t J U_t}\,S_t ,
```

where the direction $U_t$ is built from the adaptive moments of $\widetilde H$.

**Force.** Moving the outputs by the flow $e^{\epsilon JH}$ changes the loss at the rate $\langle F,H\rangle$. The force
depends only on the error and the output, which the backward pass already provides.

**Lyapunov preconditioning.** In the Gauss–Newton metric $\langle H,H'\rangle_C=\mathrm{tr}(HCH')$ of the layer
outputs, which is the Fisher information of a symplectic layer, the gradient is the solution $\widetilde H$ of the
Lyapunov equation above, and one eigendecomposition of $C$ gives it in closed form. WISP estimates $C$ by passing a bias-corrected
moving average of the input moments through $S$ and adding a small damping to the diagonal.

**Moments of Hamiltonians.** Hamiltonian coordinates are global, so momentum needs no parallel transport. Only
squeezes change the singular values, so the rotation part $\widetilde H_{\mathfrak k}$ and the squeeze part
$\widetilde H_{\mathfrak p}$ get separate scalar second moments, and the step direction is

```math
U_t=\frac{\widehat M_{t,\mathfrak k}}{\sqrt{\hat v_{t,\mathfrak k}}+\epsilon}+\frac{\widehat M_{t,\mathfrak p}}{\sqrt{\hat v_{t,\mathfrak p}}+\epsilon}.
```

**Canonical update.** The new weight is the old one followed by the flow of the Hamiltonian $-\tfrac12x^\top U_tx$
over time $\eta_t$. Products of symplectic matrices are symplectic, so the constraint holds for any step size.

A step takes $O(n^3+Bn^2)$ operations for batch size $B$, comparable to a forward and backward pass, and WISP stores
the input moment, the first moment and the two second moments, the same memory as Adam.

## Theory

The paper proves the guarantees below. The last column gives the value or bound for the other methods: a penalty,
fixed Euclidean or left-invariant metrics, or coordinates of the group.

| Property | WISP | Other methods |
| :-- | :-- | :-- |
| Exactness | $S_t^\top JS_t=J$ for every step size | penalty: off by $O(1/\lambda_{\mathrm{pen}})$ |
| Coordinates $x\mapsto Ax$ | iterates $S_tA^{-1}$, exactly | not equivariant |
| Squeeze per step | $\lvert\Delta\log\sigma_i\rvert\le\eta_t\lVert U_{t,\mathfrak p}\rVert_2$ | unbounded for additive steps |
| Metric | $\langle H,H\rangle_C$, the Fisher information | fixed, independent of the data |
| Condition number at the teacher | $1$ | at least $\kappa(\Sigma)\ge r$, the mass ratio |
| Steps to accuracy $\varepsilon$ | $O(\log\frac1\varepsilon)$, local rate $1-\eta$ | $\Omega(\kappa(\Sigma)\log\frac1\varepsilon)$ |
| Rollout error after $k$ steps | at most $`k\,\mu(Q)\,e_1(S)`$ | at least $\bigl\lvert\lvert\det S\rvert^{k/2n}-1\bigr\rvert$ |
| Energy error over all $k$ | at most a multiple of the one-step error | grows geometrically if $\lvert\det S\rvert\neq1$ |
| Networks on inputs $Ax$ | the same function at every step | not invariant |
| Stationarity after $T$ steps | $O(T^{-1/2})$ up to noise, without transport | $O(T^{-1/2})$ for Riemannian SGD |
| Statistics, $m$ samples | attains the Cramér–Rao bound $\sigma^2N/m$ | $4n^2\sigma^2/m$ for least squares |

Here $\sigma_i$ are the singular values of $S$, $\kappa(\Sigma)$ is the condition number of the thermal covariance,
$\mu(Q)\ge1$ is the distortion of a conserved quadratic form, $e_1(S)$ is the one-step error and $N=n(2n+1)$ is the
dimension of the group.

## Results

We compare WISP with eight methods: unconstrained Adam, Adam with the penalty $\lVert S^\top JS-J\rVert_F^2$, Adam in
Cayley, exponential and the unit triangular coordinates of SympNets, Riemannian SGD with momentum in the
left-invariant (RSGD-L) and Euclidean (RSGD-E) metrics, and LieAdam, which runs Adam in the Lie algebra. All methods
train the same model on the same data for 2000 epochs from the identity, with the step size chosen from a grid by
validation error. WISP uses $\beta_1=0.9$, $\beta_2=0.999$, $\beta_c=0.99$ and $\delta=10^{-3}$ throughout.

### Structural properties

All methods except Adam and the penalty keep the weight symplectic up to rounding errors, but only WISP follows the
same path on inputs $x$ and $Ax$ and is perfectly conditioned at the teacher.

| Method | Defect ↓ | Equivariance gap ↓ | $\kappa$ at $S_\star$ ↓ |
| :-- | :--: | :--: | :--: |
| Adam | 2.3×10<sup>−7</sup> | 0.44 | 1.0×10<sup>4</sup> |
| Adam + penalty | 1.4×10<sup>−4</sup> | 0.45 | 2.6×10<sup>4</sup> |
| Cayley coord. | 2.9×10<sup>−16</sup> | 0.31 | 2.3×10<sup>6</sup> |
| Exp. coord. | 2.5×10<sup>−15</sup> | 0.30 | 1.1×10<sup>6</sup> |
| Triangular | 2.4×10<sup>−16</sup> | 0.36 | 4.7×10<sup>5</sup> |
| RSGD-L | 1.7×10<sup>−10</sup> | 0.38 | 2.1×10<sup>7</sup> |
| LieAdam | 7.3×10<sup>−14</sup> | 0.46 | 2.1×10<sup>7</sup> |
| RSGD-E | 5.3×10<sup>−13</sup> | 0.59 | 1.0×10<sup>4</sup> |
| **WISP (ours)** | 1.9×10<sup>−14</sup> | **1.7×10<sup>−14</sup>** | **1** |

<sub>Defect: ‖<i>S</i><sup>⊤</sup><i>JS</i>&nbsp;−&nbsp;<i>J</i>‖<sub><i>F</i></sub>/‖<i>J</i>‖<sub><i>F</i></sub> of the trained weight (<i>r</i>&nbsp;=&nbsp;10<sup>4</sup>, <i>τ</i>&nbsp;=&nbsp;0.1). Equivariance gap: largest relative distance ‖<i>S</i>′<sub><i>t</i></sub><i>A</i>&nbsp;−&nbsp;<i>S</i><sub><i>t</i></sub>‖<sub><i>F</i></sub>/‖<i>S</i><sub><i>t</i></sub>‖<sub><i>F</i></sub> between the iterates <i>S</i><sub><i>t</i></sub> on the inputs <i>x</i> and <i>S</i>′<sub><i>t</i></sub> on <i>Ax</i> for a squeeze <i>A</i>&nbsp;∈&nbsp;Sp(8), over 400 steps. <i>κ</i>: condition number of the loss at the teacher (<i>n</i>&nbsp;=&nbsp;8, <i>r</i>&nbsp;=&nbsp;10<sup>4</sup>) in the metric or coordinates of each method.</sub>

### Mass–spring chains

A chain of $n=8$ masses is held between two walls by springs, with masses spread over a ratio $r$ of $1$, $10^2$ or
$10^4$ that squeezes the canonical coordinates by up to $r^{1/2}$. The teacher is the flow map over a sampling
interval $\tau$, given as a fraction of the shortest period, and the training pairs are exact samples from thermal
states. As the masses spread, the other methods stall: at $r=10^4$ the error of the best of them, LieAdam, is at
least $3.4\times10^{-12}$, while that of WISP is at most $1.1\times10^{-14}$. The metric of WISP matches the curvature
of the loss at any mass ratio, so its rate does not depend on the masses.

<p align="center">
  <img src="assets/fig_teacher.png" width="100%" alt="Linear mass-spring chains: test RMSE versus epoch, error versus step size, and error versus the squeeze of the coordinates">
</p>
<p align="center"><sub><b>Linear mass–spring chains.</b> (a) Test RMSE versus epoch (<i>r</i>&nbsp;=&nbsp;10<sup>4</sup>, <i>τ</i>&nbsp;=&nbsp;0.1). (b) Error of the learned map in the energy norm versus the step size (same setting). (c) The same error versus the squeeze <i>s</i> of the coordinates of the balanced chain. Gray band: rounding level of double precision.</sub></p>

<details>
<summary><b>Table: relative error on mass–spring chains with exact data</b></summary>

<br>

| Method | $r=1$<br>$\tau=0.1$ | $r=1$<br>$\tau=0.45$ | $r=10^2$<br>$\tau=0.1$ | $r=10^2$<br>$\tau=0.45$ | $r=10^4$<br>$\tau=0.1$ | $r=10^4$<br>$\tau=0.45$ |
| :-- | :--: | :--: | :--: | :--: | :--: | :--: |
| Adam | **1.7×10<sup>−16</sup>** | **1.5×10<sup>−16</sup>** | 5.9×10<sup>−8</sup> | 9.7×10<sup>−11</sup> | 3.4×10<sup>−7</sup> | 1.4×10<sup>−5</sup> |
| Adam + penalty | 2.3×10<sup>−6</sup> | 2.9×10<sup>−11</sup> | 1.5×10<sup>−5</sup> | 5.5×10<sup>−6</sup> | 7.6×10<sup>−4</sup> | 6.8×10<sup>−3</sup> |
| Cayley coord. | **5.6×10<sup>−16</sup>** | 1.5×10<sup>−1</sup> | 7.4×10<sup>−13</sup> | 4.9×10<sup>−5</sup> | 6.7×10<sup>−10</sup> | 2.7×10<sup>−2</sup> |
| Exp. coord. | **3.4×10<sup>−16</sup>** | 2.9×10<sup>−2</sup> | 1.5×10<sup>−9</sup> | 4.2×10<sup>−5</sup> | 2.1×10<sup>−6</sup> | 2.7×10<sup>−2</sup> |
| Triangular | 2.4×10<sup>−8</sup> | **1.6×10<sup>−15</sup>** | 2.2×10<sup>−8</sup> | **6.7×10<sup>−15</sup>** | 2.4×10<sup>−5</sup> | 9.5×10<sup>−8</sup> |
| RSGD-L | **9.3×10<sup>−14</sup>** | 1.7×10<sup>−13</sup> | 4.1×10<sup>−13</sup> | 1.5×10<sup>−12</sup> | 1.6×10<sup>−1</sup> | 1.6 |
| LieAdam | **3.6×10<sup>−14</sup>** | **1.5×10<sup>−14</sup>** | 3.5×10<sup>−9</sup> | **3.3×10<sup>−14</sup>** | 3.4×10<sup>−12</sup> | 3.4×10<sup>−11</sup> |
| RSGD-E | **1.2×10<sup>−14</sup>** | **8.1×10<sup>−15</sup>** | **1.9×10<sup>−14</sup>** | **1.4×10<sup>−14</sup>** | 2.5×10<sup>−10</sup> | 1.5×10<sup>−10</sup> |
| **WISP (ours)** | **2.4×10<sup>−15</sup>** | **9.9×10<sup>−15</sup>** | **2.8×10<sup>−15</sup>** | **1.1×10<sup>−14</sup>** | **1.1×10<sup>−14</sup>** | **6.6×10<sup>−15</sup>** |

<sub>Relative error of the learned map in the energy norm, for a chain of 8 masses. <i>r</i>: mass ratio; <i>τ</i>: sampling interval as a fraction of the shortest period. Bold: errors below 10<sup>−13</sup>, the rounding level of double precision. <code>python analysis/summarize.py</code> prints this table with the chain of 16 masses.</sub>

</details>

### SympNets on nonlinear lattices

We train G-SympNets of six blocks, each a symplectic linear layer and a gradient module, and a final symplectic
layer, on one-step data of FPUT-α, Toda and Klein–Gordon lattices with 16 sites and masses spread over a ratio of $10^3$.
Each method trains the seven symplectic weights, Adam trains the gradient modules, and the data are given in
canonical coordinates squeezed by $s=0,\dots,3$. Since the gradient modules act on position and momentum blocks, the
symplectic layers must undo the squeeze.

| Relative test error at $s=3$ | FPUT-α | Toda | Klein–Gordon |
| :-- | :--: | :--: | :--: |
| Best other method | 8.0×10<sup>−3</sup> | 7.9×10<sup>−3</sup> | 7.1×10<sup>−3</sup> |
| WISP without the Lyapunov solve | 1.8×10<sup>−3</sup> | 1.7×10<sup>−3</sup> | 2.3×10<sup>−3</sup> |
| **WISP (ours)** | **5.2×10<sup>−5</sup>** | **4.7×10<sup>−4</sup>** | **5.0×10<sup>−5</sup>** |
| Gain over the best other method | 154× | 17× | 141× |

<p align="center">
  <img src="assets/fig_nonlinear.png" width="100%" alt="SympNets on nonlinear lattices: relative test error versus the squeeze of the coordinates and versus epoch">
</p>
<p align="center"><sub><b>SympNets on nonlinear lattices.</b> (a)–(c) Relative test error versus the squeeze <i>s</i> of the coordinates. (d) Relative test error versus epoch on FPUT-α at <i>s</i>&nbsp;=&nbsp;3. Dashed: WISP without the Lyapunov solve.</sub></p>

## Getting started

### Installation

WISP needs Python 3.9 or later, PyTorch 1.12 or later, NumPy and SciPy.

```bash
git clone https://github.com/Hik289/manifold_sympletic.git
cd manifold_sympletic
python -m pip install -e ".[test]"
```

### Quick start

The example fits a symplectic weight to a random symplectic teacher whose inputs come in badly scaled canonical
coordinates. It runs in about a second on a CPU.

```python
import torch
from wisp import WISP, Jmat

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

# A symplectic teacher, observed in badly scaled canonical coordinates.
n = 4
J = Jmat(n)
A = torch.randn(2 * n, 2 * n)
S_star = torch.linalg.matrix_exp(J @ (A + A.T) / 4)
squeeze = torch.diag(torch.tensor([10.0] * n + [0.1] * n))

# A symplectic weight, trained by WISP.
S = torch.nn.Parameter(torch.eye(2 * n))
opt = WISP([S], lr=0.1)

for step in range(1000):
    x = torch.randn(256, 2 * n) @ squeeze
    loss = ((x @ S.T - x @ S_star.T) ** 2).mean()
    S.grad = None
    loss.backward()
    opt.observe(0, x)   # input of weight 0, for the output covariance
    opt.step()          # S stays exactly symplectic

norm = torch.linalg.matrix_norm
with torch.no_grad():
    error = norm(S - S_star) / norm(S_star)
    defect = norm(S.T @ J @ S - J)
print(f"relative error {error:.1e}, symplectic defect {defect:.1e}")
# relative error 3.8e-10, symplectic defect 3.9e-14
```

In a network, call `opt.observe(i, x_i)` with the input of every symplectic weight `i` before `opt.step()`, and
train the other parameters with any optimizer. `wisp.SympAdam` exposes the variants of the ablations: right- or
left-invariant geometry; scalar, split or entrywise second moments; and exponential, geodesic or Cayley steps.

## Reproducing the paper

The run records of the paper ship in `results/`, so every table can be printed without retraining:

```bash
cd analysis
python summarize.py                # tables of all experiments, in Markdown
python compare_checks.py --print   # measured properties of the nine methods
```

To retrain, each script writes a job list and runs it with `WORKERS` parallel processes of one CPU thread each.
New runs go to `runs/<family>/`, which the analysis scripts read instead of `results/`.

```bash
bash scripts/reproduce_chains.sh              # mass-spring chains, exact data
NOISE=0.01 bash scripts/reproduce_chains.sh   # the same with 1% observation noise
bash scripts/reproduce_coordinates.sh         # squeezed canonical coordinates
bash scripts/reproduce_sympnets.sh            # SympNets on all systems
```

| Experiment | Script | Runs | Time per run |
| :-- | :-- | :--: | :--: |
| Mass–spring chains | `reproduce_chains.sh` | 576 exact, 548 noisy | ~20 s |
| Squeezed coordinates | `reproduce_coordinates.sh` | 374 exact, 252 noisy | ~20 s |
| SympNets, lattices | `reproduce_sympnets.sh lattices` | 708 | ~4 min |
| SympNets, classical | `reproduce_sympnets.sh classic` | 899 | ~2 min |

Every script accepts `--quick` for a two-epoch smoke test, and `DEVICE=cuda` trains the SympNets on a GPU.
`bash scripts/smoke_test.sh` runs the unit tests, the smoke tests and the result tables in a few minutes. The unit
tests alone (`python -m pytest tests -q`) check exact symplecticity of every iterate, the Lyapunov solve,
equivariance under canonical changes of the input coordinates, the step-size grids of the shipped run records and
two-epoch runs of the training scripts.

## Repository structure

```text
.
├── wisp/          optimizer, variants, baseline parametrizations, Sp(2n) algebra
├── experiments/   Hamiltonian systems, datasets, methods and training runners
├── analysis/      result tables, measured properties, theory checks, timings
├── results/       run records of the paper, one JSON line per run
├── scripts/       reproduction scripts and the smoke test
├── tests/         optimizer and pipeline tests
└── assets/        figures of this README
```

## Citation

```bibtex
@inproceedings{wisp2027,
  title     = {{WISP}: Covariance-Preconditioned Adaptive Training of Symplectic Weights},
  author    = {Anonymous},
  booktitle = {Submitted to the International Conference on Machine Learning},
  year      = {2027},
  note      = {Under review}
}
```

## License

This code is released under the [MIT License](LICENSE).
