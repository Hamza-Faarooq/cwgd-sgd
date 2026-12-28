# Curvature-Weighted Gradient Diversity (CWGD)

Official code, proofs, unit tests, and reproduction scripts for:

**Curvature-Weighted Gradient Diversity: Exact Lyapunov Characterization, the Step-Size Halving Confound, and SNR-Gated Adaptive Schedules**

*Under double-blind review at Transactions on Machine Learning Research (TMLR).*

---

## Overview

Standard convergence bounds for mini-batch SGD summarize stochasticity via $\operatorname{Tr}(\Sigma)/\mu$, charging every parameter direction the worst-case inverse curvature $1/\mu$.

This project studies **Curvature-Weighted Gradient Diversity (CWGD)**, a mini-batch noise statistic that measures pairwise gradient dispersion in the inverse-Hessian metric, $H(x)^{-1}$:

$$
\begin{aligned}
\operatorname{CWGD}_B(x)
&=
\frac{2}{B(B-1)}
\sum_{1 \leq i < j \leq B}
\left\|
H(x)^{-1/2}(g_i-g_j)
\right\|_2^2
\\[10pt]
&=
2\operatorname{Tr}
\left(
H(x)^{-1}\widehat{\Sigma}_B
\right).
\end{aligned}
$$

Here, $B$ is the mini-batch size, $g_i$ denotes the gradient of the $i$-th sample, and $\widehat{\Sigma}_B$ is the empirical gradient covariance.

## Main Contributions

### 1. Exact Discrete Lyapunov Theory (Theorem 1 and Corollary 1)

On strongly convex quadratics with arbitrary $H \succ 0$ and arbitrary (possibly non-commuting) noise covariance $\Sigma \succeq 0$, stationary parameter MSE and excess risk satisfy an exact conservation identity.

The identity is verified to a residual of at most $8.7 \times 10^{-19}$ across $\kappa \in [5, 500]$.

It brackets MSE within a $\frac{4}{3}$ sandwich for

$$
\eta \leq \frac{1}{2L},
$$

and tightens classical uniform-curvature bounds by up to **6.01×**.

### 2. Scalable Estimator Analysis (Propositions 1–2 and Remark 1)

Documents the degenerate self-normalized estimator:

$$
\sum_{k=1}^{d}
\frac{\widehat{\sigma}_k^2}
     {\widehat{\sigma}_k^2}
\equiv d,
$$

proves that diagonal CWGD lower-bounds true CWGD under isotropic noise, and derives the exact Rademacher Hutchinson MSE:

$$
\boxed{
\operatorname{MSE}
=
\frac{1}{P}
\left\|
H-\operatorname{diag}(H)
\right\|_F^2
}
$$

### 3. The Step-Size Halving Confound and SNR-Gated CWGD-Cosine (Proposition 3 and Algorithm 1)

Exposes why naive modulation,

$$
\eta_t
=
\frac{\eta_{\cos}(t)}
     {1+\alpha r_t},
$$

collapses to static $0.5\times$ step-size halving under stationary noise.

It matches the $0.5\times$ cosine schedule within **< 0.4%** ($p > 0.09$), while stalling at $\kappa = 500$.

This is resolved through an exact $H^{-1}$-metric bias–variance split, yielding **SNR-Gated CWGD-Cosine**, which reduces the learning rate only when curvature-weighted noise dominates the signal.

### 4. Controlled Empirical Validation and Honest Scope Boundaries (Experiments 1–9)

Includes:

- An unweighted Euclidean `GD-Gated` ablation ($\widehat{d}_k \equiv 1$).
- Pan et al. (2022) `EigenCurve` baseline.
- High-dimensional scaling up to $d = 5000$.
- Compute-normalized evaluation budgets.
- Noisy Rosenbrock optimization.
- UCI Digits and Breast Cancer logistic regression.
- An exact $O(Bd)$ Generalized Gauss–Newton (GGN) diagonal versus Empirical Fisher comparison on a PyTorch two-layer ReLU MLP.
- Hybrid Momentum/Adam gating experiments.

---

## Key Verified Results

The following results are reported using paired common random numbers (CRN).

| Experiment | Setting | Headline Result |
|:---|:---|:---|
| **Exp. 1** | Stationary quadratics ($\kappa = 500$) | `CWGD-Gated` beats `Cosine 0.5x` by **13.4×** at a $1\times$ peak LR and **163.9×** at a $2\times$ peak LR. It beats `GD-Gated` by **2.61×** ($p = 1.9 \times 10^{-6}$). |
| **Exp. 2** | Uniform $5\times$ shifts ($\kappa = 50$) | `CWGD-Gated (2x, a=3)` beats `Cosine 1.0x` by **1.53×–8.34×** and `EigenCurve` by **1.48×–4.65×**. |
| **Exp. 2b** | Directional $10\times$ stiff/flat bursts | $H^{-1}$ weighting beats unweighted `GD-Gated` by up to **8.68×** at an equal $1\times$ peak LR and **6.38×** at $2\times$ ($p = 1.9 \times 10^{-6}$). |
| **Exp. 3** | High-dimensional scaling ($d = 50$ to $5000$) | Late-burst gain increases monotonically, reaching **10.35×** versus `Cosine 1.0x` and **7.00×** versus `Cosine 0.5x` at $d = 5000$. |
| **Exps. 4–5** | Lyapunov identity and Hutchinson rotation | Maximum Lyapunov residual: **$8.67 \times 10^{-19}$**. Mean relative CWGD error: **$\leq 1.22\%$** at a $45^\circ$ rotation. |
| **Exps. 6–9** | Rosenbrock, UCI logistic regression, and PyTorch MLP | Exact GGN beats Empirical Fisher on the MLP (**12.0% lower burst loss** at an equal $1.0\times$ LR). `SGD+Mom + CWGD-Gated` reduces clean Digits suboptimality by **2.74×**. Adam/Momentum remain stronger under biased $40\%$ label flips. |

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
│
├── src/
│   ├── __init__.py
│   ├── cwgd.py
│   │   # Pairwise, trace, diagonal, degenerate, Hutchinson,
│   │   # and Lyapunov solvers
│   └── schedules.py
│       # Cosine, Step Decay, EigenCurve, Naive CWGD,
│       # GD-Gated, and SNR-Gated CWGD schedules
│
├── tests/
│   └── test_cwgd.py
│       # 17 unit tests covering theoretical results,
│       # GGN diagonal, and scheduler properties
│
├── experiments/
│   ├── run_synthetic.py
│   │   # Experiments 1–5: quadratics, shifts, directional bursts,
│   │   # scaling, ablations, and Lyapunov verification
│   ├── run_real_and_nonconvex.py
│   │   # Experiments 6–9: Rosenbrock, UCI datasets,
│   │   # PyTorch MLP, and learning-rate sweeps
│   └── make_figures.py
│       # Generates all four publication-quality vector PDF figures
│       # from saved JSON results
│
├── results/
│   ├── synthetic_results.json
│   │   # Verified CRN outputs for Experiments 1–5
│   └── real_nonconvex_results.json
│       # Verified outputs for Experiments 6–9 and baseline LR sweep
│
└── paper/
    ├── main.pdf
    │   # Compiled manuscript (12-page main text plus references
    │   # and appendices)
    ├── main.tex
    │   # Complete LaTeX source
    ├── tmlr.sty
    │   # Double-blind TMLR submission style file
    ├── references.bib
    │   # Verified BibTeX bibliography (28 references)
    └── figures/
        ├── fig1_convergence_and_gate.pdf
        ├── fig2_nonstationary_and_scaling.pdf
        ├── fig3_theory_and_estimator.pdf
        └── fig4_ablations_and_real.pdf
```

---

## Quickstart and Reproduction

### 1. Environment Setup

Clone the repository and install the dependencies:

```bash
git clone <YOUR_REPO_URL>
cd <YOUR_REPO_NAME>

python3 -m venv .venv
```

Activate the virtual environment:

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt)**

```cmd
.venv\Scripts\activate.bat
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### 2. Run All 17 Unit Tests

Run the complete test suite:

```bash
python3 -m unittest discover -s tests -v
```

The tests verify Propositions 1–3, Theorem 1, Corollary 1, Remark 1, directional selectivity, `EigenCurve`, and exact $O(Bd)$ MLP GGN diagonal agreement with autodiff ($< 1.5 \times 10^{-8}$).

**Expected runtime:** approximately 1–3 seconds.

### 3. Reproduce the Experiments

Saved JSON outputs are already included in the `results/` directory.

To regenerate the results from scratch on CPU, run:

**Synthetic experiments (1–5)**

```bash
python3 experiments/run_synthetic.py --stage all
```

Covers quadratics, non-stationary shifts, directional bursts, high-dimensional scaling, ablations, and Lyapunov verification.

**Real-world and non-convex experiments (6–9)**

```bash
python3 experiments/run_real_and_nonconvex.py --stage all
```

Covers Rosenbrock optimization, UCI Digits and Breast Cancer logistic regression, PyTorch MLP experiments, and learning-rate sweeps.

Individual stages can also be executed separately:

```bash
python3 experiments/run_real_and_nonconvex.py --stage rosen
python3 experiments/run_real_and_nonconvex.py --stage digits_clean
python3 experiments/run_real_and_nonconvex.py --stage digits_burst
python3 experiments/run_real_and_nonconvex.py --stage bc_clean
python3 experiments/run_real_and_nonconvex.py --stage bc_burst
python3 experiments/run_real_and_nonconvex.py --stage mlp_clean
python3 experiments/run_real_and_nonconvex.py --stage mlp_burst
python3 experiments/run_real_and_nonconvex.py --stage lr_sweep
```

### 4. Regenerate All Four Vector Figures

After generating or loading the experiment results, run:

```bash
python3 experiments/make_figures.py
```

The figures are saved in `paper/figures/` as vector PDF files.

### 5. Compile the LaTeX Manuscript

Navigate to the paper directory and compile:

```bash
cd paper

pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

---

## Minimal Usage Example

The following example demonstrates how to estimate diagonal curvature and initialize the SNR-Gated CWGD-Cosine scheduler.

```python
import numpy as np

from src.cwgd import cwgd_diagonal, hutchinson_diagonal
from src.schedules import CWGDSchedulerState


# 1. Estimate diagonal curvature.
#    Alternatively, track it online using an EMA or GGN
#    approximation for non-quadratic objectives.

diag_H = hutchinson_diagonal(
    hvp_fn,
    dim=d,
    n_probes=20,
)


# 2. Initialize the SNR-Gated CWGD-Cosine controller.

scheduler = CWGDSchedulerState(
    alpha=3.0,
    beta_snr=0.90,
    beta_ref=1.0,
    mode="gated",
)


# 3. Inside the training loop:
#    G is the per-sample gradient matrix of shape [B, d].

g_bar = G.mean(axis=0)

cwgd_t = cwgd_diagonal(
    G,
    diag_H,
    eps=1e-6,
)

grad_energy_hinv = float(
    np.sum(
        (g_bar ** 2) /
        (np.maximum(diag_H, 0.0) + 1e-6)
    )
)

eta_t, phi_t, r_t = scheduler.step(
    eta_base=2.0 * eta_max,
    T=T,
    cwgd_t=cwgd_t,
    grad_norm_hinv_sq=grad_energy_hinv,
    batch_size=G.shape[0],
)
```

Here, `hvp_fn`, `d`, `G`, `T`, and `eta_max` are supplied by the surrounding model and training loop.

---

## Citation

If you use this code or find the analysis helpful, please cite:

```bibtex
@article{cwgd2026,
  title   = {Curvature-Weighted Gradient Diversity: Exact Lyapunov Characterization, the Step-Size Halving Confound, and SNR-Gated Adaptive Schedules},
  author  = {Anonymous Authors},
  journal = {Under review at Transactions on Machine Learning Research (TMLR)},
  year    = {2026}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
