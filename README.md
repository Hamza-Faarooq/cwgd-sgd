<div align="center">

# Curvature-Weighted Gradient Diversity

**Exact Lyapunov Characterization, the Step-Size Halving Confound,<br>and SNR-Gated Adaptive Schedules**

![Venue](https://img.shields.io/badge/TMLR-under%20review-8A2BE2)
![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/unit%20tests-17-2EA44F)
![License](https://img.shields.io/badge/license-MIT-blue) 

[Overview](#-overview) •
[Contributions](#-main-contributions) •
[Results](#-key-results) • 
[Quickstart](#-quickstart) •
[Usage](#-minimal-usage) •
[Structure](#-repository-structure) •
[Citation](#-citation)

</div>

---

Official code, proofs, unit tests, and reproduction scripts for the paper.

## 🔍 Overview

Standard convergence bounds for mini-batch SGD summarize stochasticity using $\mathrm{Tr}(\Sigma)/\mu$, charging every parameter direction the worst-case inverse curvature $1/\mu$.

**CWGD** is a mini-batch noise statistic that instead measures pairwise gradient dispersion in the inverse-Hessian metric $H(x)^{-1}$:

```math
\boxed{
\mathrm{CWGD}_B(x)
= \frac{2}{B(B-1)} \sum_{1 \leq i < j \leq B} \left\lVert H(x)^{-1/2}(g_i-g_j) \right\rVert_2^2
= 2\,\mathrm{Tr}\left(H(x)^{-1}\widehat{\Sigma}_B\right)
}
```

| Symbol | Meaning |
|:---:|:---|
| $B$ | Mini-batch size |
| $g_i$ | Gradient of the $i$-th sample |
| $\widehat{\Sigma}_B$ | Empirical gradient covariance |
| $H(x)$ | Hessian at $x$ |

### How the SNR gate fits in

```mermaid
flowchart LR
    A["Per-sample gradients"] --> C["Curvature-weighted noise (CWGD)"]
    A --> D["Curvature-weighted signal"]
    B["Diagonal curvature estimate"] --> C
    B --> D
    C --> E{"Does noise dominate signal?"}
    D --> E
    E -- Yes --> F["Reduce learning rate"]
    E -- No --> G["Keep cosine schedule"]
```

## ✨ Main Contributions

### 1. Exact discrete Lyapunov theory
<sub>Theorem 1 · Corollary 1</sub>

On strongly convex quadratics with arbitrary $H \succ 0$ and arbitrary (possibly non-commuting) noise covariance $\Sigma \succeq 0$, stationary parameter MSE and excess risk satisfy an **exact conservation identity**.

- Verified to a residual of at most $8.7 \times 10^{-19}$ across $\kappa \in [5, 500]$
- Brackets MSE within a $4/3$ sandwich for $\eta \leq 1/(2L)$
- Tightens classical uniform-curvature bounds by up to **6.01×**

### 2. Scalable estimator analysis
<sub>Propositions 1–2 · Remark 1</sub>

- Documents the degenerate self-normalized estimator, $\sum_k \widehat{\sigma}_k^2 / \widehat{\sigma}_k^2 \equiv d$
- Proves that diagonal CWGD lower-bounds true CWGD under isotropic noise
- Derives the exact Rademacher Hutchinson MSE, $\frac{1}{P}\left\lVert H-\mathrm{diag}(H)\right\rVert_F^2$

### 3. The step-size halving confound and SNR-Gated CWGD-Cosine
<sub>Proposition 3 · Algorithm 1</sub>

> [!IMPORTANT]
> Naive modulation, $\eta_{\cos}(t)/(1+\alpha r_t)$, collapses to static $0.5\times$ step-size halving under stationary noise. It matches the $0.5\times$ cosine schedule within **< 0.4%** ( $p > 0.09$ ), while stalling at $\kappa = 500$.

This is resolved through an exact $H^{-1}$-metric bias–variance split, yielding **SNR-Gated CWGD-Cosine**, which reduces the learning rate only when curvature-weighted noise dominates the signal.

### 4. Controlled validation and honest scope boundaries
<sub>Experiments 1–9</sub>

<details>
<summary><b>See everything covered by the experiments</b></summary>
<br>

- An unweighted Euclidean `GD-Gated` ablation ($\widehat{d}_k \equiv 1$)
- Pan et al. (2022) `EigenCurve` baseline
- High-dimensional scaling up to $d = 5000$
- Compute-normalized evaluation budgets
- Noisy Rosenbrock optimization
- UCI Digits and Breast Cancer logistic regression
- An exact $O(Bd)$ Generalized Gauss–Newton (GGN) diagonal versus Empirical Fisher comparison on a PyTorch two-layer ReLU MLP
- Hybrid Momentum/Adam gating experiments

</details>

## 📊 Key Results

All results use paired common random numbers (CRN).

### Synthetic benchmarks

| Exp. | Setting | Headline result |
|:---:|:---|:---|
| **1** | Stationary quadratics<br>($\kappa = 500$) | `CWGD-Gated` beats `Cosine 0.5x` by **13.4×** at a 1× peak LR and **163.9×** at 2×. It beats `GD-Gated` by **2.61×** ( $p = 1.9 \times 10^{-6}$ ). |
| **2** | Uniform 5× shifts<br>($\kappa = 50$) | `CWGD-Gated (2x, a=3)` beats `Cosine 1.0x` by **1.53×–8.34×** and `EigenCurve` by **1.48×–4.65×**. |
| **2b** | Directional 10× stiff/flat bursts | $H^{-1}$ weighting beats unweighted `GD-Gated` by up to **8.68×** at an equal 1× peak LR and **6.38×** at 2× ( $p = 1.9 \times 10^{-6}$ ). |
| **3** | High-dimensional scaling<br>($d = 50$ to $5000$) | Late-burst gain increases monotonically, reaching **10.35×** versus `Cosine 1.0x` and **7.00×** versus `Cosine 0.5x` at $d = 5000$. |
| **4–5** | Lyapunov identity and Hutchinson rotation | Maximum Lyapunov residual: $8.67 \times 10^{-19}$. Mean relative CWGD error: $\leq 1.22\\%$ at a 45° rotation. |

### Real-world and non-convex benchmarks

| Exp. | Setting | Headline result |
|:---:|:---|:---|
| **6–9** | Rosenbrock, UCI logistic regression, PyTorch MLP | Exact GGN beats Empirical Fisher on the MLP (**12.0% lower burst loss** at an equal 1.0× LR). `SGD+Mom + CWGD-Gated` reduces clean Digits suboptimality by **2.74×**. |

> [!NOTE]
> **Scope boundary:** Adam/Momentum remain stronger under biased 40% label flips.

## 🚀 Quickstart

### 1. Set up the environment

```bash
git clone <YOUR_REPO_URL>
cd <YOUR_REPO_NAME>

python3 -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\Activate.ps1       # Windows (PowerShell)
# .venv\Scripts\activate.bat       # Windows (Command Prompt)

pip install -r requirements.txt
```

### 2. Run the tests

```bash
python3 -m unittest discover -s tests -v
```

The 17 tests verify Propositions 1–3, Theorem 1, Corollary 1, Remark 1, directional selectivity, `EigenCurve`, and exact $O(Bd)$ MLP GGN diagonal agreement with autodiff ($< 1.5 \times 10^{-8}$).
**Expected runtime:** about 1–3 seconds.

### 3. Reproduce the experiments

Saved JSON outputs are already included in `results/`. To regenerate them from scratch on CPU:

```bash
# Experiments 1–5: quadratics, shifts, directional bursts,
# scaling, ablations, and Lyapunov verification
python3 experiments/run_synthetic.py --stage all

# Experiments 6–9: Rosenbrock, UCI logistic regression,
# PyTorch MLP, and learning-rate sweeps
python3 experiments/run_real_and_nonconvex.py --stage all
```

<details>
<summary><b>Run individual stages of Experiments 6–9</b></summary>
<br>

Pass any of these to `run_real_and_nonconvex.py`:

```text
--stage rosen
--stage digits_clean
--stage digits_burst
--stage bc_clean
--stage bc_burst
--stage mlp_clean
--stage mlp_burst
--stage lr_sweep
```

</details>

### 4. Regenerate the figures

```bash
python3 experiments/make_figures.py
```

All four vector PDFs are saved to `paper/figures/`.

### 5. Compile the manuscript

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## 💻 Minimal Usage

Estimate diagonal curvature and initialize the SNR-Gated CWGD-Cosine scheduler:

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

> [!TIP]
> `hvp_fn`, `d`, `G`, `T`, and `eta_max` are supplied by your model and training loop.

## 📁 Repository Structure

```text
.
├── src/
│   ├── cwgd.py                     # Pairwise, trace, diagonal, degenerate,
│   │                               #   Hutchinson, and Lyapunov solvers
│   └── schedules.py                # Cosine, Step Decay, EigenCurve, Naive CWGD,
│                                   #   GD-Gated, and SNR-Gated CWGD
├── tests/
│   └── test_cwgd.py                # 17 unit tests: theory, GGN diagonal, schedulers
├── experiments/
│   ├── run_synthetic.py            # Experiments 1–5
│   ├── run_real_and_nonconvex.py   # Experiments 6–9
│   └── make_figures.py             # Figures from saved JSON results
├── results/
│   ├── synthetic_results.json      # Verified CRN outputs, Experiments 1–5
│   └── real_nonconvex_results.json # Experiments 6–9 and baseline LR sweep
├── paper/
│   ├── main.pdf                    # 12-page main text, references, appendices
│   ├── main.tex                    # LaTeX source
│   ├── tmlr.sty                    # Double-blind TMLR style file
│   ├── references.bib              # 28 verified references
│   └── figures/
│       ├── fig1_convergence_and_gate.pdf
│       ├── fig2_nonstationary_and_scaling.pdf
│       ├── fig3_theory_and_estimator.pdf
│       └── fig4_ablations_and_real.pdf
├── requirements.txt
├── LICENSE
└── README.md
```

## 📝 Citation

If you use this code or find the analysis helpful, please cite:

```bibtex
@article{cwgd2026,
  title   = {Curvature-Weighted Gradient Diversity: Exact Lyapunov Characterization, the Step-Size Halving Confound, and SNR-Gated Adaptive Schedules},
  author  = {Anonymous Authors},
  journal = {Under review at Transactions on Machine Learning Research (TMLR)},
  year    = {2026}
}
```

## 📄 License

Released under the [MIT License](LICENSE).

---

<div align="center">
<sub>Under double-blind review at Transactions on Machine Learning Research (TMLR)</sub>
</div>
