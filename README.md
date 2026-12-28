# Curvature-Weighted Gradient Diversity (CWGD)

Official code, proofs, unit tests, and reproduction scripts for:

> **Curvature-Weighted Gradient Diversity: Exact Lyapunov Characterization, the Step-Size Halving Confound, and SNR-Gated Adaptive Schedules**  
> *Under double-blind review for Transactions on Machine Learning Research (TMLR)*
 
---

## Overview

Standard convergence bounds for mini-batch SGD summarize stochasticity via $\operatorname{Tr}(\Sigma)/\mu$, charging every parameter direction the worst-case inverse curvature $1/\mu$. This project studies **Curvature-Weighted Gradient Diversity (CWGD)**, a mini-batch noise statistic measuring pairwise gradient dispersion in the inverse-Hessian metric $H(x)^{-1}$:

$$\mathrm{CWGD}_B(x) \;=\; \frac{2}{B(B-1)} \sum_{1 \le i < j \le B} \left\| H(x)^{-1/2}(g_i - g_j) \right\|_2^2 \;=\; 2 \operatorname{Tr}\!\left(H(x)^{-1}\hat{\Sigma}_B\right).$$

### Main Contributions
1. **Exact Discrete Lyapunov Theory (Theorem 1 & Corollary 1):** On strongly-convex quadratics with arbitrary $H \succ 0$ and arbitrary (possibly non-commuting) noise covariance $\Sigma \succeq 0$, stationary parameter MSE and excess risk satisfy an exact conservation identity verified to residual $\le 8.7 \times 10^{-19}$ across $\kappa \in [5, 500]$, bracketing MSE within a $4/3$ sandwich for $\eta \le 1/(2L)$ and tightening classical uniform curvature bounds by up to **$6.01\times$**.
2. **Scalable Estimator Analysis (Propositions 1–2 & Remark 1):** Documents the degenerate self-normalized estimator ($\sum_k \hat{\sigma}_k^2 / \hat{\sigma}_k^2 \equiv d$), proves that diagonal CWGD lower-bounds true CWGD under isotropic noise, and proves the exact Rademacher Hutchinson MSE $\frac{1}{P}\|H - \operatorname{diag}(H)\|_F^2$.
3. **The Step-Size Halving Confound & SNR-Gated CWGD-Cosine (Proposition 3 & Algorithm 1):** Exposes why naive modulation $\eta_{\cos}(t)/(1+\alpha r_t)$ collapses to static $0.5\times$ step-size halving under stationary noise (matching $0.5\times$ cosine within $<0.4\%$, $p > 0.09$, while stalling at $\kappa=500$). Resolving this via an exact $H^{-1}$-metric bias–variance split yields **SNR-Gated CWGD-Cosine**, which brakes only when curvature-weighted noise dominates signal.
4. **Controlled Empirical Validation & Honest Scope Boundaries (Exps. 1–9):** Includes an unweighted Euclidean `GD-Gated` ablation ($\hat{d}_k \equiv 1$), Pan et al. (2022) `EigenCurve`, high-dimensional scaling up to $d=5000$, compute-normalized budgets, noisy Rosenbrock, UCI Digits/Breast Cancer logistic regression, an exact $O(Bd)$ Generalized Gauss–Newton (GGN) diagonal vs. Empirical Fisher on a PyTorch 2-layer ReLU MLP, and hybrid Momentum/Adam gating.

---

## Key Verified Results

| Suite | Setting | Headline Result (Paired CRN) |
| :--- | :--- | :--- |
| **Exp 1** | Stationary quadratics ($\kappa = 500$) | `CWGD-Gated` beats `Cosine 0.5x` by **$13.4\times$** ($1\times$ peak) and **$163.9\times$** ($2\times$ peak); beats `GD-Gated` by **$2.61\times$** ($p = 1.9\times 10^{-6}$) |
| **Exp 2** | Uniform $5\times$ shifts ($\kappa = 50$) | `CWGD-Gated (2x, a=3)` beats `Cosine 1.0x` by **$1.53\times$–$8.34\times$** and `EigenCurve` by **$1.48\times$–$4.65\times$** |
| **Exp 2b** | Directional $10\times$ stiff/flat bursts | $H^{-1}$ weighting beats unweighted `GD-Gated` by up to **$8.68\times$** at equal $1\times$ peak LR (**$6.38\times$** at $2\times$, $p = 1.9\times 10^{-6}$) |
| **Exp 3** | High-dimensional scaling ($d = 50 \to 5000$) | Late-burst gain rises monotonically to **$10.35\times$** vs. `Cosine 1.0x` and **$7.00\times$** vs. `Cosine 0.5x` at $d=5000$ |
| **Exp 4 & 5** | Lyapunov identity & Hutchinson rotation | Max Lyapunov residual **$8.67\times 10^{-19}$**; mean relative CWGD error **$\le 1.22\%$** at $45^\circ$ rotation |
| **Exps 6–9** | Rosenbrock, UCI LogReg, PyTorch MLP | Exact GGN beats Empirical Fisher on MLP (**$-12.0\%$** burst loss at equal $1.0\times$ LR); `SGD+Mom + CWGD-Gated` cuts clean Digits suboptimality by **$2.74\times$**; Adam/Momentum remain stronger under biased $40\%$ label flips |

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── cwgd.py                     # Pairwise, trace, diagonal, degenerate, Hutchinson & Lyapunov solvers
│   └── schedules.py                # Cosine, Step Decay, EigenCurve, Naive CWGD, GD-Gated & SNR-Gated CWGD
├── tests/
│   └── test_cwgd.py                # 17 unit tests verifying every theorem, GGN diagonal & scheduler property
├── experiments/
│   ├── run_synthetic.py            # Exps 1–5 (quadratics, uniform/directional shifts, scaling, ablations, Lyapunov)
│   ├── run_real_and_nonconvex.py   # Exps 6–9 (Rosenbrock, UCI Digits/BC LogReg, PyTorch 2-layer MLP, LR sweep)
│   └── make_figures.py             # Generates all 4 publication-grade vector PDF figures from saved JSON
├── results/
│   ├── synthetic_results.json      # Verified CRN outputs for Exps 1–5
│   └── real_nonconvex_results.json # Verified outputs for Exps 6–9 & baseline LR sweep
└── paper/
    ├── main.pdf                    # Compiled manuscript (12-page main text + refs/appendices)
    ├── main.tex                    # Complete LaTeX source
    ├── tmlr.sty                    # Double-blind TMLR submission style file
    ├── references.bib              # Verified BibTeX bibliography (28 references)
    └── figures/
        ├── fig1_convergence_and_gate.pdf
        ├── fig2_nonstationary_and_scaling.pdf
        ├── fig3_theory_and_estimator.pdf
        └── fig4_ablations_and_real.pdf
```

---

## Quickstart & Reproduction

### 1. Environment Setup
```bash
git clone <YOUR_REPO_URL>
cd <YOUR_REPO_NAME>
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run All 17 Unit Tests (~1–3s)
Verifies Propositions 1–3, Theorem 1, Corollary 1, Remark 1, directional selectivity, `EigenCurve`, and exact $O(Bd)$ MLP GGN diagonal agreement ($< 1.5\times 10^{-8}$) against autodiff:
```bash
python3 -m unittest discover -s tests -v
```

### 3. Reproduce Experiments
Saved JSON outputs are already included in `results/`. To regenerate from scratch on CPU:
```bash
# Synthetic quadratics, non-stationary shifts, directional bursts, scaling, ablations, and Lyapunov (Exps 1–5)
python3 experiments/run_synthetic.py --stage all

# Real-world & non-convex benchmarks: Rosenbrock, UCI Digits/BC LogReg, PyTorch MLP, and LR sweep (Exps 6–9)
python3 experiments/run_real_and_nonconvex.py --stage all
```
*(Individual stages can also be run via `--stage rosen`, `digits_clean`, `digits_burst`, `bc_clean`, `bc_burst`, `mlp_clean`, `mlp_burst`, or `lr_sweep`.)*

### 4. Regenerate All 4 Vector Figures
```bash
python3 experiments/make_figures.py
```

### 5. Compile the LaTeX Manuscript
```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Minimal Usage Example

```python
import numpy as np
from src.cwgd import cwgd_diagonal, hutchinson_diagonal
from src.schedules import CWGDSchedulerState

# 1. Estimate diagonal curvature once (or track online via EMA / GGN on non-quadratics)
diag_H = hutchinson_diagonal(hvp_fn, dim=d, n_probes=20)

# 2. Initialize SNR-Gated CWGD-Cosine controller
scheduler = CWGDSchedulerState(alpha=3.0, beta_snr=0.90, beta_ref=1.0, mode="gated")

# 3. Inside training loop (given per-sample gradients G of shape [B, d])
g_bar = G.mean(axis=0)
cwgd_t = cwgd_diagonal(G, diag_H, eps=1e-6)
grad_energy_hinv = float(np.sum((g_bar ** 2) / (np.maximum(diag_H, 0.0) + 1e-6)))
eta_t, phi_t, r_t = scheduler.step(
    eta_base=2.0 * eta_max,
    T=T,
    cwgd_t=cwgd_t,
    grad_norm_hinv_sq=grad_energy_hinv,
    batch_size=G.shape[0],
)
```

---

## Citation

If you use this code or find our analysis helpful, please cite:

```bibtex
@article{cwgd2026,
  title   = {Curvature-Weighted Gradient Diversity: Exact Lyapunov Characterization, the Step-Size Halving Confound, and SNR-Gated Adaptive Schedules},
  author  = {Anonymous Authors},
  journal = {Under review at Transactions on Machine Learning Research (TMLR)},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
