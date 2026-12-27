"""Generate all publication-grade figures for the CWGD TMLR manuscript from verified JSON results."""

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication styling (serif / Computer Modern feel, readable at print scale)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-friendly palette (Okabe-Ito inspired)
C = {
    "cos1": "#0072B2",      # deep blue
    "cos05": "#56B4E9",     # sky blue
    "cos2": "#999999",      # gray
    "step": "#009E73",      # bluish green
    "naive": "#E69F00",     # orange
    "gated1": "#CC79A7",    # reddish purple
    "gated2": "#D55E00",    # vermillion / strong red-orange
    "adam": "#333333",      # dark charcoal
    "mom": "#009E73",       # green
}


def load_results():
    syn = json.loads((RES_DIR / "synthetic_results.json").read_text())
    real = json.loads((RES_DIR / "real_nonconvex_results.json").read_text())
    return syn, real


def make_fig1_convergence_and_gate(syn):
    """Fig 1: 2x2 figure showing (a) Stationary k=50 halving confound, (b) Extreme k=500 transient rescue,
    (c) Late-burst non-stationary k=50, (d) SNR gate phi_t and effective LR ratio during Late-burst."""
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), constrained_layout=True)

    series = [
        ("Cosine (1.0x)", "Cosine (1.0x)", C["cos1"], "--", 1.7),
        ("Cosine (0.5x)", "Cosine (0.5x)", C["cos05"], ":", 2.0),
        ("Step Decay", "Step Decay", C["step"], "-.", 1.5),
        ("Naive CWGD-Cos", "Naive CWGD-Cos", C["naive"], "--", 1.7),
        ("CWGD-Gated (1x,a=1)", r"CWGD-Gated ($1\times, \alpha=1$)", C["gated1"], "-", 1.7),
        ("GD-Gated (2x,a=3)", r"GD-Gated ($2\times, \alpha=3$)", "#6a3d9a", (0, (3.5, 1.5)), 1.65),
        ("CWGD-Gated (2x,a=3)", r"CWGD-Gated ($2\times, \alpha=3$)", C["gated2"], "-", 2.1),
    ]

    def plot_traj(ax, block, title, show_legend=False, shade_burst=False):
        trajs = block["trajectories"]
        for key, lbl, col, ls, lw in series:
            if key not in trajs:
                continue
            steps = np.array(trajs[key]["steps"])
            arr = np.array(trajs[key]["loss"])
            mean, std = arr[:, 0], arr[:, 1]
            ax.plot(steps, mean, label=lbl, color=col, linestyle=ls, linewidth=lw)
            lo = np.maximum(mean - 0.5 * std, 1e-12)
            hi = mean + 0.5 * std
            ax.fill_between(steps, lo, hi, color=col, alpha=0.10, linewidth=0)
        if shade_burst:
            ax.axvspan(2400, 3800, color="#fde0dd", alpha=0.55, zorder=0, label=r"$5\times$ noise burst")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("SGD step $t$")
        ax.set_ylabel(r"Suboptimality $f(x_t) - f(x^*)$")
        if show_legend:
            ax.legend(loc="upper right", ncol=1, fontsize=7.6)

    plot_traj(axes[0, 0], syn["exp1_quadratics"]["50"],
              r"(a) Stationary Quadratic ($\kappa=50$): Halving Confound", show_legend=True)
    axes[0, 0].annotate(
        "Naive CWGD overlaps\nCosine (0.5x) (<0.2% diff)",
        xy=(3200, 1.2e-5), xytext=(1100, 3.0e-3),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92),
    )

    plot_traj(axes[0, 1], syn["exp1_quadratics"]["500"],
              r"(b) Extreme Conditioning ($\kappa=500$): Transient Rescue", show_legend=False)
    axes[0, 1].annotate(
        r"CWGD-Gated ($2\times, \alpha=3$):" + "\n" + r"$11.1\times$ vs Cosine 1x, $163.9\times$ vs 0.5x" + "\n" + r"$2.61\times$ vs Euclidean GD-Gated (2x)",
        xy=(3950, 1.81e-3), xytext=(1350, 3.0e-3),
        arrowprops=dict(arrowstyle="->", color=C["gated2"], lw=1.2),
        fontsize=7.9, bbox=dict(boxstyle="round,pad=0.25", fc="#fff8f4", ec=C["gated2"], alpha=0.95),
    )

    plot_traj(axes[1, 0], syn["exp2_nonstationary"]["late_burst"],
              r"(c) Non-Stationary Late Noise Burst ($\kappa=50$)", show_legend=False, shade_burst=True)
    axes[1, 0].annotate(
        r"$8.34\times$ vs Cosine 1x" + "\n" + r"$6.07\times$ vs Cosine 0.5x",
        xy=(3960, 1.13e-5), xytext=(1150, 5.0e-3),
        arrowprops=dict(arrowstyle="->", color=C["gated2"], lw=1.2),
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.25", fc="#fff8f4", ec=C["gated2"], alpha=0.95),
    )

    # Panel (d): SNR gate phi_t and normalized LR eta_t / eta_max during late burst
    ax_d = axes[1, 1]
    gates = syn["exp2_nonstationary"]["late_burst"]["gates"]
    ax_d.axvspan(2400, 3800, color="#fde0dd", alpha=0.55, zorder=0, label=r"$5\times$ noise burst")
    steps_g = np.array(gates["CWGD-Gated (2x,a=3)"]["steps"])
    phi_g2 = np.array(gates["CWGD-Gated (2x,a=3)"]["phi"])
    eta_g2 = np.array(gates["CWGD-Gated (2x,a=3)"]["eta_norm"])
    eta_cos1 = np.array(gates["Cosine (1.0x)"]["eta_norm"])
    eta_cos05 = np.array(gates["Cosine (0.5x)"]["eta_norm"])

    l1, = ax_d.plot(steps_g, eta_cos1, color=C["cos1"], ls="--", lw=1.6, label=r"Cosine (1.0x) $\eta_t/\eta_{\max}$")
    l2, = ax_d.plot(steps_g, eta_cos05, color=C["cos05"], ls=":", lw=1.9, label=r"Cosine (0.5x) $\eta_t/\eta_{\max}$")
    l3, = ax_d.plot(steps_g, eta_g2, color=C["gated2"], ls="-", lw=2.1, label=r"CWGD-Gated ($2\times,\alpha=3$) $\eta_t/\eta_{\max}$")
    ax_d.set_xlabel("SGD step $t$")
    ax_d.set_ylabel(r"Normalized step size $\eta_t / \eta_{\max}$")
    ax_d.set_ylim(-0.05, 2.15)
    ax_d.set_title(r"(d) SNR Gate $\phi_t$ & Adaptive LR Dynamics (Late Burst)")

    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.grid(False)
    l4, = ax_d2.plot(steps_g, phi_g2, color="#6a3d9a", ls="-.", lw=1.8, label=r"SNR gate $\phi_t \in [0,1]$")
    ax_d2.set_ylabel(r"SNR gate $\phi_t$", color="#6a3d9a")
    ax_d2.tick_params(axis="y", colors="#6a3d9a")
    ax_d2.set_ylim(-0.05, 1.15)

    handles = [l1, l2, l3, l4]
    labels = [h.get_label() for h in handles]
    ax_d.legend(handles, labels, loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.4)

    out = FIG_DIR / "fig1_convergence_and_gate.pdf"
    fig.savefig(out)
    fig.savefig(FIG_DIR / "fig1_convergence_and_gate.png", dpi=180)
    plt.close(fig)
    print("Saved", out)


def make_fig2(syn):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.8))
    e2 = syn["exp2_nonstationary"]

    # Panel (a): Non-stationary uniform regimes (kappa=50)
    ax = axes[0]
    regimes = [("stationary", "Stationary"), ("mid_burst", "Mid Burst\n[0.3T,0.6T]"), ("late_burst", "Late Burst\n[0.6T,0.95T]"), ("ramp", "Linear Ramp\n(1x->5x)")]
    methods = [
        ("Cosine (1.0x)", "Cosine (1x)", "#0072B2"),
        ("EigenCurve", "EigenCurve", "#999999"),
        ("GD-Gated (2x,a=3)", "GD-Gated (2x)", "#CC79A7"),
        ("CWGD-Gated (2x,a=3)", "CWGD-Gated (2x)", "#D55E00"),
    ]
    x = np.arange(len(regimes))
    w = 0.19
    for i, (m, lbl, col) in enumerate(methods):
        means = [e2[r]["metrics"][m]["loss_mean"] for r, _ in regimes]
        stds = [0.5 * e2[r]["metrics"][m]["loss_std"] for r, _ in regimes]
        ax.bar(x + (i - 1.5) * w, means, w, yerr=stds, capsize=2.2, label=lbl, color=col, alpha=0.92, error_kw={"lw": 0.9})
    ax.set_yscale("log")
    ax.set_ylim(1.4e-6, 4.2e-4)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in regimes], fontsize=8.0)
    ax.set_ylabel(r"Final suboptimality $f(x_T) - f(x^*)$")
    ax.set_title(r"(a) Uniform Shifts ($\kappa=50$, $5\times$)", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6, loc="upper left", ncol=2)

    # Panel (b): Directional 10x Bursts (H^-1 Selectivity: GD-Gated / CWGD-Gated)
    ax = axes[1]
    e2b = syn["exp2b_directional"]
    d_specs = [
        ("stiff_mid_k100", "Stiff\nMid\n100"),
        ("stiff_mid_k500", "Stiff\nMid\n500"),
        ("stiff_late_k500", "Stiff\nLate\n500"),
        ("flat_mid_k50", "Flat\nMid\n50"),
        ("flat_late_k100", "Flat\nLate\n100"),
        ("flat_late_k500", "Flat\nLate\n500"),
    ]
    xd = np.arange(len(d_specs))
    r1 = [e2b[k]["comparisons"]["CWGD1_vs_GD1"]["ratio_b_over_a"] for k, _ in d_specs]
    r2 = [e2b[k]["comparisons"]["CWGD2_vs_GD2"]["ratio_b_over_a"] for k, _ in d_specs]
    b1 = ax.bar(xd - 0.19, r1, 0.36, color="#009E73", label=r"$1\times$ peak ($\alpha=1$)", alpha=0.92)
    b2 = ax.bar(xd + 0.19, r2, 0.36, color="#D55E00", label=r"$2\times$ peak ($\alpha=3$)", alpha=0.92)
    ax.axhline(1.0, color="#333333", ls="--", lw=1.0)
    for rect, val in list(zip(b1, r1)) + list(zip(b2, r2)):
        if val >= 2.0:
            ax.text(rect.get_x() + rect.get_width() / 2, val + 0.18, f"{val:.1f}x", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels([l for _, l in d_specs], fontsize=7.8)
    ax.set_ylabel("Loss ratio (GD-Gated / CWGD-Gated)")
    ax.set_ylim(0, max(max(r1), max(r2)) * 1.15)
    ax.set_title(r"(b) Directional $10\times$ Bursts ($H^{-1}$ Gain)", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.8, loc="upper right")

    # Panel (c): High-Dimensional Scaling (d=50 -> 5000)
    ax = axes[2]
    e3 = syn["exp3_scaling"]
    dims = [50, 500, 1000, 5000]
    for label, col, mk, ls, key_b, key_a in [
        ("Late Burst vs Cosine (1.0x)", "#D55E00", "o", "-", "Cosine (1.0x)", "CWGD-Gated (2x,a=3)"),
        ("Late Burst vs Cosine (0.5x)", "#E69F00", "s", "-", "Cosine (0.5x)", "CWGD-Gated (2x,a=3)"),
        ("Stationary vs Cosine (1.0x)", "#0072B2", "^", "--", "Cosine (1.0x)", "CWGD-Gated (2x,a=3)"),
        ("Stationary vs Cosine (0.5x)", "#56B4E9", "d", ":", "Cosine (0.5x)", "CWGD-Gated (2x,a=3)"),
    ]:
        prefix = "burst" if "Burst" in label else "stat"
        ratios = [e3[f"{prefix}_d{d}"]["metrics"][key_b]["loss_mean"] / e3[f"{prefix}_d{d}"]["metrics"][key_a]["loss_mean"] for d in dims]
        ax.semilogx(dims, ratios, color=col, marker=mk, ls=ls, lw=2.0, ms=6.0, label=label)
        if label.startswith("Late Burst vs Cosine (1.0x)"):
            for d, val in zip(dims, ratios):
                ax.annotate(f"{val:.1f}x", (d, val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8, fontweight="bold", color=col)
    ax.axhline(1.0, color="#666666", lw=1.0, alpha=0.6)
    ax.set_xticks(dims)
    ax.set_xticklabels([str(d) for d in dims])
    ax.set_xlabel("Dimension $d$ (log scale)")
    ax.set_ylabel(r"Loss reduction ($\mathrm{Loss}_{\mathrm{base}} / \mathrm{Loss}_{\mathrm{CWGD}}$)")
    ax.set_ylim(0.5, 11.8)
    ax.set_title(r"(c) Scaling ($d=50\to 5000$, $\kappa=20$)", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.4, loc="center right")

    fig.tight_layout(pad=0.8)
    out = FIG_DIR / "fig2_nonstationary_and_scaling.pdf"
    fig.savefig(out)
    fig.savefig(FIG_DIR / "fig2_nonstationary_and_scaling.png", dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3_theory_and_estimator(syn):
    """Fig 3: (a) Exact Theorem 1 Lyapunov sandwich vs classical uniform bound,
    (b) Hutchinson estimator accuracy and Proposition 2 lower-bound ratio under Hessian rotation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)

    # Panel (a): Exp 5 theory (anisotropic non-commuting noise)
    rows_an = [r for r in syn["exp5_theory"] if r["noise"] == "anisotropic"]
    kappas = np.array([r["kappa"] for r in rows_an])
    mse = np.array([r["E_mse"] for r in rows_an])
    lb = np.array([r["lb"] for r in rows_an])
    ub = np.array([r["ub"] for r in rows_an])
    unif = np.array([r["uniform_bound"] for r in rows_an])

    ax1.fill_between(kappas, lb, ub, color=C["gated2"], alpha=0.18, label=r"Theorem 1 CWGD sandwich $[\mathrm{LB}, \mathrm{UB}]$")
    ax1.plot(kappas, unif, "s--", color=C["cos1"], lw=1.8, ms=5.5, label=r"Uniform bound $\eta\,\mathrm{Tr}(\Sigma)/(2B\mu)$")
    ax1.plot(kappas, mse, "o-", color=C["gated2"], lw=2.1, ms=5.5, label=r"Exact stationary MSE $\mathrm{Tr}(C_\infty)$")
    ax1.plot(kappas, lb, ":", color="#7f0000", lw=1.2)
    ax1.plot(kappas, ub, ":", color="#7f0000", lw=1.2)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(kappas)
    ax1.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax1.set_xlabel(r"Condition number $\kappa$ (log scale)")
    ax1.set_ylabel(r"Stationary parameter MSE $\mathbb{E}[\|x_\infty - x^*\|_2^2]$")
    ax1.set_title(r"(a) Exact Lyapunov Verification (Anisotropic $H, \Sigma$)")
    ax1.legend(loc="lower left", fontsize=7.6)

    # Annotate spectral gap at k=500
    ax1.annotate(
        r"$\rho(H,\Sigma)=6.01\times$" + "\n" + r"$\mathrm{residual} \leq 8.7 \times 10^{-19}$",
        xy=(500, 1.56e-5), xytext=(60, 1.8e-4),
        arrowprops=dict(arrowstyle="->", color=C["cos1"], lw=1.0),
        fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92),
    )

    # Panel (b): Exp 4 rotation estimator accuracy
    rot = syn["exp4_ablations"]["rotation_estimator"]
    r10 = [r for r in rot if int(r["kappa"]) == 10]
    r50 = [r for r in rot if int(r["kappa"]) == 50]
    degs = [r["theta_deg"] for r in r10]

    l1, = ax2.plot(degs, [100 * r["mean_rel_cwgd_err"] for r in r10], "o-", color=C["cos1"], lw=1.9, ms=6,
                   label=r"Rel. CWGD error (%), $\kappa=10$")
    l2, = ax2.plot(degs, [100 * r["mean_rel_cwgd_err"] for r in r50], "s-", color=C["gated2"], lw=2.0, ms=6,
                   label=r"Rel. CWGD error (%), $\kappa=50$")
    ax2.set_xticks(degs)
    ax2.set_xticklabels([f"{d}°" for d in degs])
    ax2.set_xlabel(r"Hessian rotation angle $\theta$ (2D block rotations)")
    ax2.set_ylabel(r"Mean relative CWGD error (%)")
    ax2.set_ylim(-0.08, 1.55)
    ax2.set_title(r"(b) Diagonal Hutchinson Accuracy ($d=20, P=20$)")

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.grid(False)
    l3, = ax2b.plot(degs, [r["prop2_ratio_le1"] for r in r10], "^--", color=C["cos05"], lw=1.5, ms=5.5,
                    label=r"Prop. 2 ratio ($\kappa=10$)")
    l4, = ax2b.plot(degs, [r["prop2_ratio_le1"] for r in r50], "d--", color=C["naive"], lw=1.5, ms=5.5,
                    label=r"Prop. 2 ratio ($\kappa=50$)")
    ax2b.set_ylabel(r"Prop. 2 ratio $\sum_k H_{kk}^{-1} / \mathrm{Tr}(H^{-1})$")
    ax2b.set_ylim(0.985, 1.003)

    handles = [l1, l2, l3, l4]
    ax2.legend(handles, [h.get_label() for h in handles], loc="center left", fontsize=7.4)

    out = FIG_DIR / "fig3_theory_and_estimator.pdf"
    fig.savefig(out)
    fig.savefig(FIG_DIR / "fig3_theory_and_estimator.png", dpi=180)
    plt.close(fig)
    print("Saved", out)


def make_fig4_ablations_and_real(syn, real):
    """Fig 4: 3-panel figure: (a) Alpha sweep (Stationary vs Late-Burst),
    (b) Compute-normalized comparison (Late-Burst k=50), (c) Real-world LogReg & MLP label-burst summary."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.65), constrained_layout=True)

    # Panel (a): Alpha sweep
    alphas = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]
    a_keys = [f"a={a:.2f}" for a in alphas]
    stat_m = np.array([syn["exp4_ablations"]["alpha_stat"]["metrics"][k]["loss_mean"] for k in a_keys])
    burst_m = np.array([syn["exp4_ablations"]["alpha_burst"]["metrics"][k]["loss_mean"] for k in a_keys])
    # Normalize relative to alpha=0 (plain Cosine 1.0x)
    ax1.plot(alphas, stat_m / stat_m[0], "o-", color=C["cos1"], lw=1.9, ms=5.5, label=r"Stationary ($\kappa=20$)")
    ax1.plot(alphas, burst_m / burst_m[0], "s-", color=C["gated2"], lw=2.1, ms=6, label=r"Late Burst ($\kappa=50$)")
    ax1.axhline(1.0, color="#888888", ls="--", lw=0.9)
    ax1.set_xlabel(r"Modulation strength $\alpha$")
    ax1.set_ylabel(r"Relative final loss (vs. $\alpha=0$)")
    ax1.set_title(r"(a) Sensitivity to $\alpha$")
    ax1.set_ylim(0.0, 1.12)
    ax1.legend(loc="center right", fontsize=7.6)

    # Panel (b): Compute-normalized (Late-Burst k=50)
    cn = syn["exp4_ablations"]["compute_norm_burst"]["metrics"]
    cn_items = [
        ("Cosine@4000", "Cosine\n(4000)", C["cos1"]),
        ("Cosine@4020", "Cosine\n(4020)", C["cos1"]),
        ("Cosine@4800", "Cosine\n(4800)", "#2b8cbe"),
        ("Cosine0.5@4020", "Cos 0.5x\n(4020)", C["cos05"]),
        ("CWGD-Gated@4000 (1x,a=1)", "CWGD\n(1x,a=1)", C["gated1"]),
        ("CWGD-Gated@4000 (2x,a=3)", "CWGD\n(2x,a=3)", C["gated2"]),
    ]
    xs = np.arange(len(cn_items))
    vals = [cn[k]["loss_mean"] for k, _, _ in cn_items]
    errs = [cn[k]["loss_std"] for k, _, _ in cn_items]
    cols = [c for _, _, c in cn_items]
    ax2.bar(xs, vals, yerr=errs, capsize=2.2, color=cols, edgecolor="white", width=0.68, error_kw=dict(lw=0.9))
    ax2.set_yscale("log")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([l for _, l, _ in cn_items], fontsize=7.3)
    ax2.set_ylabel(r"Final suboptimality (Late Burst)")
    ax2.set_title(r"(b) Compute-Normalized ($\kappa=50$)")
    ax2.set_ylim(5e-6, 2.2e-4)

    # Panel (c): Real-world tasks under 40% label-flip burst (relative training subopt/loss vs Cosine 1.0x)
    tasks = ["Digits\nLogReg", "Breast Cancer\nLogReg", "Digits\n2-Layer MLP"]
    m_specs = [
        ("Cosine 1x", C["cos1"], [
            real["exp7_digits_burst"]["metrics"]["Cosine (1.0x)"]["subopt_mean"],
            real["exp8_bc_burst"]["metrics"]["Cosine (1.0x)"]["subopt_mean"],
            real["exp9_mlp_burst"]["metrics"]["Cosine SGD"]["loss_mean"],
        ]),
        ("GD-Gated 1x", "#7570b3", [
            real["exp7_digits_burst"]["metrics"]["GD-Gated (1.0x)"]["subopt_mean"],
            real["exp8_bc_burst"]["metrics"]["GD-Gated (1.0x)"]["subopt_mean"],
            real["exp9_mlp_burst"]["metrics"]["GD-Gated (1.0x)"]["loss_mean"],
        ]),
        ("CWGD-Gated 1x", C["gated1"], [
            real["exp7_digits_burst"]["metrics"]["CWGD-Gated (1.0x)"]["subopt_mean"],
            real["exp8_bc_burst"]["metrics"]["CWGD-Gated (1.0x)"]["subopt_mean"],
            real["exp9_mlp_burst"]["metrics"]["CWGD-Gated (GGN, 1.0x)"]["loss_mean"],
        ]),
        ("CWGD-Gated 1.5x", C["gated2"], [
            real["exp7_digits_burst"]["metrics"]["CWGD-Gated (1.5x)"]["subopt_mean"],
            real["exp8_bc_burst"]["metrics"]["CWGD-Gated (1.5x)"]["subopt_mean"],
            real["exp9_mlp_burst"]["metrics"]["CWGD-Gated (GGN, 1.5x)"]["loss_mean"],
        ]),
        ("SGD+Mom", C["mom"], [
            real["exp7_digits_burst"]["metrics"]["SGD+Momentum"]["subopt_mean"],
            real["exp8_bc_burst"]["metrics"]["SGD+Momentum"]["subopt_mean"],
            real["exp9_mlp_burst"]["metrics"]["SGD+Momentum"]["loss_mean"],
        ]),
        ("Mom+CWGD", "#1b9e77", [
            real["exp7_digits_burst"]["metrics"]["SGD+Mom + CWGD-Gated"]["subopt_mean"],
            real["exp8_bc_burst"]["metrics"]["SGD+Mom + CWGD-Gated"]["subopt_mean"],
            real["exp9_mlp_burst"]["metrics"]["SGD+Mom + CWGD-Gated (GGN)"]["loss_mean"],
        ]),
    ]
    base_vals = np.array(m_specs[0][2])
    xt = np.arange(len(tasks))
    w = 0.13
    for idx, (mlbl, col, vlist) in enumerate(m_specs):
        rel = np.array(vlist) / base_vals
        ax3.bar(xt + (idx - 2.5) * w, rel, width=w * 0.90, color=col, edgecolor="white", label=mlbl)
    ax3.axhline(1.0, color="#666666", ls="--", lw=0.9)
    ax3.set_xticks(xt)
    ax3.set_xticklabels(tasks, fontsize=8.0)
    ax3.set_ylabel("Relative loss / subopt (vs. Cosine 1x)")
    ax3.set_title("(c) Real Benchmarks (Label-Flip Burst)")
    ax3.set_ylim(0.0, 1.38)
    ax3.legend(loc="upper right", ncol=2, fontsize=6.4, frameon=True)

    out = FIG_DIR / "fig4_ablations_and_real.pdf"
    fig.savefig(out)
    fig.savefig(FIG_DIR / "fig4_ablations_and_real.png", dpi=180)
    plt.close(fig)
    print("Saved", out)


def main():
    syn, real = load_results()
    make_fig1_convergence_and_gate(syn)
    make_fig2(syn)
    make_fig3_theory_and_estimator(syn)
    make_fig4_ablations_and_real(syn, real)
    print("All 4 figures generated successfully.")


if __name__ == "__main__":
    main()
