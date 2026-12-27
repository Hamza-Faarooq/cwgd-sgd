"""Full synthetic experiment suite with strict Common Random Numbers (CRN)."""

import argparse, json, pathlib, sys, time
import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.cwgd import compute_exact_lyapunov_cov
from src.schedules import eigencurve_schedule

OUT_DIR = pathlib.Path(__file__).resolve().parents[1] / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def paired_stats(vals_a, vals_b):
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    _, t_p = stats.ttest_rel(a, b)
    try:
        _, w_p = stats.wilcoxon(a, b)
    except ValueError:
        w_p = 1.0
    pct = 100.0 * (b.mean() - a.mean()) / max(b.mean(), 1e-30)
    return {
        "mean_a": float(a.mean()), "std_a": float(a.std(ddof=1)),
        "mean_b": float(b.mean()), "std_b": float(b.std(ddof=1)),
        "improvement_pct": float(pct),
        "ratio_b_over_a": float(b.mean() / max(a.mean(), 1e-30)),
        "t_pvalue": float(t_p),
        "wilcoxon_pvalue": float(w_p),
    }


def run_quad_config(
    d=50, kappa=20.0, B=16, T=4000, sigma=0.1, n_seeds=20,
    noise_regime="stationary", noise_type="isotropic",
    burst_dirs="all", burst_mult=5.0,
    rotated=False, n_probes=20, methods=None, record_traj=False, record_every=25
):
    eigs = np.geomspace(1.0, kappa, d)
    L = float(eigs[-1])
    eta_max = 1.0 / (2.0 * L)

    rng_prob = np.random.default_rng(1000)
    x_star = rng_prob.standard_normal((n_seeds, d))
    if rotated:
        Q, _ = np.linalg.qr(rng_prob.standard_normal((d, d)))
        H = Q @ np.diag(eigs) @ Q.T
    else:
        H = None

    L_cov_mat = None
    if noise_type == "isotropic":
        var_scale = np.full(d, sigma ** 2)
    elif noise_type == "aligned_1.0":
        var_scale = (sigma ** 2) * eigs
    elif noise_type == "aligned_1.5":
        var_scale = (sigma ** 2) * (eigs ** 1.5)
    elif noise_type == "anisotropic_noncomm":
        rng_n = np.random.default_rng(3000)
        A = rng_n.standard_normal((d, d))
        Sigma_base = A @ A.T
        Sigma_base *= (sigma ** 2 * d) / np.trace(Sigma_base)
        L_cov_mat = np.linalg.cholesky(Sigma_base + 1e-12 * np.eye(d))
        var_scale = np.diag(Sigma_base)
    else:
        raise ValueError(noise_type)

    burst_mask = np.ones(d, dtype=np.float64)
    if burst_dirs == "all":
        burst_mask[:] = burst_mult
    elif burst_dirs == "stiff":
        burst_mask[int(0.8 * d):] = burst_mult
    elif burst_dirs == "flat":
        burst_mask[:int(0.2 * d)] = burst_mult
    else:
        raise ValueError(burst_dirs)

    rng_h = np.random.default_rng(2000)
    if H is not None:
        V = rng_h.choice((-1.0, 1.0), size=(n_seeds, n_probes, d))
        HV = V @ H.T
        lam_hat = np.maximum(np.mean(V * HV, axis=1), 1e-6)
    else:
        lam_hat = np.broadcast_to(eigs[None, :], (n_seeds, d)).copy()
    inv_lam = 1.0 / (lam_hat + 1e-8)
    inv_ones = np.ones_like(inv_lam)

    if methods is None:
        methods = [
            ("Cosine (1.0x)", "cosine", 1.0, 0.0, T),
            ("Cosine (0.5x)", "cosine", 0.5, 0.0, T),
            ("Cosine (2.0x)", "cosine", 2.0, 0.0, T),
            ("Step Decay", "step", 1.0, 0.0, T),
            ("EigenCurve", "eigencurve", 1.0, 0.0, T),
            ("Naive CWGD-Cos", "naive", 1.0, 1.0, T),
            ("GD-Gated (1x,a=1)", "gd_gated", 1.0, 1.0, T),
            ("GD-Gated (2x,a=3)", "gd_gated", 2.0, 3.0, T),
            ("CWGD-Gated (1x,a=1)", "gated", 1.0, 1.0, T),
            ("CWGD-Gated (2x,a=3)", "gated", 2.0, 3.0, T),
        ]

    ec_lrs = eigencurve_schedule(eigs, T, eta_max, decay_c=0.25)
    out = {}
    trajs = {} if record_traj else None
    gates = {} if record_traj else None

    for label, mtype, mult, alpha, T_run in methods:
        t_start = time.perf_counter()
        r_mean = np.random.default_rng(5000)
        r_var = np.random.default_rng(6000)

        x = np.zeros((n_seeds, d), dtype=np.float64)
        eta_base = eta_max * mult
        beta_ema = 0.90
        M_ema = np.zeros(n_seeds)
        N_ema = np.zeros(n_seeds)
        cwgd_ref = None
        inv_w = inv_ones if mtype == "gd_gated" else inv_lam

        loss_hist, phi_hist, eta_hist, step_hist = [], [], [], []
        for t in range(T_run):
            diff = x - x_star
            true_g = diff @ H.T if H is not None else diff * eigs[None, :]

            if noise_regime == "stationary":
                dm = np.ones(d)
            elif noise_regime == "mid_burst":
                dm = burst_mask if int(0.30 * T) <= t < int(0.60 * T) else np.ones(d)
            elif noise_regime == "late_burst":
                dm = burst_mask if int(0.60 * T) <= t < int(0.95 * T) else np.ones(d)
            elif noise_regime == "ramp":
                dm = 1.0 + (burst_mask - 1.0) * (t / float(T))
            else:
                raise ValueError(noise_regime)

            if L_cov_mat is not None:
                nmult = float(dm[0])
                z_m = r_mean.standard_normal((n_seeds, d))
                g_bar = true_g + (z_m @ L_cov_mat.T) * (nmult / np.sqrt(B))
                if mtype in ("naive", "gated", "gd_gated"):
                    var_k = (var_scale[None, :] * (nmult ** 2) / (B - 1)) * r_var.chisquare(B - 1, size=(n_seeds, d))
            else:
                std_vec = np.sqrt(var_scale) * dm
                g_bar = true_g + r_mean.normal(0.0, 1.0, size=(n_seeds, d)) * (std_vec[None, :] / np.sqrt(B))
                if mtype in ("naive", "gated", "gd_gated"):
                    var_k = (std_vec[None, :] ** 2 / (B - 1)) * r_var.chisquare(B - 1, size=(n_seeds, d))

            if mtype == "cosine":
                eta = np.full(n_seeds, 0.5 * eta_base * (1.0 + np.cos(np.pi * t / T_run)))
                phi_t = np.zeros(n_seeds)
            elif mtype == "step":
                lr = eta_base if t < T_run // 2 else (0.25 * eta_base if t < 3 * T_run // 4 else 0.0625 * eta_base)
                eta = np.full(n_seeds, lr)
                phi_t = np.zeros(n_seeds)
            elif mtype == "eigencurve":
                eta = np.full(n_seeds, ec_lrs[min(t, T - 1)] * mult)
                phi_t = np.zeros(n_seeds)
            else:
                cwgd_t = 2.0 * np.sum(var_k * inv_w, axis=1)
                if cwgd_ref is None:
                    cwgd_ref = np.maximum(cwgd_t, 1e-12)
                r_t = cwgd_t / cwgd_ref
                eta_cos = 0.5 * eta_base * (1.0 + np.cos(np.pi * t / T_run))
                if mtype == "naive":
                    phi_t = np.ones(n_seeds)
                    eta = eta_cos / (1.0 + alpha * r_t)
                elif mtype in ("gated", "gd_gated"):
                    M_t = np.sum((g_bar ** 2) * inv_w, axis=1)
                    N_t = cwgd_t / (2.0 * B)
                    M_ema = beta_ema * M_ema + (1.0 - beta_ema) * M_t
                    N_ema = beta_ema * N_ema + (1.0 - beta_ema) * N_t
                    bc = 1.0 - beta_ema ** (t + 1)
                    phi_t = np.minimum(1.0, (N_ema / bc) / (M_ema / bc + 1e-12))
                    eta = eta_cos / (1.0 + alpha * phi_t * r_t)

            if record_traj and (t % record_every == 0 or t == T_run - 1):
                f_cur = 0.5 * np.sum((diff @ H) * diff, axis=1) if H is not None else 0.5 * np.sum(eigs[None, :] * diff * diff, axis=1)
                loss_hist.append([float(f_cur.mean()), float(f_cur.std(ddof=1))])
                phi_hist.append(float(phi_t.mean()))
                eta_hist.append(float(eta.mean() / eta_max))
                step_hist.append(t)

            x = x - eta[:, None] * g_bar

        elapsed = time.perf_counter() - t_start
        diff = x - x_star
        f_final = 0.5 * np.sum((diff @ H) * diff, axis=1) if H is not None else 0.5 * np.sum(eigs[None, :] * diff * diff, axis=1)
        mse_final = np.sum(diff * diff, axis=1)
        out[label] = {
            "loss_mean": float(f_final.mean()),
            "loss_std": float(f_final.std(ddof=1)),
            "mse_mean": float(mse_final.mean()),
            "mse_std": float(mse_final.std(ddof=1)),
            "losses": [float(v) for v in f_final],
            "elapsed_sec": float(elapsed),
        }
        if record_traj:
            trajs[label] = {"steps": step_hist, "loss": loss_hist}
            gates[label] = {"steps": step_hist, "phi": phi_hist, "eta_norm": eta_hist}

    comps = {}
    if "Cosine (1.0x)" in out:
        for label in out:
            if label != "Cosine (1.0x)":
                comps[f"{label}_vs_cos1"] = paired_stats(out[label]["losses"], out["Cosine (1.0x)"]["losses"])
    if "Cosine (0.5x)" in out:
        for label in ("Naive CWGD-Cos", "GD-Gated (1x,a=1)", "GD-Gated (2x,a=3)", "CWGD-Gated (1x,a=1)", "CWGD-Gated (2x,a=3)"):
            if label in out:
                comps[f"{label}_vs_cos05"] = paired_stats(out[label]["losses"], out["Cosine (0.5x)"]["losses"])
    if "GD-Gated (1x,a=1)" in out and "CWGD-Gated (1x,a=1)" in out:
        comps["CWGD1_vs_GD1"] = paired_stats(out["CWGD-Gated (1x,a=1)"]["losses"], out["GD-Gated (1x,a=1)"]["losses"])
    if "GD-Gated (2x,a=3)" in out and "CWGD-Gated (2x,a=3)" in out:
        comps["CWGD2_vs_GD2"] = paired_stats(out["CWGD-Gated (2x,a=3)"]["losses"], out["GD-Gated (2x,a=3)"]["losses"])

    res = {"metrics": out, "comparisons": comps}
    if record_traj:
        res["trajectories"] = trajs
        res["gates"] = gates
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="all", choices=["all", "1", "2", "3"])
    args = parser.parse_args()

    out_path = OUT_DIR / "synthetic_results.json"
    all_res = json.loads(out_path.read_text()) if out_path.exists() and args.stage != "all" else {}
    t0 = time.time()

    if args.stage in ("all", "1"):
        exp1 = {}
        for kp in [5, 10, 20, 50, 500]:
            exp1[str(kp)] = run_quad_config(d=50, kappa=float(kp), n_seeds=20, record_traj=(kp in (20, 50, 500)))
        all_res["exp1_quadratics"] = exp1

        exp2 = {}
        for reg in ["stationary", "mid_burst", "late_burst", "ramp"]:
            exp2[reg] = run_quad_config(d=50, kappa=50.0, n_seeds=20, noise_regime=reg, record_traj=(reg == "late_burst"))
        all_res["exp2_nonstationary"] = exp2

        dir_methods = [
            ("Cosine (1.0x)", "cosine", 1.0, 0.0, 4000),
            ("Cosine (0.5x)", "cosine", 0.5, 0.0, 4000),
            ("EigenCurve", "eigencurve", 1.0, 0.0, 4000),
            ("GD-Gated (1x,a=1)", "gd_gated", 1.0, 1.0, 4000),
            ("GD-Gated (2x,a=3)", "gd_gated", 2.0, 3.0, 4000),
            ("CWGD-Gated (1x,a=1)", "gated", 1.0, 1.0, 4000),
            ("CWGD-Gated (2x,a=3)", "gated", 2.0, 3.0, 4000),
        ]
        exp2b = {}
        for key, kp, reg, bdir in [
            ("stiff_mid_k100", 100.0, "mid_burst", "stiff"),
            ("stiff_mid_k500", 500.0, "mid_burst", "stiff"),
            ("stiff_late_k500", 500.0, "late_burst", "stiff"),
            ("flat_mid_k50", 50.0, "mid_burst", "flat"),
            ("flat_late_k100", 100.0, "late_burst", "flat"),
            ("flat_late_k500", 500.0, "late_burst", "flat"),
        ]:
            exp2b[key] = run_quad_config(
                d=50, kappa=kp, n_seeds=20, noise_regime=reg,
                burst_dirs=bdir, burst_mult=10.0, methods=dir_methods, record_traj=False
            )
        all_res["exp2b_directional"] = exp2b

    if args.stage in ("all", "2"):
        exp3 = {}
        for dim, ns, T_dim in [(50, 20, 4000), (500, 10, 2000), (1000, 10, 2000), (5000, 5, 1000)]:
            sm = [
                ("Cosine (1.0x)", "cosine", 1.0, 0.0, T_dim),
                ("Cosine (0.5x)", "cosine", 0.5, 0.0, T_dim),
                ("Naive CWGD-Cos", "naive", 1.0, 1.0, T_dim),
                ("CWGD-Gated (1x,a=1)", "gated", 1.0, 1.0, T_dim),
                ("CWGD-Gated (2x,a=3)", "gated", 2.0, 3.0, T_dim),
            ]
            exp3[f"stat_d{dim}"] = run_quad_config(d=dim, kappa=20.0, T=T_dim, n_seeds=ns, noise_regime="stationary", methods=sm)
            exp3[f"burst_d{dim}"] = run_quad_config(d=dim, kappa=20.0, T=T_dim, n_seeds=ns, noise_regime="late_burst", methods=sm)
            exp3[f"meta_d{dim}"] = {"d": dim, "n_seeds": ns, "T": T_dim}
        all_res["exp3_scaling"] = exp3

    if args.stage in ("all", "3"):
        exp4 = {}
        alpha_methods = [(f"a={a:.2f}", "gated" if a > 0 else "cosine", 1.0, a, 4000) for a in [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]]
        exp4["alpha_stat"] = run_quad_config(d=50, kappa=20.0, n_seeds=20, noise_regime="stationary", methods=alpha_methods)
        exp4["alpha_burst"] = run_quad_config(d=50, kappa=50.0, n_seeds=20, noise_regime="late_burst", methods=alpha_methods)
        exp4["batch_size"] = {}
        for B in [8, 16, 32, 64]:
            exp4["batch_size"][str(B)] = run_quad_config(d=50, kappa=20.0, B=B, n_seeds=20, methods=[
                ("Cosine (1.0x)", "cosine", 1.0, 0.0, 4000),
                ("Cosine (0.5x)", "cosine", 0.5, 0.0, 4000),
                ("CWGD-Gated (1x,a=1)", "gated", 1.0, 1.0, 4000),
                ("CWGD-Gated (2x,a=3)", "gated", 2.0, 3.0, 4000),
            ])
        exp4["noise_structure"] = {}
        short_m = [
            ("Cosine (1.0x)", "cosine", 1.0, 0.0, 4000),
            ("Cosine (0.5x)", "cosine", 0.5, 0.0, 4000),
            ("Naive CWGD-Cos", "naive", 1.0, 1.0, 4000),
            ("CWGD-Gated (1x,a=1)", "gated", 1.0, 1.0, 4000),
            ("CWGD-Gated (2x,a=3)", "gated", 2.0, 3.0, 4000),
        ]
        for nt, rot in [("isotropic", False), ("aligned_1.0", False), ("aligned_1.5", False), ("anisotropic_noncomm", True)]:
            exp4["noise_structure"][nt] = run_quad_config(d=50, kappa=20.0, n_seeds=20, noise_type=nt, rotated=rot, noise_regime="stationary", methods=short_m)
            exp4["noise_structure"][f"{nt}_burst"] = run_quad_config(d=50, kappa=20.0, n_seeds=20, noise_type=nt, rotated=rot, noise_regime="late_burst", methods=short_m)
        exp4["compute_norm"] = run_quad_config(d=50, kappa=20.0, n_seeds=20, noise_regime="stationary", methods=[
            ("Cosine@4000", "cosine", 1.0, 0.0, 4000),
            ("Cosine@4020", "cosine", 1.0, 0.0, 4020),
            ("Cosine@4800", "cosine", 1.0, 0.0, 4800),
            ("Cosine0.5@4020", "cosine", 0.5, 0.0, 4020),
            ("CWGD-Gated@4000 (1x,a=1)", "gated", 1.0, 1.0, 4000),
            ("CWGD-Gated@4000 (2x,a=3)", "gated", 2.0, 3.0, 4000),
        ])
        exp4["compute_norm_burst"] = run_quad_config(d=50, kappa=50.0, n_seeds=20, noise_regime="late_burst", methods=[
            ("Cosine@4000", "cosine", 1.0, 0.0, 4000),
            ("Cosine@4020", "cosine", 1.0, 0.0, 4020),
            ("Cosine@4800", "cosine", 1.0, 0.0, 4800),
            ("Cosine0.5@4020", "cosine", 0.5, 0.0, 4020),
            ("CWGD-Gated@4000 (1x,a=1)", "gated", 1.0, 1.0, 4000),
            ("CWGD-Gated@4000 (2x,a=3)", "gated", 2.0, 3.0, 4000),
        ])
        d_e, P_e = 20, 20
        rot_rows = []
        rng_rot = np.random.default_rng(777)
        for kp in [10.0, 50.0]:
            eigs_e = np.geomspace(1.0, kp, d_e)
            Lam = np.diag(eigs_e)
            for deg in [0, 15, 30, 45]:
                rad = np.deg2rad(deg)
                Q_r = np.eye(d_e)
                for k in range(0, d_e - 1, 2):
                    c, s = np.cos(rad), np.sin(rad)
                    Q_r[k:k+2, k:k+2] = np.array([[c, -s], [s, c]])
                H_r = Q_r @ Lam @ Q_r.T
                D_r = np.diag(H_r)
                E_r = H_r - np.diag(D_r)
                off_frac = float(np.linalg.norm(E_r, "fro") / np.linalg.norm(H_r, "fro"))
                true_tr_inv = float(np.trace(Q_r @ np.diag(1.0 / eigs_e) @ Q_r.T))
                diag_tr_inv = float(np.sum(1.0 / D_r))
                mses, rel_errs = [], []
                for _ in range(400):
                    V = rng_rot.choice((-1.0, 1.0), size=(P_e, d_e))
                    d_hat = np.mean(V * (V @ H_r.T), axis=0)
                    mses.append(float(np.sum((d_hat - D_r) ** 2)))
                    rel_errs.append(abs(float(np.sum(1.0 / np.maximum(d_hat, 1e-6))) - true_tr_inv) / true_tr_inv)
                rot_rows.append({
                    "kappa": kp, "theta_deg": deg, "off_diag_frac": off_frac,
                    "true_tr_hinv": true_tr_inv, "diag_tr_inv": diag_tr_inv,
                    "prop2_ratio_le1": diag_tr_inv / true_tr_inv,
                    "hutch_emp_mse": float(np.mean(mses)),
                    "hutch_theo_mse": float(np.sum(E_r ** 2) / P_e),
                    "mean_rel_cwgd_err": float(np.mean(rel_errs)),
                })
        exp4["rotation_estimator"] = rot_rows
        all_res["exp4_ablations"] = exp4

        exp5_rows = []
        rng_th = np.random.default_rng(888)
        for kp in [5.0, 10.0, 20.0, 50.0, 100.0, 500.0]:
            d_t, B_t, sig_t = 50, 16, 0.1
            eigs_t = np.geomspace(1.0, kp, d_t)
            Q_t, _ = np.linalg.qr(rng_th.standard_normal((d_t, d_t)))
            H_t = Q_t @ np.diag(eigs_t) @ Q_t.T
            H_inv_t = Q_t @ np.diag(1.0 / eigs_t) @ Q_t.T
            eta_t = 1.0 / (2.0 * kp)
            A_t = rng_th.standard_normal((d_t, d_t))
            Sigma_an = A_t @ A_t.T
            Sigma_an *= (sig_t ** 2 * d_t) / np.trace(Sigma_an)
            for sname, Sig in [("isotropic", (sig_t ** 2) * np.eye(d_t)), ("anisotropic", Sigma_an)]:
                C_inf = compute_exact_lyapunov_cov(H_t, Sig, eta_t, B_t)
                E_cwgd = 2.0 * float(np.trace(H_inv_t @ Sig))
                E_mse = float(np.trace(C_inf))
                E_exc = 0.5 * float(np.trace(H_t @ C_inf))
                exp5_rows.append({
                    "kappa": kp, "noise": sname, "E_mse": E_mse,
                    "lb": (eta_t / (4.0 * B_t)) * E_cwgd,
                    "ub": (eta_t / (2.0 * B_t * (2.0 - eta_t * kp))) * E_cwgd,
                    "uniform_bound": (eta_t * float(np.trace(Sig))) / (2.0 * B_t),
                    "rho_H_Sigma": float(np.trace(Sig)) / float(np.trace(H_inv_t @ Sig)),
                    "identity_residual": abs((2.0 * E_mse - 2.0 * eta_t * E_exc) - (eta_t / (2.0 * B_t)) * E_cwgd),
                })
        all_res["exp5_theory"] = exp5_rows

    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"Stage {args.stage} saved {out_path} in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
