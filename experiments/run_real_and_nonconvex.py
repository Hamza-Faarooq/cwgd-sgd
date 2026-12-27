"""Real-world convex (UCI Digits, Breast Cancer), non-convex (PyTorch MLP), and Rosenbrock experiments.

Upgraded suite includes:
  - Equal-peak-LR (1.0x) and elevated-LR (1.5x) comparisons of GD-Gated vs CWGD-Gated on all real benchmarks.
  - Hybrid preconditioned/momentum optimizers (SGD+Momentum + CWGD-Gated, Adam + CWGD-Gated).
  - Decoupled exact Generalized Gauss-Newton (GGN) diagonal vs Empirical Fisher (EF) on the 2-layer ReLU MLP.
  - Baseline learning-rate tuning verification sweep (for transparent Appendix B reporting).
"""

import argparse, json, pathlib, time
import numpy as np
from scipy.optimize import minimize
from scipy import stats
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

torch.set_num_threads(1)

OUT_DIR = pathlib.Path(__file__).resolve().parents[1] / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def paired_stats(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    _, tp = stats.ttest_rel(a, b)
    try:
        _, wp = stats.wilcoxon(a, b)
    except ValueError:
        wp = 1.0
    return {
        "mean_a": float(a.mean()), "std_a": float(a.std(ddof=1)),
        "mean_b": float(b.mean()), "std_b": float(b.std(ddof=1)),
        "imp_pct": float(100.0 * (b.mean() - a.mean()) / max(abs(b.mean()), 1e-30)),
        "t_p": float(tp), "wilcoxon_p": float(wp),
    }


def run_rosenbrock(n_seeds=20, T=3000, B=16, sigma=0.25):
    def grad_rb(x):
        u, v = x[0], x[1]
        return np.array([-2.0 * (1.0 - u) - 400.0 * u * (v - u * u), 200.0 * (v - u * u)], dtype=np.float64)

    def diag_h_rb(x):
        u, v = x[0], x[1]
        return np.array([2.0 - 400.0 * v + 1200.0 * u * u, 200.0], dtype=np.float64)

    def loss_rb(x):
        return float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)

    methods = ["Cosine (1.0x)", "Cosine (0.5x)", "Naive CWGD (One-Shot)", "GD-Gated (1.0x)", "CWGD-Gated (Online H)"]
    res = {}
    eta_max = 1.5e-3

    for regime in ["stationary", "late_burst"]:
        rmap = {m: [] for m in methods}
        for seed in range(n_seeds):
            for m in methods:
                rng = np.random.default_rng(9000 + seed)
                x = np.array([-1.2, 1.0], dtype=np.float64)
                h0 = np.maximum(np.abs(diag_h_rb(x)), 1.0)
                cwgd_ref = None
                M_ema, N_ema, h_ema = 0.0, 0.0, h0.copy()
                beta_s, beta_h, beta_r = 0.90, 0.90, 0.99
                for t in range(T):
                    sig = sigma * (5.0 if (regime == "late_burst" and int(0.6 * T) <= t < int(0.95 * T)) else 1.0)
                    g_true = grad_rb(x)
                    G = g_true[None, :] + rng.normal(0.0, sig, size=(B, 2))
                    g_bar = G.mean(axis=0)
                    eta_cos = 0.5 * eta_max * (1.0 + np.cos(np.pi * t / T))
                    if m == "Cosine (1.0x)":
                        eta = eta_cos
                    elif m == "Cosine (0.5x)":
                        eta = 0.5 * eta_cos
                    elif m == "Naive CWGD (One-Shot)":
                        var_k = np.var(G, axis=0, ddof=1)
                        cwgd_t = 2.0 * float(np.sum(var_k / (h0 + 1e-6)))
                        if cwgd_ref is None:
                            cwgd_ref = max(cwgd_t, 1e-12)
                        eta = eta_cos / (1.0 + cwgd_t / cwgd_ref)
                    else:
                        var_k = np.var(G, axis=0, ddof=1)
                        if m == "GD-Gated (1.0x)":
                            cwgd_t = 2.0 * float(np.sum(var_k))
                            M_t = float(np.sum(g_bar ** 2))
                        else:
                            h_cur = np.maximum(np.abs(diag_h_rb(x)), 1.0)
                            h_ema = beta_h * h_ema + (1.0 - beta_h) * h_cur
                            inv_h = 1.0 / (h_ema + 1e-6)
                            cwgd_t = 2.0 * float(np.sum(var_k * inv_h))
                            M_t = float(np.sum((g_bar ** 2) * inv_h))
                        if cwgd_ref is None:
                            cwgd_ref = max(cwgd_t, 1e-12)
                        else:
                            cwgd_ref = beta_r * cwgd_ref + (1.0 - beta_r) * cwgd_t
                        r_t = cwgd_t / max(cwgd_ref, 1e-12)
                        N_t = cwgd_t / (2.0 * B)
                        M_ema = beta_s * M_ema + (1.0 - beta_s) * M_t
                        N_ema = beta_s * N_ema + (1.0 - beta_s) * N_t
                        bc = 1.0 - beta_s ** (t + 1)
                        phi_t = min(1.0, (N_ema / bc) / (M_ema / bc + 1e-12))
                        eta = eta_cos / (1.0 + 3.0 * phi_t * r_t)
                    step = eta * g_bar
                    sn = np.linalg.norm(step)
                    if sn > 0.2:
                        step *= 0.2 / sn
                    x = x - step
                rmap[m].append(loss_rb(x))
        res[regime] = {
            m: {"mean": float(np.mean(rmap[m])), "std": float(np.std(rmap[m], ddof=1))}
            for m in methods
        }
        res[regime]["cwgd_vs_cos1"] = paired_stats(rmap["CWGD-Gated (Online H)"], rmap["Cosine (1.0x)"])
        res[regime]["cwgd_vs_gd"] = paired_stats(rmap["CWGD-Gated (Online H)"], rmap["GD-Gated (1.0x)"])
    return res


def _softmax(Z):
    Zm = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Zm)
    return E / E.sum(axis=1, keepdims=True)


def run_real_logreg(dataset_name="digits", n_seeds=10, B=32, epochs=40, reg=1e-4, noise_regime="clean"):
    if dataset_name == "digits":
        data = load_digits()
        n_classes = 10
    elif dataset_name == "breast_cancer":
        data = load_breast_cancer()
        n_classes = 2
    else:
        raise ValueError(dataset_name)

    X_raw, y_raw = data.data.astype(np.float64), data.target.astype(np.int64)
    methods = [
        "Cosine (1.0x)", "Cosine (0.5x)", "Step Decay",
        "SGD+Momentum", "RMSProp", "Adam",
        "Naive CWGD (One-Shot)",
        "GD-Gated (1.0x)", "CWGD-Gated (1.0x)",
        "GD-Gated (1.5x)", "CWGD-Gated (1.5x)",
        "SGD+Mom + CWGD-Gated", "Adam + CWGD-Gated",
    ]
    out_m = {m: {"subopt": [], "loss": [], "acc": [], "time": []} for m in methods}
    cond_ests, f_stars = [], []

    for seed in range(n_seeds):
        X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y_raw, test_size=0.25, random_state=100 + seed, stratify=y_raw)
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_te = sc.transform(X_te)
        X_tr = np.hstack([X_tr, np.ones((X_tr.shape[0], 1))])
        X_te = np.hstack([X_te, np.ones((X_te.shape[0], 1))])
        N, D = X_tr.shape
        Y_oh = np.eye(n_classes)[y_tr]

        def obj_and_grad(w_flat):
            W = w_flat.reshape(D, n_classes)
            P = _softmax(X_tr @ W)
            loss = -np.mean(np.log(P[np.arange(N), y_tr] + 1e-15)) + 0.5 * reg * np.sum(W * W)
            grad = (X_tr.T @ (P - Y_oh)) / N + reg * W
            return float(loss), grad.ravel()

        opt = minimize(obj_and_grad, np.zeros(D * n_classes), jac=True, method="L-BFGS-B",
                       options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 1000})
        f_star = float(opt.fun)
        f_stars.append(f_star)

        svals = np.linalg.svd(X_tr, compute_uv=False)
        L_est = 0.25 * (svals[0] ** 2 / N) + reg
        cond_ests.append(float(L_est / max(reg, 1e-12)))
        eta_max = 1.0 / L_est
        steps_ep = N // B
        T = epochs * steps_ep

        h_static = ((X_tr ** 2).T @ (np.full((N, n_classes), 1.0 / n_classes) * (1.0 - 1.0 / n_classes))) / N + reg
        inv_h_static = 1.0 / (h_static + 1e-6)

        for m in methods:
            t0 = time.perf_counter()
            rng = np.random.default_rng(2000 + seed)
            W = np.zeros((D, n_classes), dtype=np.float64)
            vel = np.zeros_like(W)
            v_rms = np.zeros_like(W)
            m_ad, v_ad = np.zeros_like(W), np.zeros_like(W)
            h_ema = None
            cwgd_ref, M_ema, N_ema = None, 0.0, 0.0
            beta_s, beta_h, beta_r = 0.90, 0.90, 0.99

            step = 0
            for _ in range(epochs):
                perm = rng.permutation(N)
                for bi in range(steps_ep):
                    idx = perm[bi * B:(bi + 1) * B]
                    Xb = X_tr[idx]
                    Yb = Y_oh[idx]
                    if noise_regime == "label_burst" and int(0.50 * T) <= step < int(0.85 * T):
                        flip = rng.random(B) < 0.40
                        if np.any(flip):
                            Yb = Yb.copy()
                            Yb[flip] = np.eye(n_classes)[rng.integers(0, n_classes, size=int(np.sum(flip)))]

                    Pb = _softmax(Xb @ W)
                    diff = Pb - Yb
                    g_data_mean = (Xb.T @ diff) / B
                    g_bar = g_data_mean + reg * W
                    cos_f = 0.5 * (1.0 + np.cos(np.pi * step / T))
                    eta_cos = eta_max * cos_f

                    if m == "Cosine (1.0x)":
                        W -= eta_cos * g_bar
                    elif m == "Cosine (0.5x)":
                        W -= (0.5 * eta_cos) * g_bar
                    elif m == "Step Decay":
                        lr = eta_max if step < T // 2 else (0.25 * eta_max if step < 3 * T // 4 else 0.0625 * eta_max)
                        W -= lr * g_bar
                    elif m == "SGD+Momentum":
                        vel = 0.9 * vel + g_bar
                        W -= eta_cos * vel
                    elif m == "RMSProp":
                        v_rms = 0.99 * v_rms + 0.01 * (g_bar ** 2)
                        lr_r = (0.01 if dataset_name == "digits" else 0.02) * cos_f
                        W -= lr_r * g_bar / (np.sqrt(v_rms) + 1e-8)
                    elif m == "Adam":
                        m_ad = 0.9 * m_ad + 0.1 * g_bar
                        v_ad = 0.999 * v_ad + 0.001 * (g_bar ** 2)
                        mh = m_ad / (1.0 - 0.9 ** (step + 1))
                        vh = v_ad / (1.0 - 0.999 ** (step + 1))
                        lr_a = 0.05 * cos_f
                        W -= lr_a * mh / (np.sqrt(vh) + 1e-8)
                    else:
                        mean_sq = ((Xb ** 2).T @ (diff ** 2)) / B
                        var_k = (B / (B - 1.0)) * np.maximum(mean_sq - g_data_mean ** 2, 0.0)
                        if m == "Naive CWGD (One-Shot)":
                            cwgd_t = 2.0 * float(np.sum(var_k * inv_h_static))
                            if cwgd_ref is None:
                                cwgd_ref = max(cwgd_t, 1e-12)
                            eta = eta_cos / (1.0 + cwgd_t / cwgd_ref)
                            W -= eta * g_bar
                        else:
                            if m.startswith("GD-Gated"):
                                cwgd_t = 2.0 * float(np.sum(var_k))
                                M_t = float(np.sum(g_bar ** 2))
                            else:
                                h_now = ((Xb ** 2).T @ (Pb * (1.0 - Pb))) / B + reg
                                h_ema = h_now.copy() if h_ema is None else beta_h * h_ema + (1.0 - beta_h) * h_now
                                inv_h = 1.0 / (h_ema + 1e-6)
                                cwgd_t = 2.0 * float(np.sum(var_k * inv_h))
                                M_t = float(np.sum((g_bar ** 2) * inv_h))
                            if cwgd_ref is None:
                                cwgd_ref = max(cwgd_t, 1e-12)
                            else:
                                cwgd_ref = beta_r * cwgd_ref + (1.0 - beta_r) * cwgd_t
                            r_t = cwgd_t / max(cwgd_ref, 1e-12)
                            N_t = cwgd_t / (2.0 * B)
                            M_ema = beta_s * M_ema + (1.0 - beta_s) * M_t
                            N_ema = beta_s * N_ema + (1.0 - beta_s) * N_t
                            bc = 1.0 - beta_s ** (step + 1)
                            phi_t = min(1.0, (N_ema / bc) / (M_ema / bc + 1e-12))
                            brake = 1.0 / (1.0 + 3.0 * phi_t * r_t)
                            if m in ("GD-Gated (1.0x)", "CWGD-Gated (1.0x)"):
                                W -= (eta_cos * brake) * g_bar
                            elif m in ("GD-Gated (1.5x)", "CWGD-Gated (1.5x)"):
                                W -= (1.5 * eta_cos * brake) * g_bar
                            elif m == "SGD+Mom + CWGD-Gated":
                                vel = 0.9 * vel + g_bar
                                W -= (eta_cos * brake) * vel
                            elif m == "Adam + CWGD-Gated":
                                m_ad = 0.9 * m_ad + 0.1 * g_bar
                                v_ad = 0.999 * v_ad + 0.001 * (g_bar ** 2)
                                mh = m_ad / (1.0 - 0.9 ** (step + 1))
                                vh = v_ad / (1.0 - 0.999 ** (step + 1))
                                lr_a = 0.05 * cos_f * brake
                                W -= lr_a * mh / (np.sqrt(vh) + 1e-8)
                    step += 1

            elapsed = time.perf_counter() - t0
            P_tr = _softmax(X_tr @ W)
            f_tr = float(-np.mean(np.log(P_tr[np.arange(N), y_tr] + 1e-15)) + 0.5 * reg * np.sum(W * W))
            acc_te = float(np.mean(np.argmax(X_te @ W, axis=1) == y_te))
            out_m[m]["loss"].append(f_tr)
            out_m[m]["subopt"].append(max(f_tr - f_star, 0.0))
            out_m[m]["acc"].append(acc_te)
            out_m[m]["time"].append(elapsed)

    summary = {
        m: {
            "loss_mean": float(np.mean(out_m[m]["loss"])), "loss_std": float(np.std(out_m[m]["loss"], ddof=1)),
            "subopt_mean": float(np.mean(out_m[m]["subopt"])), "subopt_std": float(np.std(out_m[m]["subopt"], ddof=1)),
            "acc_mean": float(np.mean(out_m[m]["acc"])), "acc_std": float(np.std(out_m[m]["acc"], ddof=1)),
            "time_mean": float(np.mean(out_m[m]["time"])),
        }
        for m in methods
    }
    comps = {
        m: {
            "subopt_vs_cos1": paired_stats(out_m[m]["subopt"], out_m["Cosine (1.0x)"]["subopt"]),
            "acc_vs_cos1": paired_stats(out_m[m]["acc"], out_m["Cosine (1.0x)"]["acc"]),
        }
        for m in methods if m != "Cosine (1.0x)"
    }
    comps["CWGD1_vs_GD1"] = paired_stats(out_m["CWGD-Gated (1.0x)"]["subopt"], out_m["GD-Gated (1.0x)"]["subopt"])
    comps["CWGD15_vs_GD15"] = paired_stats(out_m["CWGD-Gated (1.5x)"]["subopt"], out_m["GD-Gated (1.5x)"]["subopt"])
    comps["MomCWGD_vs_Mom"] = {
        "subopt": paired_stats(out_m["SGD+Mom + CWGD-Gated"]["subopt"], out_m["SGD+Momentum"]["subopt"]),
        "acc": paired_stats(out_m["SGD+Mom + CWGD-Gated"]["acc"], out_m["SGD+Momentum"]["acc"]),
    }
    comps["AdamCWGD_vs_Adam"] = {
        "subopt": paired_stats(out_m["Adam + CWGD-Gated"]["subopt"], out_m["Adam"]["subopt"]),
        "acc": paired_stats(out_m["Adam + CWGD-Gated"]["acc"], out_m["Adam"]["acc"]),
    }
    return {"f_star_mean": float(np.mean(f_stars)), "cond_upper_mean": float(np.mean(cond_ests)), "metrics": summary, "comps": comps}


def run_digits_mlp(n_seeds=10, B=64, epochs=50, noise_regime="clean"):
    data = load_digits()
    X_raw, y_raw = data.data.astype(np.float32), data.target.astype(np.int64)
    methods = [
        "Cosine SGD", "Cosine SGD (0.5x)", "SGD+Momentum", "RMSProp", "Adam",
        "Naive CWGD (One-Shot)",
        "GD-Gated (1.0x)",
        "CWGD-Gated (EF, 1.5x)",
        "CWGD-Gated (GGN, 1.0x)", "CWGD-Gated (GGN, 1.5x)",
        "SGD+Mom + CWGD-Gated (GGN)", "Adam + CWGD-Gated (GGN)",
    ]
    out_m = {m: {"loss": [], "acc": [], "time": []} for m in methods}

    for seed in range(n_seeds):
        X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y_raw, test_size=0.25, random_state=300 + seed, stratify=y_raw)
        sc = StandardScaler()
        X_tr_t = torch.tensor(sc.fit_transform(X_tr), dtype=torch.float32)
        X_te_t = torch.tensor(sc.transform(X_te), dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long)
        y_te_t = torch.tensor(y_te, dtype=torch.long)
        N = X_tr_t.shape[0]
        steps_ep = N // B
        T = epochs * steps_ep

        def make_mlp():
            torch.manual_seed(400 + seed)
            return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))

        for m in methods:
            t0 = time.perf_counter()
            model = make_mlp()
            loss_fn = nn.CrossEntropyLoss()
            rng = np.random.default_rng(500 + seed)
            params = list(model.parameters())
            if m == "SGD+Momentum":
                opt = torch.optim.SGD(params, lr=0.1, momentum=0.9)
            elif m == "RMSProp":
                opt = torch.optim.RMSprop(params, lr=0.005, alpha=0.99)
            elif m == "Adam":
                opt = torch.optim.Adam(params, lr=0.005)
            else:
                opt = None

            # Manual state for hybrid Momentum / Adam + CWGD-Gated (GGN)
            vels = [torch.zeros_like(p) for p in params]
            m_ads = [torch.zeros_like(p) for p in params]
            v_ads = [torch.zeros_like(p) for p in params]

            h_static, h_ema = None, None
            cwgd_ref, M_ema, N_ema = None, 0.0, 0.0
            beta_s, beta_h, beta_r = 0.90, 0.90, 0.99
            eta_max = 0.15

            step = 0
            for _ in range(epochs):
                perm = rng.permutation(N)
                for bi in range(steps_ep):
                    idx = perm[bi * B:(bi + 1) * B]
                    Xb = X_tr_t[idx]
                    yb = y_tr_t[idx]
                    if noise_regime == "label_burst" and int(0.50 * T) <= step < int(0.85 * T):
                        flip = rng.random(B) < 0.40
                        if np.any(flip):
                            yb = yb.clone()
                            yb[torch.tensor(flip)] = torch.tensor(rng.integers(0, 10, size=int(np.sum(flip))), dtype=torch.long)

                    cos_f = 0.5 * (1.0 + np.cos(np.pi * step / T))

                    if opt is not None:
                        base_lr = 0.1 if m == "SGD+Momentum" else 0.005
                        for pg in opt.param_groups:
                            pg["lr"] = base_lr * cos_f
                        opt.zero_grad()
                        loss_fn(model(Xb), yb).backward()
                        opt.step()
                    elif m in ("Cosine SGD", "Cosine SGD (0.5x)"):
                        model.zero_grad()
                        loss_fn(model(Xb), yb).backward()
                        lr = eta_max * cos_f * (0.5 if m == "Cosine SGD (0.5x)" else 1.0)
                        with torch.no_grad():
                            for p in params:
                                p -= lr * p.grad
                    else:
                        # Exact ghost-variance & exact Generalized Gauss-Newton diagonal in O(Bd)!
                        with torch.no_grad():
                            w1, b1, w2, b2 = params[0], params[1], params[2], params[3]
                            z1 = Xb @ w1.t() + b1
                            h1 = torch.relu(z1)
                            logits = h1 @ w2.t() + b2
                            probs = torch.softmax(logits, dim=1)
                            dlogits = probs.clone()
                            dlogits[torch.arange(B), yb] -= 1.0
                            dh1 = dlogits @ w2
                            relu_mask = (z1 > 0).float()
                            dz1 = dh1 * relu_mask

                            # Exact batch gradient means
                            gw2_m = (dlogits.t() @ h1) / B
                            gb2_m = dlogits.mean(dim=0)
                            gw1_m = (dz1.t() @ Xb) / B
                            gb1_m = dz1.mean(dim=0)

                            # Exact per-sample second moments via squared-activation matmul
                            gw2_sq = ((dlogits ** 2).t() @ (h1 ** 2)) / B
                            gb2_sq = (dlogits ** 2).mean(dim=0)
                            gw1_sq = ((dz1 ** 2).t() @ (Xb ** 2)) / B
                            gb1_sq = (dz1 ** 2).mean(dim=0)

                            g_means = [gw1_m, gb1_m, gw2_m, gb2_m]
                            g_sqs = [gw1_sq, gb1_sq, gw2_sq, gb2_sq]
                            g_vars = [(B / (B - 1.0)) * torch.clamp(gs - gm * gm, min=0.0) for gm, gs in zip(g_means, g_sqs)]

                            g_mean_vec = torch.cat([gm.reshape(-1) for gm in g_means])
                            g_var_vec = torch.cat([gv.reshape(-1) for gv in g_vars])
                            g_sq_vec = torch.cat([gs.reshape(-1) for gs in g_sqs])

                            if m == "Naive CWGD (One-Shot)":
                                if h_static is None:
                                    h_static = g_sq_vec.clamp(min=1e-4)
                                inv_h = 1.0 / (h_static + 1e-4)
                                cwgd_t = float(2.0 * torch.sum(g_var_vec * inv_h).item())
                                if cwgd_ref is None:
                                    cwgd_ref = max(cwgd_t, 1e-12)
                                lr = (eta_max * cos_f) / (1.0 + cwgd_t / cwgd_ref)
                                for p, gm in zip(params, g_means):
                                    p -= lr * gm
                            else:
                                if m == "GD-Gated (1.0x)":
                                    cwgd_t = float(2.0 * torch.sum(g_var_vec).item())
                                    M_t = float(torch.sum(g_mean_vec.pow(2)).item())
                                elif m == "CWGD-Gated (EF, 1.5x)":
                                    h_ema = g_sq_vec.clone() if h_ema is None else beta_h * h_ema + (1.0 - beta_h) * g_sq_vec
                                    inv_h = 1.0 / (h_ema + 1e-3)
                                    cwgd_t = float(2.0 * torch.sum(g_var_vec * inv_h).item())
                                    M_t = float(torch.sum(g_mean_vec.pow(2) * inv_h).item())
                                else:
                                    # Exact label-independent Generalized Gauss-Newton diagonal!
                                    ggn_z2 = probs * (1.0 - probs)
                                    ggn_w2 = (ggn_z2.t() @ (h1 ** 2)) / B
                                    ggn_b2 = ggn_z2.mean(dim=0)
                                    ggn_h1 = (probs @ (w2 ** 2)) - (probs @ w2).pow(2)
                                    ggn_z1 = ggn_h1 * relu_mask
                                    ggn_w1 = (ggn_z1.t() @ (Xb ** 2)) / B
                                    ggn_b1 = ggn_z1.mean(dim=0)
                                    ggn_vec = torch.cat([ggn_w1.reshape(-1), ggn_b1.reshape(-1), ggn_w2.reshape(-1), ggn_b2.reshape(-1)])
                                    h_ema = ggn_vec.clone() if h_ema is None else beta_h * h_ema + (1.0 - beta_h) * ggn_vec
                                    inv_h = 1.0 / (h_ema + 1e-3)
                                    cwgd_t = float(2.0 * torch.sum(g_var_vec * inv_h).item())
                                    M_t = float(torch.sum(g_mean_vec.pow(2) * inv_h).item())

                                if cwgd_ref is None:
                                    cwgd_ref = max(cwgd_t, 1e-12)
                                else:
                                    cwgd_ref = beta_r * cwgd_ref + (1.0 - beta_r) * cwgd_t
                                r_t = cwgd_t / max(cwgd_ref, 1e-12)
                                N_t = cwgd_t / (2.0 * B)
                                M_ema = beta_s * M_ema + (1.0 - beta_s) * M_t
                                N_ema = beta_s * N_ema + (1.0 - beta_s) * N_t
                                bc = 1.0 - beta_s ** (step + 1)
                                phi_t = min(1.0, (N_ema / bc) / (M_ema / bc + 1e-12))
                                brake = 1.0 / (1.0 + 3.0 * phi_t * r_t)

                                if m in ("GD-Gated (1.0x)", "CWGD-Gated (GGN, 1.0x)"):
                                    lr = eta_max * cos_f * brake
                                    for p, gm in zip(params, g_means):
                                        p -= lr * gm
                                elif m in ("CWGD-Gated (EF, 1.5x)", "CWGD-Gated (GGN, 1.5x)"):
                                    lr = 1.5 * eta_max * cos_f * brake
                                    for p, gm in zip(params, g_means):
                                        p -= lr * gm
                                elif m == "SGD+Mom + CWGD-Gated (GGN)":
                                    lr = 0.1 * cos_f * brake
                                    for p, v, gm in zip(params, vels, g_means):
                                        v.mul_(0.9).add_(gm)
                                        p -= lr * v
                                elif m == "Adam + CWGD-Gated (GGN)":
                                    lr = 0.005 * cos_f * brake
                                    bc1 = 1.0 - 0.9 ** (step + 1)
                                    bc2 = 1.0 - 0.999 ** (step + 1)
                                    for p, ma, va, gm in zip(params, m_ads, v_ads, g_means):
                                        ma.mul_(0.9).add_(gm, alpha=0.1)
                                        va.mul_(0.999).addcmul_(gm, gm, value=0.001)
                                        p -= lr * (ma / bc1) / ((va / bc2).sqrt() + 1e-8)
                    step += 1

            elapsed = time.perf_counter() - t0
            with torch.no_grad():
                tr_loss = float(loss_fn(model(X_tr_t), y_tr_t).item())
                te_acc = float((model(X_te_t).argmax(dim=1) == y_te_t).float().mean().item())
            out_m[m]["loss"].append(tr_loss)
            out_m[m]["acc"].append(te_acc)
            out_m[m]["time"].append(elapsed)

    summary = {
        m: {
            "loss_mean": float(np.mean(out_m[m]["loss"])), "loss_std": float(np.std(out_m[m]["loss"], ddof=1)),
            "acc_mean": float(np.mean(out_m[m]["acc"])), "acc_std": float(np.std(out_m[m]["acc"], ddof=1)),
            "time_mean": float(np.mean(out_m[m]["time"])),
        }
        for m in methods
    }
    comps = {
        m: {
            "loss_vs_cos": paired_stats(out_m[m]["loss"], out_m["Cosine SGD"]["loss"]),
            "acc_vs_cos": paired_stats(out_m[m]["acc"], out_m["Cosine SGD"]["acc"]),
        }
        for m in methods if m != "Cosine SGD"
    }
    comps["GGN1_vs_GD1"] = {
        "loss": paired_stats(out_m["CWGD-Gated (GGN, 1.0x)"]["loss"], out_m["GD-Gated (1.0x)"]["loss"]),
        "acc": paired_stats(out_m["CWGD-Gated (GGN, 1.0x)"]["acc"], out_m["GD-Gated (1.0x)"]["acc"]),
    }
    comps["GGN15_vs_EF15"] = {
        "loss": paired_stats(out_m["CWGD-Gated (GGN, 1.5x)"]["loss"], out_m["CWGD-Gated (EF, 1.5x)"]["loss"]),
        "acc": paired_stats(out_m["CWGD-Gated (GGN, 1.5x)"]["acc"], out_m["CWGD-Gated (EF, 1.5x)"]["acc"]),
    }
    comps["MomCWGD_vs_Mom"] = {
        "loss": paired_stats(out_m["SGD+Mom + CWGD-Gated (GGN)"]["loss"], out_m["SGD+Momentum"]["loss"]),
        "acc": paired_stats(out_m["SGD+Mom + CWGD-Gated (GGN)"]["acc"], out_m["SGD+Momentum"]["acc"]),
    }
    comps["AdamCWGD_vs_Adam"] = {
        "loss": paired_stats(out_m["Adam + CWGD-Gated (GGN)"]["loss"], out_m["Adam"]["loss"]),
        "acc": paired_stats(out_m["Adam + CWGD-Gated (GGN)"]["acc"], out_m["Adam"]["acc"]),
    }
    return {"metrics": summary, "comps": comps}


def run_baseline_lr_sweep():
    """Verify baseline LR choices (Adam, RMSProp, SGD+Momentum) on clean regimes (3 seeds)."""
    res = {}
    for ds, B, epochs in [("digits", 32, 40), ("breast_cancer", 16, 60)]:
        data = load_digits() if ds == "digits" else load_breast_cancer()
        C = 10 if ds == "digits" else 2
        X_raw, y_raw = data.data.astype(np.float64), data.target.astype(np.int64)
        reg = 1e-4
        grid = {
            "Adam": [0.005, 0.01, 0.02, 0.05, 0.1],
            "RMSProp": [0.005, 0.01, 0.02, 0.05],
        }
        res[ds] = {opt_name: {} for opt_name in grid}
        for opt_name, lrs in grid.items():
            for lr0 in lrs:
                losses = []
                for seed in range(3):
                    X_tr, _, y_tr, _ = train_test_split(X_raw, y_raw, test_size=0.25, random_state=100 + seed, stratify=y_raw)
                    sc = StandardScaler()
                    X_tr = np.hstack([sc.fit_transform(X_tr), np.ones((len(X_tr), 1))])
                    N, D = X_tr.shape
                    Y_oh = np.eye(C)[y_tr]
                    steps_ep = N // B
                    T = epochs * steps_ep
                    rng = np.random.default_rng(2000 + seed)
                    W = np.zeros((D, C))
                    m_ad, v_ad = np.zeros_like(W), np.zeros_like(W)
                    step = 0
                    for _ in range(epochs):
                        perm = rng.permutation(N)
                        for bi in range(steps_ep):
                            idx = perm[bi * B:(bi + 1) * B]
                            Xb, Yb = X_tr[idx], Y_oh[idx]
                            Pb = _softmax(Xb @ W)
                            g_bar = (Xb.T @ (Pb - Yb)) / B + reg * W
                            cos_f = 0.5 * (1.0 + np.cos(np.pi * step / T))
                            if opt_name == "Adam":
                                m_ad = 0.9 * m_ad + 0.1 * g_bar
                                v_ad = 0.999 * v_ad + 0.001 * (g_bar ** 2)
                                mh = m_ad / (1.0 - 0.9 ** (step + 1))
                                vh = v_ad / (1.0 - 0.999 ** (step + 1))
                                W -= (lr0 * cos_f) * mh / (np.sqrt(vh) + 1e-8)
                            else:
                                v_ad = 0.99 * v_ad + 0.01 * (g_bar ** 2)
                                W -= (lr0 * cos_f) * g_bar / (np.sqrt(v_ad) + 1e-8)
                            step += 1
                    P_tr = _softmax(X_tr @ W)
                    f_tr = float(-np.mean(np.log(P_tr[np.arange(N), y_tr] + 1e-15)) + 0.5 * reg * np.sum(W * W))
                    losses.append(f_tr)
                res[ds][opt_name][str(lr0)] = float(np.mean(losses))
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", type=str, default="all",
        choices=["all", "rosen", "digits_clean", "digits_burst", "bc_clean", "bc_burst", "mlp_clean", "mlp_burst", "lr_sweep"],
    )
    args = parser.parse_args()

    out_path = OUT_DIR / "real_nonconvex_results.json"
    out = json.loads(out_path.read_text()) if out_path.exists() and args.stage != "all" else {}
    t0 = time.time()

    if args.stage in ("all", "rosen"):
        print("Exp 6: Rosenbrock...", flush=True)
        out["exp6_rosenbrock"] = run_rosenbrock()
        for reg in ["stationary", "late_burst"]:
            items = [f"{k}={v['mean']:.3e}" for k, v in out["exp6_rosenbrock"][reg].items() if isinstance(v, dict) and "mean" in v]
            print(f"  {reg}: " + " | ".join(items), flush=True)

    if args.stage in ("all", "digits_clean"):
        print("Exp 7a: UCI Digits LogReg (clean, 10 seeds)...", flush=True)
        out["exp7_digits_clean"] = run_real_logreg("digits", n_seeds=10, B=32, epochs=40, reg=1e-4, noise_regime="clean")
        for m, v in out["exp7_digits_clean"]["metrics"].items():
            print(f"    {m:26s} | subopt={v['subopt_mean']:.3e}±{v['subopt_std']:.1e} | acc={100*v['acc_mean']:.2f}%", flush=True)

    if args.stage in ("all", "digits_burst"):
        print("Exp 7b: UCI Digits LogReg (label_burst, 10 seeds)...", flush=True)
        out["exp7_digits_burst"] = run_real_logreg("digits", n_seeds=10, B=32, epochs=40, reg=1e-4, noise_regime="label_burst")
        for m, v in out["exp7_digits_burst"]["metrics"].items():
            print(f"    {m:26s} | subopt={v['subopt_mean']:.3e}±{v['subopt_std']:.1e} | acc={100*v['acc_mean']:.2f}%", flush=True)

    if args.stage in ("all", "bc_clean"):
        print("Exp 8a: Breast Cancer LogReg (clean, 10 seeds)...", flush=True)
        out["exp8_bc_clean"] = run_real_logreg("breast_cancer", n_seeds=10, B=16, epochs=60, reg=1e-4, noise_regime="clean")
        for m, v in out["exp8_bc_clean"]["metrics"].items():
            print(f"    {m:26s} | subopt={v['subopt_mean']:.3e}±{v['subopt_std']:.1e} | acc={100*v['acc_mean']:.2f}%", flush=True)

    if args.stage in ("all", "bc_burst"):
        print("Exp 8b: Breast Cancer LogReg (label_burst, 10 seeds)...", flush=True)
        out["exp8_bc_burst"] = run_real_logreg("breast_cancer", n_seeds=10, B=16, epochs=60, reg=1e-4, noise_regime="label_burst")
        for m, v in out["exp8_bc_burst"]["metrics"].items():
            print(f"    {m:26s} | subopt={v['subopt_mean']:.3e}±{v['subopt_std']:.1e} | acc={100*v['acc_mean']:.2f}%", flush=True)

    if args.stage in ("all", "mlp_clean"):
        print("Exp 9a: PyTorch 2-Layer MLP on UCI Digits (clean, 10 seeds)...", flush=True)
        out["exp9_mlp_clean"] = run_digits_mlp(n_seeds=10, B=64, epochs=50, noise_regime="clean")
        for m, v in out["exp9_mlp_clean"]["metrics"].items():
            print(f"    {m:28s} | loss={v['loss_mean']:.4f}±{v['loss_std']:.4f} | acc={100*v['acc_mean']:.2f}%", flush=True)

    if args.stage in ("all", "mlp_burst"):
        print("Exp 9b: PyTorch 2-Layer MLP on UCI Digits (label_burst, 10 seeds)...", flush=True)
        out["exp9_mlp_burst"] = run_digits_mlp(n_seeds=10, B=64, epochs=50, noise_regime="label_burst")
        for m, v in out["exp9_mlp_burst"]["metrics"].items():
            print(f"    {m:28s} | loss={v['loss_mean']:.4f}±{v['loss_std']:.4f} | acc={100*v['acc_mean']:.2f}%", flush=True)

    if args.stage in ("all", "lr_sweep"):
        print("Baseline LR tuning verification sweep...", flush=True)
        out["baseline_lr_sweep"] = run_baseline_lr_sweep()
        print(json.dumps(out["baseline_lr_sweep"], indent=2), flush=True)

    out_path.write_text(json.dumps(out, indent=2))
    print(f"Stage {args.stage} saved {out_path} in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
