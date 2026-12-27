"""Comprehensive unittest suite (17 tests) verifying every theorem identity and scheduler property."""

import math, pathlib, sys, unittest
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.cwgd import (
    cwgd_pairwise, cwgd_trace, cwgd_diagonal, cwgd_naive_degenerate,
    hutchinson_diagonal, hutchinson_diagonal_fd, compute_exact_lyapunov_cov,
)
from src.schedules import CWGDSchedulerState, cosine_lr, step_decay_lr, eigencurve_schedule


class TestCWGD(unittest.TestCase):
    def test_01_pairwise_equals_trace_full_matrix(self):
        rng = np.random.default_rng(0)
        d, B = 15, 10
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        H_inv = Q @ np.diag(1.0 / np.geomspace(1.0, 25.0, d)) @ Q.T
        G = rng.standard_normal((B, d))
        self.assertTrue(math.isclose(cwgd_pairwise(G, H_inv), cwgd_trace(G, H_inv), rel_tol=1e-12))

    def test_02_diagonal_matches_trace_on_diagonal_H(self):
        rng = np.random.default_rng(1)
        d, B = 20, 12
        eigs = np.geomspace(1.0, 50.0, d)
        G = rng.standard_normal((B, d))
        self.assertTrue(math.isclose(cwgd_diagonal(G, eigs, eps=0.0), cwgd_trace(G, np.diag(1.0 / eigs)), rel_tol=1e-12))

    def test_03_positivity_and_zero_for_identical_gradients(self):
        rng = np.random.default_rng(2)
        eigs = np.linspace(1.0, 10.0, 10)
        G_same = np.tile(rng.standard_normal(10), (8, 1))
        self.assertAlmostEqual(cwgd_diagonal(G_same, eigs), 0.0, places=15)
        self.assertAlmostEqual(cwgd_trace(G_same, np.diag(1.0 / eigs)), 0.0, places=15)
        self.assertGreater(cwgd_diagonal(rng.standard_normal((8, 10)), eigs), 0.0)

    def test_04_degenerate_estimator_collapses_to_d(self):
        G = np.random.default_rng(3).normal(0.0, 3.7, size=(16, 32))
        self.assertTrue(math.isclose(cwgd_naive_degenerate(G), 32.0, rel_tol=1e-12))

    def test_05_hutchinson_exact_on_diagonal_single_probe(self):
        eigs = np.geomspace(1.0, 100.0, 40)
        est = hutchinson_diagonal(lambda v: eigs * v, dim=40, n_probes=1, rng=np.random.default_rng(4))
        self.assertTrue(np.allclose(est, eigs, atol=1e-12))
        est_fd = hutchinson_diagonal_fd(lambda x: eigs * x, np.zeros(40), n_probes=1, delta=1e-5, rng=np.random.default_rng(4))
        self.assertTrue(np.allclose(est_fd, eigs, rtol=1e-7))

    def test_06_hutchinson_unbiased_and_variance_nondiagonal(self):
        rng = np.random.default_rng(5)
        d, P = 12, 8
        A = rng.standard_normal((d, d))
        H = A @ A.T + np.eye(d)
        D = np.diag(H)
        E = H - np.diag(D)
        ests = np.array([hutchinson_diagonal(lambda v: H @ v, d, n_probes=P, rng=rng, min_curv=None) for _ in range(3000)])
        self.assertTrue(np.allclose(ests.mean(axis=0), D, rtol=0.06, atol=0.4))
        emp_mse = float(np.mean(np.sum((ests - D[None, :]) ** 2, axis=1)))
        exact_mse = float(np.sum(E ** 2) / P)
        self.assertLess(abs(emp_mse - exact_mse) / exact_mse, 0.08)

    def test_07_diagonal_cwgd_lower_bounds_true_cwgd_isotropic(self):
        rng = np.random.default_rng(6)
        d = 25
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        eigs = np.geomspace(1.0, 50.0, d)
        H = Q @ np.diag(eigs) @ Q.T
        H_inv = Q @ np.diag(1.0 / eigs) @ Q.T
        self.assertLessEqual(np.sum(1.0 / np.diag(H)), np.trace(H_inv) + 1e-12)

    def test_08_lyapunov_exact_cwgd_identity_and_sandwich(self):
        rng = np.random.default_rng(7)
        d, B = 20, 16
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        eigs = np.geomspace(1.0, 40.0, d)
        H = Q @ np.diag(eigs) @ Q.T
        H_inv = Q @ np.diag(1.0 / eigs) @ Q.T
        A = rng.standard_normal((d, d))
        Sigma = 0.05 * (A @ A.T) / d
        eta = 0.4 / eigs[-1]
        C = compute_exact_lyapunov_cov(H, Sigma, eta, B)
        self.assertLess(np.linalg.norm(C - ((np.eye(d) - eta * H) @ C @ (np.eye(d) - eta * H) + (eta ** 2 / B) * Sigma)), 1e-14)
        E_cwgd = 2.0 * float(np.trace(H_inv @ Sigma))
        E_mse = float(np.trace(C))
        E_excess = 0.5 * float(np.trace(H @ C))
        self.assertTrue(math.isclose(2.0 * E_mse - 2.0 * eta * E_excess, (eta / (2.0 * B)) * E_cwgd, rel_tol=1e-12))
        self.assertLessEqual((eta / (4.0 * B)) * E_cwgd - 1e-14, E_mse)
        self.assertLessEqual(E_mse, (eta / (2.0 * B * (2.0 - eta * eigs[-1]))) * E_cwgd + 1e-14)

    def test_09_preconditioned_newton_sgd_exact_cwgd(self):
        rng = np.random.default_rng(99)
        d, B, eta = 15, 16, 0.5
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        eigs = np.geomspace(1.0, 30.0, d)
        H = Q @ np.diag(eigs) @ Q.T
        H_inv = Q @ np.diag(1.0 / eigs) @ Q.T
        A = rng.standard_normal((d, d))
        Sigma = 0.05 * (A @ A.T) / d
        C = (eta / (B * (2.0 - eta))) * (H_inv @ Sigma @ H_inv)
        self.assertTrue(math.isclose(0.5 * float(np.trace(H @ C)), (eta / (4.0 * B * (2.0 - eta))) * 2.0 * float(np.trace(H_inv @ Sigma)), rel_tol=1e-12))

    def test_10_bias_variance_decomposition_exact(self):
        rng = np.random.default_rng(8)
        d, B = 10, 16
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        H_inv = Q @ np.diag(1.0 / np.geomspace(1.0, 20.0, d)) @ Q.T
        true_g = rng.standard_normal(d)
        A = rng.standard_normal((d, d))
        Sigma = 0.1 * (A @ A.T) / d
        L_cov = np.linalg.cholesky(Sigma + 1e-12 * np.eye(d))
        m_vals = []
        for _ in range(4000):
            g_bar = true_g + (rng.standard_normal((B, d)) @ L_cov.T).mean(axis=0)
            m_vals.append(float(g_bar @ (H_inv @ g_bar)))
        expected = float(true_g @ (H_inv @ true_g)) + float(np.trace(H_inv @ Sigma)) / B
        self.assertLess(abs(np.mean(m_vals) - expected) / expected, 0.03)

    def test_11_alpha_zero_recovers_cosine(self):
        sched = CWGDSchedulerState(alpha=0.0, mode="gated")
        for t in range(50):
            eta, phi, r = sched.step(0.1, 100, cwgd_t=5.0, grad_norm_hinv_sq=10.0)
            self.assertTrue(math.isclose(eta, cosine_lr(t, 100, 0.1), rel_tol=1e-15))
            self.assertEqual((phi, r), (0.0, 1.0))

    def test_12_gated_scheduler_transient_vs_stationary(self):
        s1 = CWGDSchedulerState(alpha=2.0, beta_snr=0.5, mode="gated")
        eta, phi, _ = s1.step(1.0, 1000, cwgd_t=1.0, grad_norm_hinv_sq=1e5, batch_size=16)
        self.assertLess(phi, 1e-4)
        self.assertGreater(eta, 0.999)
        s2 = CWGDSchedulerState(alpha=2.0, beta_snr=0.5, mode="gated")
        eta2, phi2, _ = s2.step(1.0, 1000, cwgd_t=32.0, grad_norm_hinv_sq=1.0, batch_size=16)
        self.assertTrue(math.isclose(phi2, 1.0, rel_tol=1e-10))
        self.assertTrue(math.isclose(eta2, 1.0 / 3.0, rel_tol=1e-10))

    def test_13_naive_scheduler_halving_on_stationary(self):
        s = CWGDSchedulerState(alpha=1.0, mode="naive")
        eta, phi, r = s.step(0.5, 1000, cwgd_t=2.5)
        self.assertTrue(math.isclose(eta, 0.25, rel_tol=1e-12))
        self.assertEqual((phi, r), (1.0, 1.0))

    def test_14_step_decay_and_eigencurve(self):
        self.assertEqual((step_decay_lr(0, 100, 1.0), step_decay_lr(50, 100, 1.0), step_decay_lr(75, 100, 1.0)), (1.0, 0.25, 0.0625))
        ec = eigencurve_schedule(np.geomspace(1.0, 20.0, 50), 1000, 0.025)
        self.assertEqual(ec.shape, (1000,))
        self.assertTrue(np.all(ec > 0) and np.all(ec <= 0.025 + 1e-15))
        self.assertTrue(math.isclose(ec[0], 0.025, rel_tol=1e-12))
        self.assertTrue(np.all(np.diff(ec) <= 1e-15))

    def test_15_errors_and_ema_ref(self):
        for fn, args in [(cwgd_diagonal, (np.ones((1, 5)), np.ones(5))),
                         (cwgd_trace, (np.ones((1, 5)), np.eye(5))),
                         (cwgd_pairwise, (np.ones((1, 5)), np.eye(5)))]:
            with self.assertRaises(ValueError):
                fn(*args)
        s_frozen = CWGDSchedulerState(alpha=1.0, beta_ref=1.0, mode="naive")
        s_frozen.step(1.0, 1000, cwgd_t=10.0)
        s_frozen.step(1.0, 1000, cwgd_t=20.0)
        self.assertEqual(s_frozen.cwgd_ref, 10.0)
        s = CWGDSchedulerState(alpha=1.0, beta_ref=0.9, mode="naive")
        s.step(1.0, 1000, cwgd_t=10.0)
        self.assertEqual(s.cwgd_ref, 10.0)
        s.step(1.0, 1000, cwgd_t=20.0)
        self.assertTrue(math.isclose(s.cwgd_ref, 11.0, rel_tol=1e-12))


    def test_16_cwgd_vs_euclidean_directional_selectivity(self):
        rng = np.random.default_rng(16)
        d, B = 50, 32
        eigs = np.geomspace(1.0, 100.0, d)
        G_base = rng.normal(0.0, 0.1, size=(B, d))
        G_stiff = G_base.copy()
        G_stiff[:, -10:] *= 10.0
        G_flat = G_base.copy()
        G_flat[:, :10] *= 10.0
        r_cwgd_stiff = cwgd_diagonal(G_stiff, eigs) / cwgd_diagonal(G_base, eigs)
        r_gd_stiff = cwgd_diagonal(G_stiff, np.ones(d)) / cwgd_diagonal(G_base, np.ones(d))
        r_cwgd_flat = cwgd_diagonal(G_flat, eigs) / cwgd_diagonal(G_base, eigs)
        r_gd_flat = cwgd_diagonal(G_flat, np.ones(d)) / cwgd_diagonal(G_base, np.ones(d))
        # CWGD suppresses stiff noise relative to Euclidean GD, and amplifies flat noise
        self.assertLess(r_cwgd_stiff, 0.3 * r_gd_stiff)
        self.assertGreater(r_cwgd_flat, 1.5 * r_gd_flat)


    def test_17_mlp_exact_ggn_diagonal(self):
        import torch
        import torch.nn as nn
        torch.manual_seed(17)
        B, Din, Dh, C = 8, 10, 8, 4
        X = torch.randn(B, Din)
        model = nn.Sequential(nn.Linear(Din, Dh), nn.ReLU(), nn.Linear(Dh, C))
        w1, b1, w2, b2 = list(model.parameters())
        with torch.no_grad():
            z1 = X @ w1.t() + b1
            h1 = torch.relu(z1)
            logits = h1 @ w2.t() + b2
            p = torch.softmax(logits, dim=1)
            ggn_z2 = p * (1.0 - p)
            ggn_w2 = (ggn_z2.t() @ (h1 ** 2)) / B
            ggn_b2 = ggn_z2.mean(dim=0)
            ggn_h1 = (p @ (w2 ** 2)) - (p @ w2).pow(2)
            ggn_z1 = ggn_h1 * (z1 > 0).float()
            ggn_w1 = (ggn_z1.t() @ (X ** 2)) / B
            ggn_b1 = ggn_z1.mean(dim=0)
            fast_ggn = torch.cat([ggn_w1.reshape(-1), ggn_b1.reshape(-1), ggn_w2.reshape(-1), ggn_b2.reshape(-1)])
        exact_ggn = torch.zeros_like(fast_ggn)
        for n in range(B):
            logits_n = model(X[n:n+1])[0]
            pn = torch.softmax(logits_n, dim=0).detach()
            H_n = torch.diag(pn) - torch.outer(pn, pn)
            J_rows = []
            for c in range(C):
                model.zero_grad()
                logits_n[c].backward(retain_graph=True)
                J_rows.append(torch.cat([par.grad.detach().reshape(-1) for par in model.parameters()]))
            J = torch.stack(J_rows, dim=0)
            exact_ggn += ((H_n @ J) * J).sum(dim=0)
        exact_ggn /= B
        self.assertLess(float((fast_ggn - exact_ggn).abs().max().item()), 1e-6)


if __name__ == "__main__":
    unittest.main()
