"""Core Curvature-Weighted Gradient Diversity (CWGD) estimators and curvature utilities."""

from __future__ import annotations
import numpy as np


def cwgd_pairwise(gradients: np.ndarray, H_inv: np.ndarray) -> float:
    """Exact pairwise CWGD (Definition 1) using full inverse Hessian H^{-1}."""
    G = np.asarray(gradients, dtype=np.float64)
    B = G.shape[0]
    if B < 2:
        raise ValueError("Batch size B must be >= 2.")
    total = 0.0
    for i in range(B):
        for j in range(i + 1, B):
            diff = G[i] - G[j]
            total += float(diff @ (H_inv @ diff))
    return (2.0 / (B * (B - 1))) * total


def cwgd_trace(gradients: np.ndarray, H_inv: np.ndarray) -> float:
    """Exact O(B d^2) trace form of CWGD (Proposition 1): 2 * Tr(H^{-1} Sigma_hat)."""
    G = np.asarray(gradients, dtype=np.float64)
    B = G.shape[0]
    if B < 2:
        raise ValueError("Batch size B must be >= 2.")
    centered = G - G.mean(axis=0, keepdims=True)
    Sigma_hat = (centered.T @ centered) / (B - 1)
    return float(2.0 * np.sum(H_inv * Sigma_hat))


def cwgd_diagonal(gradients: np.ndarray, diag_H: np.ndarray, eps: float = 1e-8) -> float:
    """O(B d) diagonal CWGD estimator: 2 * sum_k var_k / (max(d_k, 0) + eps)."""
    G = np.asarray(gradients, dtype=np.float64)
    if G.shape[0] < 2:
        raise ValueError("Batch size B must be >= 2.")
    var_k = np.var(G, axis=0, ddof=1)
    denom = np.maximum(np.asarray(diag_H, dtype=np.float64), 0.0) + eps
    return float(2.0 * np.sum(var_k / denom))


def cwgd_naive_degenerate(gradients: np.ndarray, eps: float = 0.0) -> float:
    """Historical degenerate self-normalized estimator sum_k sigma_k^2 / sigma_k^2 = d."""
    G = np.asarray(gradients, dtype=np.float64)
    var_k = np.var(G, axis=0, ddof=1)
    return float(np.sum(var_k / (var_k + eps)))


def hutchinson_diagonal(hvp_fn, dim: int, n_probes: int = 20, rng=None, min_curv=1e-6) -> np.ndarray:
    """Rademacher Hutchinson diagonal Hessian estimator (Hutchinson, 1989; Bekas et al., 2007)."""
    if rng is None:
        rng = np.random.default_rng(0)
    est = np.zeros(dim, dtype=np.float64)
    for _ in range(n_probes):
        v = rng.choice((-1.0, 1.0), size=dim)
        hv = np.asarray(hvp_fn(v), dtype=np.float64)
        est += v * hv
    est /= float(n_probes)
    if min_curv is not None:
        est = np.maximum(est, min_curv)
    return est


def hutchinson_diagonal_fd(grad_fn, x: np.ndarray, n_probes: int = 20, delta: float = 1e-5, rng=None, min_curv=1e-6) -> np.ndarray:
    """Finite-difference Rademacher Hutchinson diagonal Hessian estimator."""
    g0 = np.asarray(grad_fn(x), dtype=np.float64)
    return hutchinson_diagonal(
        lambda v: (np.asarray(grad_fn(x + delta * v), dtype=np.float64) - g0) / delta,
        dim=x.size, n_probes=n_probes, rng=rng, min_curv=min_curv,
    )


def compute_exact_lyapunov_cov(H: np.ndarray, Sigma: np.ndarray, eta: float, B: int) -> np.ndarray:
    """Exact stationary covariance C_inf of constant-step SGD on quadratic objective."""
    eigs, Q = np.linalg.eigh(H)
    if np.any(eigs <= 0):
        raise ValueError("H must be positive definite.")
    if eta <= 0 or eta >= 2.0 / float(eigs[-1]):
        raise ValueError("Stability requires 0 < eta < 2/L.")
    Sigma_t = Q.T @ Sigma @ Q
    denom = eigs[:, None] + eigs[None, :] - eta * (eigs[:, None] * eigs[None, :])
    C_t = (eta / float(B)) * Sigma_t / denom
    return Q @ C_t @ Q.T
