"""Learning-rate schedules: Cosine, Step Decay, EigenCurve, Naive CWGD, GD-Gated, and SNR-Gated CWGD."""

from __future__ import annotations
import numpy as np


def cosine_lr(t: int, T: int, eta_max: float) -> float:
    return 0.5 * eta_max * (1.0 + float(np.cos(np.pi * t / max(T, 1))))


def step_decay_lr(t: int, T: int, eta_max: float) -> float:
    if t < T // 2:
        return eta_max
    if t < (3 * T) // 4:
        return 0.25 * eta_max
    return 0.0625 * eta_max


def eigencurve_schedule(eigs: np.ndarray, T: int, eta_max: float, decay_c: float = 0.25) -> np.ndarray:
    """Piecewise inverse-time EigenCurve schedule (Pan, Ye, & Zhang, ICLR 2022, Eqs. 3.3-3.5).

    Groups eigenvalues into dyadic intervals R_i = [mu * 2^(i-1), mu * 2^i) for i = 1..I_max
    in ascending order of curvature, allocates interval lengths Delta_i proportional to sqrt(s_i),
    and sets the continuous monotone decreasing inverse-time schedule:
        eta_t = 1 / (1/eta_max + decay_c * [sum_{j=1}^{i-1} Delta_j * 2^(j-1) * mu + 2^(i-1) * mu * (t - t_{i-1})]).
    """
    mu = float(np.min(eigs))
    L = float(np.max(eigs))
    kappa = max(L / max(mu, 1e-12), 1.0)
    n_bins = max(1, int(np.ceil(np.log2(kappa + 1e-9))))
    counts = np.zeros(n_bins, dtype=np.float64)
    for ev in eigs:
        idx = min(n_bins - 1, max(0, int(np.floor(np.log2(ev / max(mu, 1e-12) + 1e-12)))))
        counts[idx] += 1.0
    weights = np.sqrt(counts)
    alloc = np.maximum(1, np.round(T * weights / np.sum(weights))).astype(int)
    alloc[-1] = max(1, int(alloc[-1]) + (T - int(np.sum(alloc))))

    lrs = []
    denom_acc = 1.0 / max(eta_max, 1e-12)
    for i in range(n_bins):
        slope = decay_c * mu * (2.0 ** i)
        dt = int(alloc[i])
        for k in range(dt):
            lrs.append(1.0 / (denom_acc + slope * k))
        denom_acc += slope * dt
    arr = np.array(lrs[:T], dtype=np.float64)
    if arr.size < T:
        arr = np.pad(arr, (0, T - arr.size), constant_values=arr[-1])
    return arr


class CWGDSchedulerState:
    """Stateful modulation controller for Naive CWGD-Cosine, GD-Gated, and SNR-Gated CWGD-Cosine.

    Reference tracking follows Algorithm 1 with beta_ref in [0, 1]:
      - beta_ref = 1.0 freezes cwgd_ref at its initial step-0 value (used on quadratics).
      - beta_ref in [0, 1) updates cwgd_ref <- beta_ref * cwgd_ref + (1 - beta_ref) * cwgd_t.
    """

    def __init__(self, alpha=1.0, beta_snr=0.90, beta_ref=1.0, eps=1e-12, mode="gated", use_cosine=True):
        if not (0.0 <= float(beta_ref) <= 1.0):
            raise ValueError("beta_ref must lie in [0, 1].")
        self.alpha = float(alpha)
        self.beta_snr = float(beta_snr)
        self.beta_ref = float(beta_ref)
        self.eps = float(eps)
        self.mode = mode
        self.use_cosine = use_cosine
        self.t = 0
        self.cwgd_ref = None
        self.M_ema = 0.0
        self.N_ema = 0.0

    def step(self, eta_base: float, T: int, cwgd_t: float, grad_norm_hinv_sq=None, batch_size: int = 16):
        base = cosine_lr(self.t, T, eta_base) if self.use_cosine else eta_base
        self.t += 1
        if self.alpha <= 0.0:
            return base, 0.0, 1.0
        cwgd_pos = max(float(cwgd_t), self.eps)
        if self.cwgd_ref is None:
            self.cwgd_ref = cwgd_pos
        elif self.beta_ref < 1.0:
            self.cwgd_ref = self.beta_ref * self.cwgd_ref + (1.0 - self.beta_ref) * cwgd_pos
        r_t = cwgd_pos / max(self.cwgd_ref, self.eps)
        if self.mode == "naive":
            phi_t = 1.0
        elif self.mode == "gated":
            if grad_norm_hinv_sq is None:
                phi_t = 1.0
            else:
                N_t = cwgd_pos / (2.0 * float(batch_size))
                self.M_ema = self.beta_snr * self.M_ema + (1.0 - self.beta_snr) * float(grad_norm_hinv_sq)
                self.N_ema = self.beta_snr * self.N_ema + (1.0 - self.beta_snr) * N_t
                bc = 1.0 - self.beta_snr ** self.t
                phi_t = float(min(1.0, max(0.0, (self.N_ema / bc) / (self.M_ema / bc + self.eps))))
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        return float(base / (1.0 + self.alpha * phi_t * r_t)), float(phi_t), float(r_t)
