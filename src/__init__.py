"""Curvature-Weighted Gradient Diversity (CWGD) estimators and adaptive schedules."""

from .cwgd import (
    cwgd_pairwise,
    cwgd_trace,
    cwgd_diagonal,
    cwgd_naive_degenerate,
    hutchinson_diagonal,
    hutchinson_diagonal_fd,
    compute_exact_lyapunov_cov,
)
from .schedules import (
    cosine_lr,
    step_decay_lr,
    eigencurve_schedule,
    CWGDSchedulerState,
)
