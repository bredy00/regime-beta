"""Per-day scores, influence series and robust standard errors (SPEC 7.2).

For a scalar quantity g with gradient G on the free coordinates, the influence series is
psi_t = G' I^-1 s_t, where s_t = d JS_t / d eta and I is the information matrix. Its robust
standard error is sqrt(T * Omega), with Omega the equal-weighted cosine (EWC) long-run variance
of psi using floor(0.4 T^(2/3)) cosine terms; robust tests use Student-t critical values with
that many degrees of freedom (Lazarus, Lewis, Stock and Watson 2018).
"""

from __future__ import annotations

import numpy as np

from regime_beta.core.arrays import PanelArrays
from regime_beta.inference.em import FitResult

SCALE_QUANTITIES = ("sigma_f", "sigma_e", "nu_f", "nu_e", "V_f", "V_e", "cov_y", "static_cov")
"""Quantity types whose robust standard errors are unreliable under within-regime volatility
clustering (SPEC 7.2, 14); reported with scale_flag = true and never used for a decision."""


def scores(fit: FitResult, panel: PanelArrays) -> np.ndarray:
    """T x p matrix of d JS_t / d eta on the free coordinates, by jax.jacfwd of the
    prediction-error decomposition; column sums equal the gradient of log L. PLAN I2, T33."""
    raise NotImplementedError("inference.robust.scores (PLAN I2)")


def influence(S: np.ndarray, info: np.ndarray, G: np.ndarray) -> np.ndarray:
    """(T, q) influence series psi = S I^-1 G' for q scalar quantities with gradients G (q, p),
    by Cholesky solves. PLAN I2."""
    raise NotImplementedError("inference.robust.influence (PLAN I2)")


def robust_se(psi: np.ndarray, terms: int | str) -> tuple[np.ndarray, int]:
    """(se_rob for each column of psi, degrees of freedom B): se = sqrt(T * EWC LRV of psi),
    B = floor(0.4 T^(2/3)) when terms is "auto". PLAN I2, tests T34 (slow), T44."""
    raise NotImplementedError("inference.robust.robust_se (PLAN I2)")
