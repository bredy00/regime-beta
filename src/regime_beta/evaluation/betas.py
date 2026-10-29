"""Beta paths, rolling OLS loadings, path comparison and the RQ1 statistics
(SPEC 5.6, 5.7, 8.7, 8.8)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime_beta.core.arrays import PanelArrays
from regime_beta.inference.em import FitResult


def beta_paths(fit: FitResult, panel: PanelArrays) -> pd.DataFrame:
    """Smoothed, filtered and predicted market loading and CAPM beta per ticker (SPEC 5.6);
    without the factor block the CAPM beta uses the gamma-weighted factor covariance
    (SPEC 5.9). PLAN V3."""
    raise NotImplementedError("evaluation.betas.beta_paths (PLAN V3)")


def rolling_ols_loading(panel: PanelArrays, window: int) -> np.ndarray:
    """(T, N) market loading of an OLS on days t - W + 1 .. t; NaN before W days. PLAN V3."""
    raise NotImplementedError("evaluation.betas.rolling_ols_loading (PLAN V3)")


def path_comparison(
    regime_path: np.ndarray, rolling_path: np.ndarray, max_lag: int = 20
) -> dict[str, float]:
    """Correlation, mean absolute gap and the lag maximising the cross-correlation of daily
    changes (positive: the rolling path lags). PLAN V3."""
    raise NotImplementedError("evaluation.betas.path_comparison (PLAN V3)")


def log_dispersion_ratio(beta_capm: np.ndarray, top: int, bottom: int) -> float:
    """log of sd_i(beta_CAPM[top, i]) / sd_i(beta_CAPM[bottom, i]) over the sectors, standard
    deviations with ddof 0: below 0, sector betas are closer together in the most volatile
    regime (SPEC 8.8). Differentiable when written with jax.numpy. PLAN V4, test T47."""
    raise NotImplementedError("evaluation.betas.log_dispersion_ratio (PLAN V4)")


def k_sensitivity(
    fits: dict[str, FitResult],
    estimates: dict[str, pd.DataFrame],
    eligible: dict[str, bool],
    selected: str,
    analysis: str,
) -> pd.DataFrame:
    """Rows of k_sensitivity.csv (SPEC 8.8, 9.5): for every certified full-sample fit with the
    analysis model's scale link and K >= 2, the estimate, se_obs and se_rob of every RQ1
    statistic (contrasts, top-regime betas, log dispersion ratio), with its eligibility and
    whether it is M_star (selected) or M_A (analysis). No p-values and no decisions: the table
    shows whether the answer depends on K. PLAN V4, test T50."""
    raise NotImplementedError("evaluation.betas.k_sensitivity (PLAN V4)")


def rq1_table(
    decisions: pd.DataFrame,
    primary_family: tuple[str, ...],
    alpha: float,
    fdr_q: float,
) -> pd.DataFrame:
    """Rows of {model}/rq1.csv (SPEC 8.8, 9.5):
    - primary family: Delta_CAPM of the defensive sectors, Holm on the difference and on the
      equivalence p-values, four-way classification, fragile flags, exclusion bounds;
    - secondary family: Delta_CAPM and Delta_FF of every sector, BH on both;
    - level family: beta_CAPM in the top regime of the defensive sectors against 1, one-sided,
      Holm;
    - dispersion: the log dispersion ratio, two-sided, alone.
    PLAN V4."""
    raise NotImplementedError("evaluation.betas.rq1_table (PLAN V4)")
