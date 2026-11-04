"""Beta paths, rolling OLS loadings, path comparison and the RQ1 statistics
(SPEC 5.6, 5.7, 8.7, 8.8)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import linalg

from regime_beta.core.arrays import PanelArrays
from regime_beta.inference.em import FitResult
from regime_beta.model.moments import capm_beta, factor_moments


def beta_paths(fit: FitResult, panel: PanelArrays) -> pd.DataFrame:
    """Smoothed, filtered and predicted market loading and CAPM beta per ticker (SPEC 5.6);
    without the factor block the CAPM beta uses the gamma-weighted factor covariance
    (SPEC 5.9). PLAN V3.

    Long format over the fit's sample days: date, ticker, loading_{kind}, capm_{kind} for
    kind in smoothed, filtered, predicted."""
    spec = fit.spec
    n = int(fit.diagnostics.get("n_days", panel.T))
    V_f = None
    if not spec.factor_block:
        mask = jnp.asarray(np.arange(panel.T) < n, dtype=jnp.float64)
        V_f = factor_moments(fit.posterior.gamma, jnp.asarray(panel.F), mask)[1]
    loading = np.asarray(fit.params.B[:, 1, :])  # (K, N)
    capm = np.asarray(capm_beta(fit.params, spec, V_f))  # (K, N)
    post = fit.posterior
    columns: dict[str, np.ndarray] = {}
    for kind, probs in (("smoothed", post.gamma), ("filtered", post.filtered),
                        ("predicted", post.predicted)):  # fmt: skip
        p = np.asarray(probs)[:n]
        columns[f"loading_{kind}"] = (p @ loading).reshape(-1)
        columns[f"capm_{kind}"] = (p @ capm).reshape(-1)
    n_tickers = len(panel.tickers)
    frame = pd.DataFrame(
        {
            "date": np.repeat(panel.dates[:n], n_tickers),
            "ticker": np.tile(np.asarray(panel.tickers, dtype=object), n),
            **columns,
        }
    )
    frame["ticker"] = frame["ticker"].astype("string")
    return frame


def rolling_ols_loading(panel: PanelArrays, window: int) -> np.ndarray:
    """(T, N) market loading of an OLS on days t - W + 1 .. t; NaN before W days. PLAN V3."""
    T, N = panel.Y.shape
    out = np.full((T, N), np.nan)
    Z = np.hstack([np.ones((T, 1)), panel.F])
    for t in range(window - 1, T):
        z, y = Z[t - window + 1 : t + 1], panel.Y[t - window + 1 : t + 1]
        factor = linalg.cho_factor(z.T @ z, lower=True)
        out[t] = linalg.cho_solve(factor, z.T @ y)[1]
    return out


def path_comparison(
    regime_path: np.ndarray, rolling_path: np.ndarray, max_lag: int = 20
) -> dict[str, float]:
    """Correlation, mean absolute gap and the lag maximising the cross-correlation of daily
    changes (positive: the rolling path lags). PLAN V3.

    Days where either path is missing are dropped first; lag L correlates the regime path's
    change on day t with the rolling path's change on day t + L."""
    a, b = np.asarray(regime_path, dtype=np.float64), np.asarray(rolling_path, dtype=np.float64)
    both = np.isfinite(a) & np.isfinite(b)
    a, b = a[both], b[both]
    da, db = np.diff(a), np.diff(b)
    best_lag, best = 0, -np.inf
    for lag in range(-max_lag, max_lag + 1):
        x, y = (da[: len(da) - lag], db[lag:]) if lag >= 0 else (da[-lag:], db[: len(db) + lag])
        if len(x) > 2:
            c = float(np.corrcoef(x, y)[0, 1])
            if c > best:
                best_lag, best = lag, c
    return {
        "correlation": float(np.corrcoef(a, b)[0, 1]),
        "mean_abs_diff": float(np.mean(np.abs(a - b))),
        "lag": float(best_lag),
        "lag_correlation": best,
    }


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
