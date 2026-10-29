"""Calibration of marginal predictive densities (SPEC 8.6).

For each forecaster and sector: the PIT u_t = P(y_it <= observed | f_t, I_t-1), the coverage of
the central 98% interval with Kupiec's test, and the Ljung-Box(10) test on squared PIT z-scores
for volatility clustering the forecaster left unexplained. The Berkowitz test is deliberately
not used: in the prototype it rejected a misspecified forecaster less often than its size.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def hmm_marginal_pit(
    predicted: np.ndarray,
    a: np.ndarray,
    loc: np.ndarray,
    scale: np.ndarray,
    df: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """(T, N) PITs of the regime mixture: weights proportional to predicted(t, k) exp(a(t, k)),
    univariate t marginals with the given location (T, K, N), scale (T, K, N) and df (K,) or
    (T, K). PLAN V6."""
    raise NotImplementedError("evaluation.calibration.hmm_marginal_pit (PLAN V6)")


def kupiec(pit: np.ndarray, level: float = 0.98) -> tuple[float, int, float]:
    """(coverage, days outside, p-value): the share of PITs inside the central interval
    [(1 - level)/2, (1 + level)/2], the number outside it, and Kupiec's likelihood-ratio
    p-value (chi-squared, 1 df) for an outside rate of 1 - level. PLAN V6, test T41."""
    raise NotImplementedError("evaluation.calibration.kupiec (PLAN V6)")


def ljung_box_squared(pit: np.ndarray, lags: int = 10) -> tuple[float, float]:
    """(Q, p-value) of the Ljung-Box test on squared, demeaned PIT z-scores. PLAN V6, T41."""
    raise NotImplementedError("evaluation.calibration.ljung_box_squared (PLAN V6)")


def calibration_table(
    pits: dict[str, np.ndarray], tickers: tuple[str, ...], level: float = 0.98, lags: int = 10
) -> pd.DataFrame:
    """Rows of oos/calibration.csv for every forecaster and sector, PITs (T, N) restricted
    to test days (SPEC 8.6, 9.5). PLAN V6."""
    raise NotImplementedError("evaluation.calibration.calibration_table (PLAN V6)")
