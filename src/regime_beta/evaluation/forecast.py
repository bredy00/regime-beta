"""Forecasters on the conditional log score, rolling origin and comparisons (SPEC 8.2 to 8.5).

Every forecaster, in this stage and later ones, implements the Forecaster protocol,
so the evaluation code never depends on a particular model family (SPEC 9.4).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from regime_beta.config import Config
from regime_beta.core.arrays import PanelArrays

FORECASTERS = ("hmm_frozen", "hmm_rolling", "static_rolling", "ols{W}_gauss", "ols{W}_t")
PRIMARY_PAIRS = (("hmm_rolling", "ols{W}_t"), ("hmm_rolling", "static_rolling"))
"""RQ3 primary family, Holm at alpha (SPEC 8.5, 8.11); every other pair is secondary."""


@runtime_checkable
class Forecaster(Protocol):
    name: str

    def conditional_scores(self, panel: PanelArrays) -> np.ndarray:
        """log p(y_t | f_t, I_t-1) on test days, NaN elsewhere, shape (T,)."""
        ...

    def marginal_pits(self, panel: PanelArrays) -> np.ndarray:
        """(T, N) PITs P(y_it <= observed | f_t, I_t-1) on test days, NaN elsewhere (SPEC 8.6)."""
        ...

    def market_beta_path(self, panel: PanelArrays, kind: str) -> np.ndarray:
        """(T, N) market loading path; kind is "filtered" or "predicted"."""
        ...


def rolling_origins(n_train: int, T: int, every: int) -> list[tuple[int, int]]:
    """(origin, block end) pairs covering the test days; origin 0 reuses the train fit
    (SPEC 8.4). PLAN V1."""
    raise NotImplementedError("evaluation.forecast.rolling_origins (PLAN V1)")


def shrink_correlation(E: np.ndarray) -> tuple[np.ndarray, float]:
    """(shrunk correlation matrix, intensity) of residuals E (W, N): the sample correlations
    shrunk toward zero with the Schafer and Strimmer (2005) target-D intensity, clipped to
    [0, 1]; the unit diagonal is kept (SPEC 8.3). PLAN V1, test T35."""
    raise NotImplementedError("evaluation.forecast.shrink_correlation (PLAN V1)")


def ols_predictive(
    Y_window: np.ndarray, X_window: np.ndarray, x_t: np.ndarray, y_t: np.ndarray, nu: float | None
) -> float:
    """Rolling-OLS predictive log-density of y_t with the leverage factor 1 + h_t and the
    residual covariance built from diag(E'E) / (W - F - 1) and shrink_correlation(E):
    Gaussian when nu is None, otherwise an N-dimensional t with matched covariance
    (SPEC 8.3). PLAN V1, test T35."""
    raise NotImplementedError("evaluation.forecast.ols_predictive (PLAN V1)")


def build_forecasters(cfg: Config, panel: PanelArrays, m_train: str | None) -> list[Forecaster]:
    """The forecasters of SPEC 8.3 for M_A_train, the analysis model on train (SPEC 8.1). When
    there is none (only possible with min_regimes = 1), the regime forecasters use the eligible
    K = 2 train fit with the link of the train BIC choice and are labelled exploratory, or are
    left out when that fit is not eligible (SPEC 8.5). Rolling-origin fits
    only predict: the best non-degenerate fit at an origin is used even when uncertified, with
    its certificate recorded, and an origin whose candidates are all degenerate keeps the
    previous origin's parameters (SPEC 8.4). PLAN V1, T28."""
    raise NotImplementedError("evaluation.forecast.build_forecasters (PLAN V1)")


def compare(scores: pd.DataFrame, pairs: list[tuple[str, str]], cfg: Config) -> pd.DataFrame:
    """core.stats.equal_score_test for each (A, B) pair, plus the episode-excluded decision
    p-value; Holm over PRIMARY_PAIRS gives p_adjusted for the primary family (SPEC 8.5).
    PLAN V2."""
    raise NotImplementedError("evaluation.forecast.compare (PLAN V2)")
