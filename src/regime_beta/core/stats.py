"""Test statistics: EWC and Newey-West long-run variances, the stationary bootstrap,
equal-score tests, Holm and Benjamini-Hochberg (SPEC 7.2, 8.5, 8.8)."""

from __future__ import annotations

from typing import NamedTuple

import jax
import numpy as np


class ScoreTest(NamedTuple):
    """Equal expected score test of SPEC 8.5 for one pair of forecasters."""

    n: int
    mean_diff: float
    ewc_t: float
    ewc_terms: int
    p_ewc: float
    p_sb: float
    p_decision: float  # max(p_ewc, p_sb)
    nw_t: float
    nw_lag: int
    p_nw: float  # reported for continuity only
    influence_share: float  # share of sum(d) from the influence_days largest |d_t|


def nw_lag(n: int) -> int:
    """Newey-West rule of thumb floor(4 (n / 100)^(2/9)). PLAN C4."""
    raise NotImplementedError("core.stats.nw_lag (PLAN C4)")


def newey_west_lrv(d: np.ndarray, lag: int) -> float:
    """Long-run variance of d with Bartlett weights 1 - j / (lag + 1). PLAN C4, test T23."""
    raise NotImplementedError("core.stats.newey_west_lrv (PLAN C4)")


def ewc_terms(n: int) -> int:
    """floor(0.4 n^(2/3)) cosine terms (Lazarus, Lewis, Stock and Watson 2018). PLAN C4."""
    raise NotImplementedError("core.stats.ewc_terms (PLAN C4)")


def ewc_lrv(d: np.ndarray, terms: int) -> float:
    """Equal-weighted cosine long-run variance: mean_j Lambda_j^2 with
    Lambda_j = sqrt(2/n) sum_t (d_t - dbar) cos(pi j (t - 1/2) / n). PLAN C4, test T23."""
    raise NotImplementedError("core.stats.ewc_lrv (PLAN C4)")


def stationary_bootstrap_indices(
    key: jax.Array, n: int, resamples: int, mean_block: int
) -> np.ndarray:
    """(resamples, n) indices of the Politis-Romano stationary bootstrap with geometric block
    lengths of mean mean_block, wrapping around the end. PLAN C4, test T23."""
    raise NotImplementedError("core.stats.stationary_bootstrap_indices (PLAN C4)")


def equal_score_test(
    score_a: np.ndarray,
    score_b: np.ndarray,
    key: jax.Array,
    ewc: int | str,
    sb_resamples: int,
    sb_mean_block: int | str,
    influence_days: int,
) -> ScoreTest:
    """EWC t-test with t_B critical values, stationary-bootstrap p-value, decision
    p = max of both, Newey-West for continuity, influence share (SPEC 8.5). PLAN C4."""
    raise NotImplementedError("core.stats.equal_score_test (PLAN C4)")


def holm(p: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Holm step-down: (adjusted p-values, rejected where adjusted p <= alpha). PLAN C4, T24."""
    raise NotImplementedError("core.stats.holm (PLAN C4)")


def benjamini_hochberg(p: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg step-up: (adjusted p-values, rejected where adjusted p <= q).
    PLAN C4, test T24."""
    raise NotImplementedError("core.stats.benjamini_hochberg (PLAN C4)")


def round_to_se(estimate: float, se: float) -> tuple[str, str]:
    """Format an estimate to the decimal place of the second significant digit of its SE,
    and the SE to two significant digits (SPEC 8.12). PLAN R1."""
    raise NotImplementedError("core.stats.round_to_se (PLAN R1)")
