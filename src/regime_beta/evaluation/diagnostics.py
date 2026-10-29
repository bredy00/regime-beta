"""Regime diagnostics, regime source, composition breaks, episodes and the coherence check
(SPEC 8.9, 8.10)."""

from __future__ import annotations

import jax
import numpy as np
import pandas as pd

from regime_beta.config import CompositionEvent, Episode, EstimationConfig
from regime_beta.core.arrays import PanelArrays
from regime_beta.inference.em import FitResult


def regime_diagnostics(fit: FitResult) -> dict[str, object]:
    """Occupancy, Viterbi shares, durations, APP and normalised entropy. PLAN V5."""
    raise NotImplementedError("evaluation.diagnostics.regime_diagnostics (PLAN V5)")


def episode_table(
    fit: FitResult, panel: PanelArrays, episodes: tuple[Episode, ...]
) -> pd.DataFrame:
    """Days, Viterbi shares and mean smoothed probabilities per episode, clipped to the
    sample; an episode with no day in the sample is listed as outside it. PLAN V5."""
    raise NotImplementedError("evaluation.diagnostics.episode_table (PLAN V5)")


def regime_source(
    fit: FitResult, panel: PanelArrays, est: EstimationConfig, key: jax.Array
) -> tuple[dict[str, float], np.ndarray]:
    """Agreement of the analysis model's regime path with a Student-t HMM with the same K
    fitted to the factors alone (small-EM from volatility and random candidates): the
    Hungarian-matched share of days with the same most likely regime, and the correlation of
    the top-regime smoothed probabilities (SPEC 8.9). Also returns the factor-only path (T,),
    the argmax of its smoothed probabilities ordered by market variance, for
    composition_breaks. PLAN V5, test T46."""
    raise NotImplementedError("evaluation.diagnostics.regime_source (PLAN V5)")


def composition_breaks(
    panel: PanelArrays, events: tuple[CompositionEvent, ...], factor_path: np.ndarray | None
) -> pd.DataFrame:
    """Rows of composition_breaks.csv (SPEC 8.9). One regression per ticker listed in any
    event: the sector on the factors with coefficients specific to each regime of factor_path
    (one regime when None; regimes with fewer than 30 days pooled), plus post-event shifts,
    common to all regimes, for every event that lists the ticker and has at least 250 days on
    either side; days weighted by the inverse residual variance of their regime from a first
    unweighted fit of the same regression. For each event, the HC3 Wald test of its F + 1
    shifts in F form; Benjamini-Hochberg within each event; events_in_regression counts the
    shift blocks. Events without enough days are listed with NaN. PLAN V5, test T48."""
    raise NotImplementedError("evaluation.diagnostics.composition_breaks (PLAN V5)")


def coherence(fit_k: FitResult, fit_1: FitResult) -> pd.DataFrame:
    """Implied static CAPM betas of M_star against the K = 1 betas with the same scale link
    (SPEC 8.10). PLAN V5."""
    raise NotImplementedError("evaluation.diagnostics.coherence (PLAN V5)")
