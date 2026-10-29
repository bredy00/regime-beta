"""Parametric bootstrap, label alignment, difference and equivalence decisions
(SPEC 7.4, 7.5, 7.7, 7.8)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from regime_beta.config import EstimationConfig, InferenceConfig
from regime_beta.core.arrays import PanelArrays
from regime_beta.inference.em import FitResult
from regime_beta.model.params import Params

CLASSES = ("meaningful difference", "trivial difference", "equivalent", "inconclusive")


class BootstrapResult(NamedTuple):
    replicates: list[Params]  # aligned, non-excluded replicates
    n_requested: int
    n_excluded: int
    n_relabelled: int


class Decision(NamedTuple):
    """Unadjusted decision quantities for one contrast (SPEC 7.8). Reject when p <= alpha."""

    estimate: float
    se_obs: float
    se_rob: float
    df_rob: int  # EWC degrees of freedom of the robust test
    se_boot: float
    p_boot: float
    p_boot_mcse: float
    p_rob: float
    p_dec: float  # max(p_boot, p_rob)
    # max(c_boot, t_{df, 0.975} se_rob), with c_boot the alpha (R + 1)-th largest |draw - est|
    half_width: float
    p_equiv_boot: float
    p_equiv_rob: float
    p_equiv: float  # max of both: two one-sided tests against +-sesoi
    # |estimate| + max(c_boot90, t_{df, 0.95} se_rob), c_boot90 the 0.1 (R + 1)-th largest
    # |draw - est|: the data rule out |Delta| >= exclusion_bound at the 5% level (SPEC 7.8)
    exclusion_bound: float


class OneSided(NamedTuple):
    """Unadjusted one-sided test of H0: theta >= null against theta < null (SPEC 7.8)."""

    estimate: float
    null: float
    se_obs: float
    se_rob: float
    df_rob: int
    se_boot: float
    p_boot: float  # (1 + #{draw - est <= est - null}) / (R + 1)
    p_boot_mcse: float
    p_rob: float  # t_df.cdf((est - null) / se_rob)
    p_dec: float  # max(p_boot, p_rob)


def align_posterior(gamma_hat: np.ndarray, gamma_rep: np.ndarray) -> np.ndarray:
    """Hungarian matching maximising sum_t gamma_hat[t, k] gamma_rep[t, l], both evaluated on
    the original panel; returns perm with replicate regime perm[k] matched to estimate regime
    k (SPEC 7.5). Never align by ordering or by parameter magnitude. PLAN I3, test T20."""
    raise NotImplementedError("inference.bootstrap.align_posterior (PLAN I3)")


def align_parameters(eta_hat: np.ndarray, eta_rep: np.ndarray, se_obs: np.ndarray) -> np.ndarray:
    """Alternative alignment on regime-specific coordinates standardised by se_obs (SPEC 7.5).
    PLAN I3, test T20."""
    raise NotImplementedError("inference.bootstrap.align_parameters (PLAN I3)")


def bootstrap(
    fit: FitResult, panel: PanelArrays, est: EstimationConfig, inf: InferenceConfig
) -> BootstrapResult:
    """Simulate exactly from the fit (uniform S_1; conditional on F without the factor block),
    refit warm-started, align, exclude degenerate replicates (SPEC 7.4). PLAN I3."""
    raise NotImplementedError("inference.bootstrap.bootstrap (PLAN I3)")


def decide(
    estimate: float,
    draws: np.ndarray,
    se_obs: float,
    se_rob: float,
    df_rob: int,
    sesoi: float,
    alpha: float = 0.05,
) -> Decision:
    """Symmetric bootstrap and robust difference tests, two one-sided equivalence tests and
    the exclusion bound, with the exact conventions of SPEC 7.8. PLAN I3, tests T36, T42."""
    raise NotImplementedError("inference.bootstrap.decide (PLAN I3)")


def decide_one_sided(
    estimate: float,
    draws: np.ndarray,
    se_obs: float,
    se_rob: float,
    df_rob: int,
    null: float,
) -> OneSided:
    """One-sided bootstrap and robust tests of theta < null, for the defensive-beta level
    test of SPEC 8.8. PLAN I3, test T47."""
    raise NotImplementedError("inference.bootstrap.decide_one_sided (PLAN I3)")


def classify(p_diff_adjusted: float, p_equiv_adjusted: float, alpha: float) -> str:
    """One of CLASSES from family-adjusted p-values (SPEC 7.8):
    rejected and not equivalent -> meaningful difference; rejected and equivalent -> trivial
    difference; not rejected and equivalent -> equivalent; neither -> inconclusive. PLAN I3."""
    raise NotImplementedError("inference.bootstrap.classify (PLAN I3)")


def diagnostics(se_obs: np.ndarray, se_rob: np.ndarray, se_boot: np.ndarray) -> dict[str, float]:
    """Median and range of se_rob / se_obs and se_obs / se_boot over loadings (SPEC 7.7).
    PLAN I3."""
    raise NotImplementedError("inference.bootstrap.diagnostics (PLAN I3)")
