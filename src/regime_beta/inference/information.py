"""Observed information, delta method and conditional standard errors (SPEC 7.1, 7.3, 7.6)."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax

from regime_beta.core.arrays import PanelArrays
from regime_beta.inference.em import FitResult
from regime_beta.model.likelihood import PooledScale


class Information(NamedTuple):
    eta: jax.Array  # free unconstrained coordinates at the optimum
    info: jax.Array  # -d2 O / d eta2 on the free coordinates
    cov_obs: jax.Array | None  # inverse of the observed information; None if not PD
    cov_rob: jax.Array | None  # sandwich of SPEC 7.2; None if not computed
    eig_min: float
    eig_max: float
    positive_definite: bool


def observed_information(
    fit: FitResult, panel: PanelArrays, sigma0: PooledScale | None
) -> Information:
    """-d2 O / d eta2 on fit.free by jax.hessian, symmetrised and inverted by Cholesky
    (SPEC 7.1). PLAN I1."""
    raise NotImplementedError("inference.information.observed_information (PLAN I1)")


def delta_method(
    g: Callable[[jax.Array], jax.Array], info: Information
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """(g(eta_hat), se_obs, se_rob) with Cov(g) = G V G' for V_obs and V_rob (SPEC 7.3).
    PLAN I1."""
    raise NotImplementedError("inference.information.delta_method (PLAN I1)")


def conditional_se(fit: FitResult, panel: PanelArrays) -> jax.Array:
    """Standard errors of B, shape (K, F + 1, N), treating gamma and u_e as known
    (SPEC 7.6, diagnostic only). PLAN I1."""
    raise NotImplementedError("inference.information.conditional_se (PLAN I1)")
