"""Uncertainty: observed information and the delta method (I1), per-day scores, influence
series and robust standard errors (T33, T44, T34), bootstrap and decisions (I3)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from helpers import panel_of, random_params

from regime_beta.config import load_config
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import INIT, TEST, key_for
from regime_beta.inference import em, information
from regime_beta.model import moments, simulate
from regime_beta.model.params import coordinate_names
from regime_beta.model.spec import ModelSpec

DEFAULT_EST = load_config("configs/default.toml").estimation


def warm_fit(spec: ModelSpec, days: int, seed: int) -> tuple[PanelArrays, em.FitResult]:
    """A certified fit warm-started at the generating parameters."""
    truth = random_params(spec, seed=seed)
    f, y, _ = simulate.simulate(truth, spec, days, key_for(seed, TEST, 1))
    panel = panel_of(f, y)
    fit = em.fit(panel, spec, DEFAULT_EST, key_for(1, INIT, spec.K, 0, 0), warm_start=truth)
    assert fit.certificate.certified, fit.certificate.reason
    return panel, fit


# --- I1: observed information, delta method, conditional standard errors --------------------


def test_observed_information_and_the_delta_method() -> None:
    spec = ModelSpec(K=2, N=3, F=2)
    panel, fit = warm_fit(spec, 800, 130)
    info = information.observed_information(fit, panel, None)
    assert info.positive_definite and info.eig_min > 0
    p = info.eta.shape[0]
    assert np.allclose(np.asarray(info.cov_obs) @ np.asarray(info.info), np.eye(p), atol=1e-8)
    params = information.params_of(fit)
    j = list(information.free_index(fit)).index(coordinate_names(spec).index("B[1][1,0]"))
    value, se_obs, se_rob = information.delta_method(lambda e: params(e).B[1, 1, 0], info)
    assert float(value) == pytest.approx(float(fit.params.B[1, 1, 0]), rel=1e-12)
    assert float(se_obs) == pytest.approx(np.sqrt(float(info.cov_obs[j, j])), rel=1e-10)
    assert se_rob is None
    beta, se_beta, _ = information.delta_method(lambda e: moments.capm_beta(params(e), spec), info)
    assert beta.shape == se_beta.shape == (2, 3) and (np.asarray(se_beta) > 0).all()


def test_conditional_standard_errors_by_hand() -> None:
    spec = ModelSpec(K=2, N=3, F=2)
    panel, fit = warm_fit(spec, 600, 134)
    se = np.asarray(information.conditional_se(fit, panel))
    _, _, u_e, _ = em.e_step(fit.params, panel.F, panel.Y, jnp.ones(600), spec, None)
    x = np.hstack([np.ones((600, 1)), panel.F])
    for k in range(2):
        w = np.asarray(fit.posterior.gamma)[:, k] * np.asarray(u_e)[:, k]
        inv = np.linalg.inv((x * w[:, None]).T @ x)
        for i in range(3):
            hand = np.sqrt(float(fit.params.sigma_e[k, i, i]) * np.diag(inv))
            assert np.allclose(se[k, :, i], hand, rtol=1e-9)
