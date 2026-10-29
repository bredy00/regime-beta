"""Simulation from a fitted model, for tests and the parametric bootstrap (SPEC 7.4)."""

from __future__ import annotations

import jax

from regime_beta.model.params import Params
from regime_beta.model.spec import ModelSpec


def simulate(
    params: Params, spec: ModelSpec, T: int, key: jax.Array, F_given: jax.Array | None = None
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Draw (F, Y, states) of length T exactly from the fitted model: S_1 uniform (the model's
    pi), latent scales per the scale link. Without the factor block, F_given (the observed
    factors) is required and the draw is conditional on it. PLAN M5."""
    raise NotImplementedError("model.simulate.simulate (PLAN M5)")
