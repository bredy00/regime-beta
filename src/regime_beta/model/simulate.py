"""Simulation from a fitted model, for tests and the parametric bootstrap (SPEC 7.4)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from regime_beta.core.linalg import cholesky
from regime_beta.model.likelihood import design
from regime_beta.model.params import Params
from regime_beta.model.spec import ModelSpec


def _latent_scale(key: jax.Array, nu: jax.Array) -> jax.Array:
    """tau ~ Gamma(nu / 2, rate nu / 2), one draw per entry of nu (mean one)."""
    return jax.random.gamma(key, 0.5 * nu) / (0.5 * nu)


def simulate(
    params: Params,
    spec: ModelSpec,
    T: int,
    key: jax.Array,
    F_given: jax.Array | None = None,
    first_state: int | jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Draw (F, Y, states) of length T exactly from the fitted model: S_1 uniform (the model's
    pi), latent scales per the scale link. Without the factor block, F_given (the observed
    factors) is required and the draw is conditional on it. PLAN M5.

    first_state fixes S_1 instead, to continue a chain (T48, amendment A2); every other draw
    is the same as without it, so the default draws are unchanged."""
    if not spec.factor_block and F_given is None:
        raise ValueError("without the factor block, simulate needs the observed factors F_given")
    k_first, k_path, k_tau_f, k_tau_e, k_z_f, k_z_e = jax.random.split(key, 6)
    log_a = jnp.log(params.A)
    if first_state is None:
        first = jax.random.randint(k_first, (), 0, spec.K)
    else:
        first = jnp.asarray(first_state, dtype=int)  # randint's default integer dtype

    def step(state: jax.Array, key_t: jax.Array) -> tuple[jax.Array, jax.Array]:
        nxt = jax.random.categorical(key_t, log_a[state])
        return nxt, nxt

    _, rest = lax.scan(step, first, jax.random.split(k_path, T - 1))
    states = jnp.concatenate([first[None], rest])

    ones = jnp.ones(T)
    if spec.tails == "gaussian":
        tau_f = tau_e = ones
    elif spec.scale_link == "shared":
        tau_f = tau_e = _latent_scale(k_tau_e, params.nu_e[states])
    else:
        tau_e = _latent_scale(k_tau_e, params.nu_e[states])
        tau_f = _latent_scale(k_tau_f, params.nu_f[states]) if spec.has_nu_f else ones

    if spec.factor_block:
        z_f = jax.random.normal(k_z_f, (T, spec.F))
        shock_f = jnp.einsum("tij,tj->ti", cholesky(params.sigma_f)[states], z_f)
        F = params.mu[states] + shock_f / jnp.sqrt(tau_f)[:, None]
    else:
        F = jnp.asarray(F_given)
    z_e = jax.random.normal(k_z_e, (T, spec.N))
    shock_e = jnp.einsum("tij,tj->ti", cholesky(params.sigma_e)[states], z_e)
    mean_y = jnp.einsum("tr,trn->tn", design(F), params.B[states])
    Y = mean_y + shock_e / jnp.sqrt(tau_e)[:, None]
    return F, Y, states
