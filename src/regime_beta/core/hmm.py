"""Scaled forward-backward recursion, predictive scores, path entropy and Viterbi (SPEC 6.1)."""

from __future__ import annotations

from typing import NamedTuple

import jax


class Posterior(NamedTuple):
    """Everything one forward-backward pass produces. Arrays are float64."""

    loglik: jax.Array  # scalar log p(y_1:T)
    gamma: jax.Array  # (T, K) smoothed P(S_t = k | I_T)
    xi: jax.Array  # (T - 1, K, K) smoothed P(S_t = j, S_t+1 = k | I_T)
    filtered: jax.Array  # (T, K) P(S_t = k | I_t)
    predicted: jax.Array  # (T, K) P(S_t = k | I_t-1)
    joint_score: jax.Array  # (T,) log p(f_t, y_t | I_t-1)
    cond_score: jax.Array  # (T,) log p(y_t | f_t, I_t-1)
    entropy: jax.Array  # scalar entropy of P(S_1:T | I_T)


def posterior(pi: jax.Array, A: jax.Array, a: jax.Array, c: jax.Array) -> Posterior:
    """Run the scaled recursion on log b = a + c (factor and asset block log-densities) with
    uniform pi. a is all zeros when the factor block is off; c is the asset block given f
    (the conditional t under a shared scale). PLAN C3, tests T1 to T3, T14, T15.
    """
    raise NotImplementedError("core.hmm.posterior (PLAN C3)")


def viterbi(pi: jax.Array, A: jax.Array, log_b: jax.Array) -> jax.Array:
    """Most likely regime path (length T), in log space. PLAN C3."""
    raise NotImplementedError("core.hmm.viterbi (PLAN C3)")


def ffbs(key: jax.Array, pi: jax.Array, A: jax.Array, log_b: jax.Array) -> jax.Array:
    """Forward-filtering backward-sampling of a regime path. Reserved for Stage 2."""
    raise NotImplementedError("core.hmm.ffbs arrives with Stage 2")
