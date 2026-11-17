"""Scaled forward-backward recursion, predictive scores, path entropy and Viterbi (SPEC 6.1)."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import logsumexp, xlogy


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


def posterior(
    pi: jax.Array, A: jax.Array, a: jax.Array, c: jax.Array, keep: jax.Array | None = None
) -> Posterior:
    """Run the scaled recursion on log b = a + c (factor and asset block log-densities) with
    uniform pi. a is all zeros when the factor block is off; c is the asset block given f
    (the conditional t under a shared scale). PLAN C3, tests T1 to T3, T14, T15.

    Days with zero emission log-density (masked days, SPEC 6.4) leave log L, gamma and xi of
    the other days unchanged when they form a suffix. keep (T,) bool marks the sample's days:
    the scores of the other days are then exactly zero, log L sums the sample's days only, and
    the entropy counts only the transitions into sample days, the path of the sample.
    """
    log_b = a + c
    m = jnp.max(log_b, axis=1)
    bt = jnp.exp(log_b - m[:, None])

    scale0 = jnp.sum(pi * bt[0])
    alpha0 = pi * bt[0] / scale0

    def forward(alpha_prev: jax.Array, bt_t: jax.Array) -> tuple[jax.Array, tuple]:
        pred = alpha_prev @ A
        scale = jnp.sum(pred * bt_t)
        alpha = pred * bt_t / scale
        return alpha, (alpha, pred, scale)

    _, (alphas, preds, scales) = lax.scan(forward, alpha0, bt[1:])
    alpha = jnp.concatenate([alpha0[None], alphas])
    pred = jnp.concatenate([pi[None], preds])
    scale = jnp.concatenate([scale0[None], scales])

    def backward(beta_next: jax.Array, inputs: tuple) -> tuple[jax.Array, jax.Array]:
        bt_next, scale_next = inputs
        beta = A @ (bt_next * beta_next) / scale_next
        return beta, beta

    beta_last = jnp.ones_like(pi)
    _, betas = lax.scan(backward, beta_last, (bt[1:], scale[1:]), reverse=True)
    beta = jnp.concatenate([betas, beta_last[None]])

    gamma = alpha * beta
    xi = alpha[:-1, :, None] * A[None] * (bt[1:] * beta[1:])[:, None, :] / scale[1:, None, None]
    joint = jnp.log(scale) + m
    cond = joint - logsumexp(jnp.log(pred) + a, axis=1)
    pair_terms = xlogy(xi, xi) - xlogy(xi, gamma[:-1, :, None])
    if keep is not None:
        joint = jnp.where(keep, joint, 0.0)
        cond = jnp.where(keep, cond, 0.0)
        pair_terms = jnp.where(keep[1:, None, None], pair_terms, 0.0)
    entropy = -jnp.sum(xlogy(gamma[0], gamma[0])) - jnp.sum(pair_terms)
    return Posterior(
        loglik=jnp.sum(joint),
        gamma=gamma,
        xi=xi,
        filtered=alpha,
        predicted=pred,
        joint_score=joint,
        cond_score=cond,
        entropy=entropy,
    )


def log_smoother(pi: jax.Array, A: jax.Array, log_b: jax.Array) -> jax.Array:
    """Smoothed probabilities P(S_t = k | I_T), shape (T, K), by forward-backward in log
    space. Equal to posterior(...).gamma wherever the scaled recursion works, and finite where
    it is not: parameters met on data they were not fitted to, with exact zeros in A, can
    drive the scaled normaliser to zero (0 / 0), or leave a regime with exactly zero filtered
    mass whose backward variable overflows (0 x inf). Bootstrap alignment needs it (SPEC 7.5);
    log L is finite whenever the log-densities are, because a path that keeps to positive
    entries of A exists."""
    log_a = jnp.log(A)
    first = jnp.log(pi) + log_b[0]
    first = first - logsumexp(first)

    def forward(prev: jax.Array, lb_t: jax.Array) -> tuple[jax.Array, jax.Array]:
        cur = logsumexp(prev[:, None] + log_a, axis=0) + lb_t
        cur = cur - logsumexp(cur)
        return cur, cur

    _, rest = lax.scan(forward, first, log_b[1:])
    log_alpha = jnp.concatenate([first[None], rest])

    def backward(nxt: jax.Array, lb_next: jax.Array) -> tuple[jax.Array, jax.Array]:
        cur = logsumexp(log_a + (lb_next + nxt)[None, :], axis=1)
        cur = cur - logsumexp(cur)
        return cur, cur

    last = jnp.zeros_like(first)
    _, betas = lax.scan(backward, last, log_b[1:], reverse=True)
    log_g = log_alpha + jnp.concatenate([betas, last[None]])
    return jnp.exp(log_g - logsumexp(log_g, axis=1, keepdims=True))


def viterbi(pi: jax.Array, A: jax.Array, log_b: jax.Array) -> jax.Array:
    """Most likely regime path (length T), in log space. PLAN C3."""
    log_a = jnp.log(A)
    score0 = jnp.log(pi) + log_b[0]

    def step(score_prev: jax.Array, lb_t: jax.Array) -> tuple[jax.Array, jax.Array]:
        cand = score_prev[:, None] + log_a
        return jnp.max(cand, axis=0) + lb_t, jnp.argmax(cand, axis=0)

    score_last, back = lax.scan(step, score0, log_b[1:])
    last = jnp.argmax(score_last)

    def trace(state_next: jax.Array, back_t: jax.Array) -> tuple[jax.Array, jax.Array]:
        state = back_t[state_next]
        return state, state

    _, earlier = lax.scan(trace, last, back, reverse=True)
    return jnp.concatenate([earlier, last[None]])


def ffbs(key: jax.Array, pi: jax.Array, A: jax.Array, log_b: jax.Array) -> jax.Array:
    """Forward-filtering backward-sampling of a regime path. Reserved for Stage 2."""
    raise NotImplementedError("core.hmm.ffbs arrives with Stage 2")
