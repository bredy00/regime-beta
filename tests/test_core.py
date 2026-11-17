"""Core numerics: linear algebra (C1), Student-t pieces (T4, T6, T30), the HMM recursion
(T1 to T3, T14, T15) and test statistics (T23, T24)."""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats
from scipy.special import logsumexp

from regime_beta.core import hmm, linalg, student_t
from regime_beta.core import stats as stats_mod
from regime_beta.core.keys import TEST, key_for


def draws(seed: int, shape: tuple[int, ...], *ids: int) -> np.ndarray:
    return np.asarray(jax.random.normal(key_for(seed, TEST, *ids), shape), dtype=np.float64)


def spd(seed: int, d: int) -> np.ndarray:
    """A well-conditioned symmetric positive definite matrix."""
    a = draws(seed, (d, d))
    return a @ a.T + d * np.eye(d)


# --- C1: linear algebra ----------------------------------------------------------------------


def test_cholesky_factor_and_clear_error() -> None:
    s = spd(1, 5)
    low = np.asarray(linalg.cholesky(jnp.asarray(s)))
    assert np.allclose(low @ low.T, s, atol=1e-12) and np.allclose(low, np.tril(low))
    with pytest.raises(ValueError, match="positive definite"):
        linalg.cholesky(jnp.asarray(-s))
    jitted = jax.jit(linalg.cholesky)(jnp.asarray(-s))  # traced: no exception, NaNs instead
    assert not np.isfinite(np.asarray(jitted)).all()


def test_logdet_and_mahalanobis() -> None:
    s = spd(2, 4)
    low = linalg.cholesky(jnp.asarray(s))
    assert float(linalg.logdet_from_chol(low)) == pytest.approx(np.linalg.slogdet(s)[1], abs=1e-12)
    e = draws(2, (7, 4), 1)
    expected = np.einsum("ti,ij,tj->t", e, np.linalg.inv(s), e)
    assert np.allclose(np.asarray(linalg.mahalanobis_sq(jnp.asarray(e), low)), expected, rtol=1e-12)
    batch = jnp.stack([low, 2 * low])
    assert np.allclose(np.asarray(linalg.logdet_from_chol(batch))[1], np.linalg.slogdet(4 * s)[1])


def test_tril_vector_round_trip() -> None:
    d = 4
    low = np.asarray(linalg.cholesky(jnp.asarray(spd(3, d))))
    v = np.asarray(linalg.tril_to_vec(jnp.asarray(low)))
    rows, cols = np.tril_indices(d)
    expected = low[rows, cols].copy()
    expected[rows == cols] = np.log(np.diag(low))
    assert v.shape == (d * (d + 1) // 2,) and np.allclose(v, expected, atol=0)
    back = np.asarray(linalg.vec_to_tril(jnp.asarray(v), d))
    assert np.allclose(back, low, rtol=1e-12, atol=1e-14) and np.allclose(back, np.tril(back))


def test_weakest_direction_and_condition_number() -> None:
    s = spd(4, 6)
    value, vector = linalg.weakest_direction(jnp.asarray(s))
    w, v = np.linalg.eigh(s)
    assert float(value) == pytest.approx(w[0], rel=1e-12)
    assert abs(abs(float(np.asarray(vector) @ v[:, 0])) - 1) < 1e-10
    assert float(linalg.condition_number(jnp.asarray(s))) == pytest.approx(
        np.linalg.cond(s), rel=1e-10
    )
    assert np.isinf(float(linalg.condition_number(jnp.asarray(np.diag([1.0, 0.0, 2.0])))))


def test_linalg_jit_compiles() -> None:
    s = jnp.asarray(spd(5, 3))
    low = jax.jit(linalg.cholesky)(s)
    jax.jit(linalg.logdet_from_chol)(low)
    jax.jit(linalg.mahalanobis_sq)(jnp.ones((4, 3)), low)
    v = jax.jit(linalg.tril_to_vec)(low)
    jax.jit(linalg.vec_to_tril, static_argnums=1)(v, 3)
    jax.jit(linalg.weakest_direction)(s)
    jax.jit(linalg.condition_number)(s)


# --- C2: Student-t pieces (T4, T6, T30) ---------------------------------------------------------


def test_t_and_gauss_logpdf_match_scipy() -> None:  # T4
    d, nu = 5, 4.5
    s = spd(10, d)
    e = draws(10, (12, d), 1)
    low = linalg.cholesky(jnp.asarray(s))
    lp, delta = student_t.logpdf_t(jnp.asarray(e), low, jnp.asarray(nu))
    ref = stats.multivariate_t(loc=np.zeros(d), shape=s, df=nu).logpdf(e)
    assert np.allclose(np.asarray(lp), ref, rtol=1e-12, atol=1e-10)
    expected_delta = np.einsum("ti,ij,tj->t", e, np.linalg.inv(s), e)
    assert np.allclose(np.asarray(delta), expected_delta, rtol=1e-12)
    lg, _ = student_t.logpdf_gauss(jnp.asarray(e), low)
    gauss = stats.multivariate_normal(mean=np.zeros(d), cov=s).logpdf(e)
    assert np.allclose(np.asarray(lg), gauss, rtol=1e-12, atol=1e-10)


def test_shared_scale_density_equals_the_joint_t() -> None:  # T30
    n_f, n_y, nu = 3, 4, 6.0
    s_f, s_e = spd(11, n_f), spd(12, n_y)
    f = draws(11, (9, n_f), 1)
    e = draws(12, (9, n_y), 1)  # e = y - B'x, the asset block's centred rows
    a, delta_f = student_t.logpdf_t(jnp.asarray(f), linalg.cholesky(jnp.asarray(s_f)), nu)
    c, _ = student_t.logpdf_t_conditional(
        jnp.asarray(e), linalg.cholesky(jnp.asarray(s_e)), nu, delta_f, n_f
    )
    shape = np.block([[s_f, np.zeros((n_f, n_y))], [np.zeros((n_y, n_f)), s_e]])
    joint = stats.multivariate_t(loc=np.zeros(n_f + n_y), shape=shape, df=nu).logpdf(
        np.hstack([f, e])
    )
    assert np.allclose(np.asarray(a + c), joint, rtol=0, atol=1e-10)


def test_t_weights() -> None:
    delta = jnp.asarray([0.0, 2.0, 10.0])
    assert np.allclose(np.asarray(student_t.t_weights(delta, 4.0, 3)), [7 / 4, 7 / 6, 7 / 14])


def test_nu_update_stops_at_the_bounds() -> None:
    n, d = 200, 5
    ones = jnp.ones(n)
    # Gaussian-looking weights move nu up by d per step until the upper bound
    assert float(
        student_t.update_nu(ones, ones, jnp.asarray(10.0), d, (2.01, 200.0))
    ) == pytest.approx(15.0, abs=1e-9)
    assert float(student_t.update_nu(ones, ones, jnp.asarray(198.0), d, (2.01, 200.0))) == 200.0
    tiny = jnp.full(n, 1e-6)  # extreme tails push nu to the lower bound
    assert float(student_t.update_nu(ones, tiny, jnp.asarray(3.0), d, (2.01, 200.0))) == 2.01
    gaps = jnp.where(jnp.arange(n) < n // 2, 1.0, 0.0)  # weightless days never count, even NaN ones
    nan_u = jnp.where(gaps > 0, ones, jnp.nan)
    assert float(
        student_t.update_nu(gaps, nan_u, jnp.asarray(10.0), d, (2.01, 200.0))
    ) == pytest.approx(15.0, abs=1e-9)


def test_nu_recovery() -> None:  # T6
    d, nu_true, n = 5, 5.0, 20_000
    k1, k2 = jax.random.split(key_for(13, TEST, 1))
    z = jax.random.normal(k1, (n, d))
    tau = jax.random.gamma(k2, nu_true / 2, (n,)) / (nu_true / 2)
    x = np.asarray(z / jnp.sqrt(tau)[:, None], dtype=np.float64)
    mu, cov, nu = x.mean(axis=0), np.cov(x.T), 10.0
    update = jax.jit(student_t.update_nu, static_argnums=(3, 4))
    for _ in range(300):
        delta = linalg.mahalanobis_sq(jnp.asarray(x - mu), linalg.cholesky(jnp.asarray(cov)))
        u = np.asarray(student_t.t_weights(delta, nu, d))
        mu = (u[:, None] * x).sum(axis=0) / u.sum()
        r = x - mu
        cov = (u[:, None] * r).T @ r / n
        nu = float(update(jnp.ones(n), jnp.asarray(u), jnp.asarray(nu), d, (2.01, 200.0)))
    assert abs(nu - nu_true) < 0.5


def test_student_t_jit_compiles() -> None:
    low = linalg.cholesky(jnp.asarray(spd(14, 3)))
    e = jnp.ones((4, 3))
    jax.jit(student_t.logpdf_t)(e, low, 5.0)
    jax.jit(student_t.logpdf_gauss)(e, low)
    jax.jit(student_t.logpdf_t_conditional, static_argnums=4)(e, low, 5.0, jnp.ones(4), 2)
    jax.jit(student_t.t_weights, static_argnums=2)(jnp.ones(4), 5.0, 3)


# --- C3: HMM recursion (T1, T2, T3, T14, T15) ----------------------------------------------------


def hmm_case(seed: int, n_days: int = 6, k: int = 3) -> tuple[np.ndarray, ...]:
    """Uniform pi, a random positive transition matrix and emissions near -400 nats."""
    raw = np.exp(draws(seed, (k, k), 1))
    trans = raw / raw.sum(axis=1, keepdims=True)
    a = -200.0 + 3.0 * draws(seed, (n_days, k), 2)
    c = -200.0 + 3.0 * draws(seed, (n_days, k), 3)
    return np.full(k, 1.0 / k), trans, a, c


def path_log_probs(pi: np.ndarray, trans: np.ndarray, log_b: np.ndarray) -> tuple[list, np.ndarray]:
    n_days, k = log_b.shape
    paths = list(itertools.product(range(k), repeat=n_days))
    lp = np.array(
        [
            np.log(pi[p[0]]) + log_b[0, p[0]]
            + sum(np.log(trans[p[t - 1], p[t]]) + log_b[t, p[t]] for t in range(1, n_days))
            for p in paths
        ]
    )  # fmt: skip
    return paths, lp


def brute_force(pi, trans, a, c):  # noqa: ANN001, ANN201
    n_days, k = a.shape
    paths, lp = path_log_probs(pi, trans, a + c)
    loglik = logsumexp(lp)
    w = np.exp(lp - loglik)
    gamma, xi = np.zeros((n_days, k)), np.zeros((n_days - 1, k, k))
    for wi, p in zip(w, paths, strict=True):
        for t in range(n_days):
            gamma[t, p[t]] += wi
        for t in range(n_days - 1):
            xi[t, p[t], p[t + 1]] += wi
    entropy = -np.sum(w * np.log(w))
    best = np.array(paths[int(np.argmax(lp))])
    return loglik, gamma, xi, entropy, best


def brute_predicted(pi, trans, log_b, t):  # noqa: ANN001, ANN201
    """P(S_t = k | emissions of days before t) by enumerating the earlier paths."""
    if t == 0:
        return pi
    paths, lp = path_log_probs(pi, trans, log_b[:t])
    joint = np.zeros(len(pi))
    for lpi, p in zip(lp, paths, strict=True):
        joint += np.exp(lpi - lp.max()) * trans[p[-1]]
    return joint / joint.sum()


def run_posterior(pi, trans, a, c) -> hmm.Posterior:  # noqa: ANN001
    return hmm.posterior(*(jnp.asarray(x) for x in (pi, trans, a, c)))


def test_forward_backward_matches_brute_force() -> None:  # T1
    pi, trans, a, c = hmm_case(20)
    post = run_posterior(pi, trans, a, c)
    loglik, gamma, xi, _, _ = brute_force(pi, trans, a, c)
    assert abs(float(post.loglik) - loglik) <= 1e-10 * abs(loglik)
    assert np.allclose(np.asarray(post.gamma), gamma, rtol=0, atol=1e-10)
    assert np.allclose(np.asarray(post.xi), xi, rtol=0, atol=1e-10)
    assert float(np.sum(np.asarray(post.joint_score))) == pytest.approx(
        float(post.loglik), rel=1e-14
    )


def test_normalisation() -> None:  # T2
    pi, trans, a, c = hmm_case(21, n_days=8)
    post = run_posterior(pi, trans, a, c)
    gamma, xi = np.asarray(post.gamma), np.asarray(post.xi)
    assert np.allclose(gamma.sum(axis=1), 1, atol=1e-12) and np.allclose(trans.sum(axis=1), 1)
    assert np.allclose(xi.sum(axis=(1, 2)), 1, atol=1e-12)
    assert np.allclose(xi.sum(axis=2), gamma[:-1], atol=1e-12)
    assert np.allclose(xi.sum(axis=1), gamma[1:], atol=1e-12)
    for probs in (np.asarray(post.filtered), np.asarray(post.predicted)):
        assert np.allclose(probs.sum(axis=1), 1, atol=1e-12)


def test_forward_pass_is_causal() -> None:  # T3
    pi, trans, a, c = hmm_case(22, n_days=8)
    before = run_posterior(pi, trans, a, c)
    a2, c2 = a.copy(), c.copy()
    a2[4:] += draws(22, (4, 3), 9) * 50
    c2[4:] -= 7.0
    after = run_posterior(pi, trans, a2, c2)
    for field in ("joint_score", "cond_score", "filtered", "predicted"):
        assert np.array_equal(
            np.asarray(getattr(before, field))[:4], np.asarray(getattr(after, field))[:4]
        )


def test_conditional_score_matches_brute_force() -> None:  # T14
    pi, trans, a, c = hmm_case(23)
    post = run_posterior(pi, trans, a, c)
    log_b = a + c
    for t in range(a.shape[0]):
        pred = brute_predicted(pi, trans, log_b, t)
        expected = logsumexp(np.log(pred) + log_b[t]) - logsumexp(np.log(pred) + a[t])
        assert float(post.cond_score[t]) == pytest.approx(expected, abs=1e-10)
        assert np.allclose(np.asarray(post.predicted)[t], pred, atol=1e-12)


def test_path_entropy_matches_brute_force() -> None:  # T15
    pi, trans, a, c = hmm_case(24)
    _, _, _, entropy, _ = brute_force(pi, trans, a, c)
    assert float(run_posterior(pi, trans, a, c).entropy) == pytest.approx(entropy, abs=1e-10)


def test_viterbi_finds_the_most_likely_path() -> None:
    pi, trans, a, c = hmm_case(25)
    *_, best = brute_force(pi, trans, a, c)
    path = hmm.viterbi(jnp.asarray(pi), jnp.asarray(trans), jnp.asarray(a + c))
    assert np.array_equal(np.asarray(path), best)


def test_masked_days_leave_the_real_days_unchanged() -> None:
    pi, trans, a, c = hmm_case(26, n_days=7)
    full = run_posterior(pi, trans, a, c)
    padded = run_posterior(
        pi, trans, np.vstack([a, np.zeros((3, 3))]), np.vstack([c, np.zeros((3, 3))])
    )
    assert float(padded.loglik) == pytest.approx(float(full.loglik), rel=1e-14)
    assert np.allclose(np.asarray(padded.gamma)[:7], np.asarray(full.gamma), atol=1e-14)
    assert np.allclose(np.asarray(padded.xi)[:6], np.asarray(full.xi), atol=1e-14)


def test_hmm_jit_compiles() -> None:
    pi, trans, a, c = hmm_case(27)
    jax.jit(hmm.posterior)(*(jnp.asarray(x) for x in (pi, trans, a, c)))
    jax.jit(hmm.viterbi)(jnp.asarray(pi), jnp.asarray(trans), jnp.asarray(a + c))


def underflow_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parameters met on data they were not fitted to. Regime 0 cannot move to regime 2 (an
    exact zero in A), days 0 to 3 make regimes 1 and 2 about 800 nats less likely, and day 4
    is 2,000 nats likelier under regime 2. The scaled normaliser of day 4 underflows to zero,
    yet log L is finite: the path 0, 0, 0, 1, 2, ... has positive probability."""
    pi = np.full(3, 1.0 / 3)
    trans = np.array([[0.9, 0.1, 0.0], [0.05, 0.9, 0.05], [0.1, 0.1, 0.8]])
    log_b = np.zeros((6, 3))
    log_b[:4, 1:] = -800.0
    log_b[4] = [-2000.0, -2000.0, 0.0]
    log_b[5] = [-1.0, -2.0, -0.5]
    return pi, trans, log_b


def test_log_space_smoother_matches_the_scaled_recursion() -> None:
    pi, trans, a, c = hmm_case(28)
    _, gamma, _, _, _ = brute_force(pi, trans, a, c)
    smooth = np.asarray(jax.jit(hmm.log_smoother)(*(jnp.asarray(x) for x in (pi, trans, a + c))))
    assert np.allclose(smooth, gamma, rtol=0, atol=1e-10)
    scaled = np.asarray(run_posterior(pi, trans, a, c).gamma)
    assert np.allclose(smooth, scaled, rtol=0, atol=1e-12)


def test_log_space_smoother_survives_an_underflow() -> None:
    pi, trans, log_b = underflow_case()
    with np.errstate(divide="ignore"):
        paths, lp = path_log_probs(pi, trans, log_b)
    weights = np.exp(lp - logsumexp(lp))
    gamma = np.zeros(log_b.shape)
    for w, p in zip(weights, paths, strict=True):
        gamma[np.arange(len(p)), list(p)] += w
    scaled = run_posterior(pi, trans, log_b, np.zeros_like(log_b))
    assert not np.isfinite(np.asarray(scaled.gamma)).all()  # the case does underflow
    smooth = np.asarray(hmm.log_smoother(*(jnp.asarray(x) for x in (pi, trans, log_b))))
    assert np.allclose(smooth, gamma, rtol=0, atol=1e-12)
    assert np.allclose(smooth.sum(axis=1), 1.0, rtol=0, atol=1e-12)


def test_log_space_smoother_survives_a_backward_overflow() -> None:
    """The failure of the full dry run (replicate 1420): no regime can move into regime 2,
    whose filtered mass underflows to exactly zero on day 0; days 3 to 5 are 400 nats likelier
    under it, so its backward variable grows by e^400 a day and overflows, and 0 x inf = NaN.
    In exact arithmetic the path that stays in regime 2 wins by about 390 nats."""
    pi = np.full(3, 1.0 / 3)
    trans = np.array([[0.9, 0.1, 0.0], [0.1, 0.9, 0.0], [0.03, 0.03, 0.94]])
    log_b = np.array(
        [[0.0, 0.0, -800.0], [0.0, -1.0, -5.0], [-1.0, 0.0, -5.0]] + [[-400.0, -400.0, 0.0]] * 3
    )
    with np.errstate(divide="ignore"):
        paths, lp = path_log_probs(pi, trans, log_b)
    weights = np.exp(lp - logsumexp(lp))
    gamma = np.zeros(log_b.shape)
    for w, p in zip(weights, paths, strict=True):
        gamma[np.arange(len(p)), list(p)] += w
    scaled = run_posterior(pi, trans, log_b, np.zeros_like(log_b))
    assert np.isfinite(np.asarray(scaled.filtered)).all()  # the forward pass is fine
    assert not np.isfinite(np.asarray(scaled.gamma)).all()  # the backward pass is not
    smooth = np.asarray(hmm.log_smoother(*(jnp.asarray(x) for x in (pi, trans, log_b))))
    assert np.allclose(smooth, gamma, rtol=0, atol=1e-12)
    assert np.allclose(smooth[:, 2], 1.0, rtol=0, atol=1e-12)


# --- C4: test statistics (T23, T24) --------------------------------------------------------------


def test_rule_of_thumb_lags_and_terms() -> None:
    assert stats_mod.ewc_terms(415) == 22 and stats_mod.ewc_terms(2000) == 63  # SPEC 7.2, 8.5
    assert stats_mod.nw_lag(400) == 5 and stats_mod.nw_lag(100) == 4


def test_long_run_variances_match_hand_computed_values() -> None:  # T23
    assert stats_mod.newey_west_lrv(np.array([1.0, -1.0, 1.0, -1.0]), 1) == pytest.approx(0.25)
    assert stats_mod.newey_west_lrv(np.array([1.0, -1.0, 1.0, -1.0]), 0) == pytest.approx(1.0)
    assert stats_mod.ewc_lrv(np.array([1.0, 3.0]), 1) == pytest.approx(2.0)
    d = draws(30, (50,))
    x = d - d.mean()
    lam = [
        np.sqrt(2 / 50) * sum(x[t] * np.cos(np.pi * j * (t + 0.5) / 50) for t in range(50))
        for j in range(1, 7)
    ]
    assert stats_mod.ewc_lrv(d, 6) == pytest.approx(np.mean(np.square(lam)), rel=1e-12)


def test_stationary_bootstrap_indices() -> None:  # T23
    n, mean_block, reps = 415, 8, 2000
    idx = stats_mod.stationary_bootstrap_indices(key_for(31, TEST, 1), n, reps, mean_block)
    assert idx.shape == (reps, n) and idx.min() >= 0 and idx.max() < n
    breaks = idx[:, 1:] != (idx[:, :-1] + 1) % n
    expected = (1 / mean_block) * (1 - 1 / n)  # a new block may restart where the old one goes on
    assert abs(breaks.mean() - expected) < 5 * np.sqrt(expected * (1 - expected) / breaks.size)
    lengths = breaks.size / max(breaks.sum(), 1)
    assert abs(lengths - mean_block) < 0.2


def test_equal_score_test_is_assembled_from_its_parts() -> None:  # T23
    a, b = draws(32, (415,), 1) + 0.15, draws(32, (415,), 2)
    test = stats_mod.equal_score_test(a, b, key_for(32, TEST, 3), "auto", 999, "auto", 5)
    d = a - b
    terms = stats_mod.ewc_terms(415)
    t_ewc = d.mean() / np.sqrt(stats_mod.ewc_lrv(d, terms) / 415)
    assert test.n == 415 and test.ewc_terms == 22 and test.nw_lag == stats_mod.nw_lag(415)
    assert test.mean_diff == pytest.approx(d.mean()) and test.ewc_t == pytest.approx(t_ewc)
    assert test.p_ewc == pytest.approx(2 * stats.t.sf(abs(t_ewc), df=terms))
    assert test.p_decision == max(test.p_ewc, test.p_sb)
    assert 1 / 1000 <= test.p_sb <= 1
    top = np.argsort(-np.abs(d))[:5]
    assert test.influence_share == pytest.approx(d[top].sum() / d.sum())
    nw = d.mean() / np.sqrt(stats_mod.newey_west_lrv(d, test.nw_lag) / 415)
    assert test.nw_t == pytest.approx(nw) and test.p_nw == pytest.approx(2 * stats.norm.sf(abs(nw)))


BH_1995 = np.array(
    [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459, 0.3240, 0.4262,
     0.5719, 0.6528, 0.7590, 1.0000]
)  # fmt: skip


def test_holm_and_benjamini_hochberg_worked_examples() -> None:  # T24
    _, bh = stats_mod.benjamini_hochberg(BH_1995, 0.05)
    assert bh.sum() == 4 and bh[:4].all()  # Benjamini and Hochberg (1995): four rejections
    _, holm = stats_mod.holm(BH_1995, 0.05)
    assert holm.sum() == 3 and holm[:3].all()  # Holm stops at 0.0095 > 0.05 / 12
    adj, rej = stats_mod.holm(np.array([0.01, 0.04, 0.03, 0.005]), 0.05)
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02]) and rej.tolist() == [True, False, False, True]


def test_rejection_happens_at_p_equal_to_alpha() -> None:  # T24
    adj, rej = stats_mod.holm(np.array([0.025, 0.05]), 0.05)
    assert np.allclose(adj, [0.05, 0.05]) and rej.all()
    adj, rej = stats_mod.benjamini_hochberg(np.array([0.05, 0.05]), 0.05)
    assert np.allclose(adj, [0.05, 0.05]) and rej.all()


def test_a_day_mask_zeroes_scores_and_trims_the_entropy() -> None:
    pi, trans, a, c = hmm_case(28, n_days=5)
    pad = np.zeros((3, 3))
    keep = jnp.asarray(np.arange(8) < 5)
    padded = hmm.posterior(
        *(jnp.asarray(x) for x in (pi, trans, np.vstack([a, pad]), np.vstack([c, pad]))), keep
    )
    full = run_posterior(pi, trans, a, c)
    assert np.array_equal(np.asarray(padded.joint_score)[5:], np.zeros(3))
    assert np.array_equal(np.asarray(padded.cond_score)[5:], np.zeros(3))
    assert float(padded.loglik) == pytest.approx(float(full.loglik), rel=1e-14)
    assert float(padded.entropy) == pytest.approx(float(full.entropy), abs=1e-12)
