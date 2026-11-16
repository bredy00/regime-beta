"""Exploratory extensions (owner request 2026-11-16, not pre-registered): backtests, network
modulators, volatility propagators, Wasserstein mean reversion, TD methods, health checks."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import draws, uniforms
from scipy import stats

from regime_beta.config import load_config
from regime_beta.core.keys import TEST, key_for
from regime_beta.extensions import backtests, network, propagator, td, wasserstein

DEFAULT_EST = load_config("configs/default.toml").estimation

# --- backtests ---------------------------------------------------------------------------------


def test_coverage_and_independence_by_hand() -> None:
    hits = np.zeros(200, dtype=bool)
    hits[[3, 4, 50, 51, 52, 120]] = True  # 6 hits in 200 days, mostly in clusters
    rate, lr, p = backtests.pof_test(hits, 0.05)
    x, n = 6, 200
    hand = -2 * (
        (n - x) * np.log(0.95) + x * np.log(0.05) - (n - x) * np.log(1 - x / n) - x * np.log(x / n)
    )
    assert (
        rate == pytest.approx(0.03)
        and lr == pytest.approx(hand)
        and p == pytest.approx(stats.chi2.sf(hand, 1))
    )
    lr_ind, p_ind = backtests.independence_test(hits)
    n00, n01, n10, n11 = 190, 3, 3, 3  # transitions of the sequence above
    pi0, pi1, pi = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / 199
    hand_ind = -2 * (
        (n00 + n10) * np.log(1 - pi) + (n01 + n11) * np.log(pi)
        - n00 * np.log(1 - pi0) - n01 * np.log(pi0) - n10 * np.log(1 - pi1) - n11 * np.log(pi1)
    )  # fmt: skip
    assert lr_ind == pytest.approx(hand_ind) and p_ind < 0.01
    assert backtests.independence_test(np.zeros(50, dtype=bool)) == (0.0, 1.0)


def test_the_joint_tests_catch_clustered_hits() -> None:
    iid = uniforms(300, (1000,), 1) < 0.05
    clustered = np.repeat(uniforms(300, (100,), 2) < 0.05, 10)  # same rate, in runs of ten
    assert backtests.dq_test(iid, 0.05)[1] > 0.01 and backtests.dq_test(clustered, 0.05)[1] < 1e-6
    assert backtests.conditional_coverage(clustered, 0.05)[1] < 1e-6


def test_the_expected_shortfall_violations() -> None:
    good = uniforms(301, (2000,), 1)
    assert abs(backtests.es_violation_test(good, 0.05)[0]) < 3
    fat = np.where(good < 0.05, good**2, good)  # tail draws pushed deeper into the tail
    assert backtests.es_violation_test(fat, 0.05)[1] < 1e-6


def test_the_battery_holds_its_size_under_a_correct_forecaster() -> None:
    u = uniforms(302, (2000, 500), 1)
    rates = {name: np.mean([test(row) <= 0.05 for row in u]) for name, test in {
        "pof": lambda r: backtests.pof_test(r < 0.05, 0.05)[2],
        "cc": lambda r: backtests.conditional_coverage(r < 0.05, 0.05)[1],
        "dq": lambda r: backtests.dq_test(r < 0.05, 0.05)[1],
        "es": lambda r: backtests.es_violation_test(r, 0.05)[1],
    }.items()}  # fmt: skip
    assert all(0.02 <= v <= 0.08 for v in rates.values()), rates


def test_the_table_and_the_hedge_backtest() -> None:
    pit = np.array(uniforms(303, (300, 2), 1))  # a writable copy
    pit[:100] = np.nan  # not a test day
    table = backtests.backtest_table({"x": pit}, ("a", "b"))
    assert len(table) == 2 * 2 * 2 and (table["n"] == 200).all()
    T = 600
    f = draws(304, (T,), 1)
    beta = 1.0 + 0.3 * np.sin(np.arange(T) / 50)[:, None] * np.array([1.0, -1.0])
    y = beta * f[:, None] + 0.5 * draws(304, (T, 2), 2)
    noisy = beta + 0.4 * draws(304, (T, 2), 3)
    days = np.arange(T) >= 100
    out = backtests.hedge_backtest(
        y, f, {"true": beta, "noisy": noisy}, days, "noisy", key_for(1, TEST, 9)
    )
    row = out[out["ticker"] == "0"].iloc[0]
    assert row["mse_ratio"] < 1 and row["p_decision"] < 0.01 and row["n"] == 500


# --- network modulators ------------------------------------------------------------------------


def equicorrelated(n: int, rho: float) -> np.ndarray:
    return (1 - rho) * np.eye(n) + rho * np.ones((n, n))


def test_network_metrics_match_closed_forms() -> None:
    n, rho = 6, 0.4
    cov = (
        np.diag([1.0, 2.0, 0.5, 1.5, 1.0, 3.0]) ** 0.5
        @ equicorrelated(n, rho)
        @ np.diag([1.0, 2.0, 0.5, 1.5, 1.0, 3.0]) ** 0.5
    )
    assert float(network.absorption_ratio(cov)) == pytest.approx((1 + (n - 1) * rho) / n)
    off = (n - 1) * rho**2
    assert float(network.total_connectedness(cov)) == pytest.approx(100 * off / (1 + off))
    assert float(network.average_correlation(cov)) == pytest.approx(rho)
    precision = np.linalg.inv(cov)
    hand = -precision / np.sqrt(np.outer(np.diag(precision), np.diag(precision)))
    np.fill_diagonal(hand, 1.0)
    assert np.allclose(np.asarray(network.partial_correlation(cov)), hand, rtol=1e-10)
    central = np.asarray(network.eigen_centrality(cov))
    assert np.allclose(central, 1 / n) and float(network.total_connectedness(np.eye(n))) == 0.0


def test_regime_networks_have_delta_method_errors() -> None:
    from helpers import random_params, simulated

    from regime_beta.core.keys import INIT
    from regime_beta.inference import em
    from regime_beta.model.spec import ModelSpec

    spec = ModelSpec(K=2, N=4, F=2)
    f, y, _ = simulated(spec, 800, 310)
    from helpers import panel_of

    panel = panel_of(f, y)._replace(tickers=("a", "b", "c", "d"))
    fit = em.fit(
        panel,
        spec,
        DEFAULT_EST,
        key_for(1, INIT, 2, 0, 0),
        warm_start=random_params(spec, seed=310),
    )
    table = network.network_table(fit, panel, None)
    assert {"absorption_total", "connectedness_idio", "centrality_total"} <= set(table["quantity"])
    top = table[(table["quantity"] == "absorption_total")].set_index("regime")["estimate"]
    contrast = table[(table["quantity"] == "absorption_total_contrast")]["estimate"].iloc[0]
    assert contrast == pytest.approx(top[1] - top[0], rel=1e-12)
    assert np.isfinite(table["se_obs"]).all() and np.isfinite(table["se_rob"]).all()


# --- volatility propagators and Wasserstein mean reversion -----------------------------------

TWO_STATE = np.array([[0.97, 0.03], [0.06, 0.94]])  # lambda_2 = 1 - 0.03 - 0.06 = 0.91


def test_the_propagator_and_its_spectrum() -> None:
    spec = propagator.spectral(TWO_STATE)
    assert spec["lambda2"] == pytest.approx(0.91) and spec["half_life"] == pytest.approx(
        np.log(0.5) / np.log(0.91)
    )
    p = np.array([2 / 3, 1 / 3])  # stationary
    assert np.allclose(propagator.propagate(np.array([1.0, 0.0]), TWO_STATE, 400), p)
    m, v = np.array([0.05, -0.1]), np.array([0.5, 3.0])
    irf = propagator.impulse_responses(TWO_STATE, m, v, (1, 10))
    assert irf.shape == (2, 2) and abs(irf[0, 1]) < abs(irf[0, 0])
    x = np.array([[0.2, 0.8]])
    one = propagator.cumulative_forecast(x, TWO_STATE, m, v, 1)
    assert one[0] == pytest.approx(propagator.daily_variance(x @ TWO_STATE, m, v)[0])


def test_mincer_zarnowitz_recognises_calibration() -> None:
    forecast = 1.0 + uniforms(320, (400,), 1)
    noise = 0.3 * draws(320, (400,), 2)
    good = propagator.mincer_zarnowitz(forecast + noise, forecast)
    assert abs(good["slope"] - 1) < 0.15 and good["p_joint"] > 0.01
    bad = propagator.mincer_zarnowitz(2 * forecast + noise, forecast)
    assert bad["slope"] > 1.7 and bad["p_joint"] < 1e-4


def test_wasserstein_distances_by_closed_form() -> None:
    for df in (np.inf, 5.0, 2.5):  # normal, moderate and heavy tails
        loc, scale, dfs = np.array([0.0, 2.0]), np.array([1.0, 1.0]), np.array([df, df])
        w1 = wasserstein.wasserstein_1(np.array([1.0, 0.0]), np.array([0.0, 1.0]), loc, scale, dfs)
        assert w1 == pytest.approx(2.0, rel=1e-4), df  # a pure location shift
    same = wasserstein.wasserstein_1(np.array([0.3, 0.7]), np.array([0.3, 0.7]), loc, scale, dfs)
    assert same == pytest.approx(0.0, abs=1e-12)
    a = draws(321, (5000,), 1)
    assert wasserstein.empirical_w1(a, a + 0.7) == pytest.approx(0.7, rel=1e-2)


def test_the_reversion_half_life_equals_the_spectral_one_for_two_regimes() -> None:
    comps = (np.array([0.05, -0.1]), np.array([0.7, 1.8]), np.array([6.0, 4.0]))
    horizons = (1, 2, 4, 8, 16, 32, 64)
    curve = wasserstein.reversion_curve(np.array([0.0, 1.0]), TWO_STATE, comps, horizons)
    assert np.all(np.diff(curve) < 0)
    half = wasserstein.curve_half_life(horizons, curve)
    assert half == pytest.approx(propagator.spectral(TWO_STATE)["half_life"], rel=1e-6)
    phi = 0.9
    e = draws(322, (20000,), 1)
    series = np.zeros(20000)
    for t in range(1, 20000):
        series[t] = phi * series[t - 1] + e[t]
    assert wasserstein.ar1(series)[0] == pytest.approx(phi, abs=0.01)


# --- temporal-difference methods -----------------------------------------------------------


def markov_rewards(
    T: int, seed: int, scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A fully observed two-state chain: one-hot features and rewards with E[r | s] = v[s]."""
    u = uniforms(seed, (T,), 1)
    s = np.zeros(T, dtype=np.int64)
    for t in range(1, T):
        s[t] = s[t - 1] if u[t] < TWO_STATE[s[t - 1], s[t - 1]] else 1 - s[t - 1]
    v = np.array([0.5, 3.0])
    r = scale * v[s] * (1 + 0.5 * draws(seed, (T,), 2))
    return np.eye(2)[s], r, v


def test_model_weights_are_the_discounted_series() -> None:
    v = np.array([0.5, 3.0])
    series = sum(0.95 ** (j - 1) * np.linalg.matrix_power(TWO_STATE, j) @ v for j in range(1, 2000))
    assert np.allclose(td.model_weights(TWO_STATE, v, 0.95), series, rtol=1e-10)


def test_td_learns_the_model_value() -> None:
    x, r, v = markov_rewards(60000, 330)
    w_model = td.model_weights(TWO_STATE, v, 0.9)
    for lam in (0.0, 0.8):
        assert np.allclose(td.lstd(x, r, 0.9, lam), w_model, rtol=0.03), lam
    assert np.allclose(td.td_lambda(x[:20000], r[:20000], 0.9, 0.5), w_model, rtol=0.08)


def test_the_td_check_flags_a_wrong_variance_level() -> None:
    x, r, v = markov_rewards(20000, 331)
    key = key_for(1, TEST, 33)
    right = td.td_check(x, r, TWO_STATE, v, 0.9, key, 199)
    wrong = td.td_check(x, r, TWO_STATE, 2.0 * v, 0.9, key, 199)
    assert right["p_value"] > 0.01 and wrong["p_value"] < 1e-3
    assert np.allclose(right["ratio"], 1.0, atol=0.06)
