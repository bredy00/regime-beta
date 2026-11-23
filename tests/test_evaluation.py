"""Evaluation: forecasters and rolling origins (T28, T35, T49), comparisons, beta paths, RQ1
statistics (T47, T50), diagnostics (T46, T48) and calibration (T41)."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from helpers import draws, random_params, realistic_design, spd, uniforms
from scipy import stats

from regime_beta.config import CompositionEvent, Episode, load_config
from regime_beta.core import stats as stats_mod
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import INIT, SOURCE, TEST, key_for
from regime_beta.evaluation import betas, calibration, diagnostics, forecast
from regime_beta.experiment.schemas import CSV_COLUMNS, validate_frame
from regime_beta.inference import bootstrap as inference_boot
from regime_beta.inference import em, information
from regime_beta.inference.em import Certificate
from regime_beta.model import likelihood, moments, simulate
from regime_beta.model.params import to_unconstrained
from regime_beta.model.spec import ModelSpec

# --- V1: rolling origins and the rolling OLS forecaster (T35) -------------------------------


def test_rolling_origins_cover_the_test_days() -> None:
    assert forecast.rolling_origins(100, 300, 63) == [
        (100, 163),
        (163, 226),
        (226, 289),
        (289, 300),
    ]
    assert forecast.rolling_origins(100, 163, 63) == [(100, 163)]


def hand_intensity(E: np.ndarray) -> float:
    """Schafer and Strimmer (2005), target D, written out term by term."""
    n, p = E.shape
    x = (E - E.mean(axis=0)) / E.std(axis=0, ddof=1)
    num = den = 0.0
    for i in range(p):
        for j in range(p):
            if i == j:
                continue
            w = x[:, i] * x[:, j]
            r = n / (n - 1) * w.mean()
            num += n / (n - 1) ** 3 * np.sum((w - w.mean()) ** 2)
            den += r**2
    return min(1.0, max(0.0, num / den))


def test_shrinkage_intensity_matches_the_hand_formula() -> None:  # T35
    E = np.array(
        [[0.3, -1.2, 0.5], [1.1, 0.4, -0.2], [-0.7, 0.9, 1.4], [0.2, -0.3, -0.9],
         [-1.5, 1.0, 0.6], [0.8, -0.6, 0.1], [0.4, 0.2, -1.1], [-0.9, -0.5, 0.7]]
    )  # fmt: skip
    R, intensity = forecast.shrink_correlation(E)
    assert 0.0 <= intensity <= 1.0
    assert intensity == pytest.approx(hand_intensity(E), rel=1e-12)
    sample = np.corrcoef(E, rowvar=False)
    off = ~np.eye(3, dtype=bool)
    assert np.allclose(R[off], (1 - intensity) * sample[off], rtol=1e-12)
    assert np.allclose(np.diag(R), 1.0)


def test_rolling_ols_density_follows_the_formula() -> None:  # T35
    W, N, F = 40, 3, 2
    X = draws(170, (W, F), 1)
    Y = 0.1 + X @ np.array([[1.0, 0.5, -0.3], [0.2, 0.1, 0.4]]) + draws(170, (W, N), 2)
    x_t, y_t = np.array([0.3, -0.8]), np.array([0.5, -0.2, 0.9])
    Z = np.hstack([np.ones((W, 1)), X])
    B = np.linalg.lstsq(Z, Y, rcond=None)[0]
    E = Y - Z @ B
    z_t = np.concatenate([[1.0], x_t])
    h = z_t @ np.linalg.inv(Z.T @ Z) @ z_t
    sd = np.sqrt(np.diag(E.T @ E) / (W - F - 1))
    R, _ = forecast.shrink_correlation(E)
    sigma = (1 + h) * R * np.outer(sd, sd)
    gauss = stats.multivariate_normal(B.T @ z_t, sigma).logpdf(y_t)
    assert forecast.ols_predictive(Y, X, x_t, y_t, None) == pytest.approx(gauss, rel=1e-12)
    nu = 6.5
    student = stats.multivariate_t(B.T @ z_t, sigma * (nu - 2) / nu, df=nu).logpdf(y_t)
    assert forecast.ols_predictive(Y, X, x_t, y_t, nu) == pytest.approx(student, rel=1e-12)


def test_rolling_ols_density_tends_to_the_plug_in_density() -> None:  # T35
    N, F = 3, 2
    B = np.array([[0.1, -0.1, 0.0], [1.0, 0.5, -0.3], [0.2, 0.1, 0.4]])
    cov = spd(171, N, 1, scale=0.5)
    chol = np.linalg.cholesky(cov)
    x_t, y_t = np.array([0.3, -0.8]), np.array([0.5, -0.2, 0.9])
    z_t = np.concatenate([[1.0], x_t])
    plug_in = stats.multivariate_normal(B.T @ z_t, cov).logpdf(y_t)
    # One window's estimates of B and Sigma move the log density by about 4 / sqrt(W) nats
    # (sampling sd, measured): 0.03 at W = 20,000, 0.004 at W = 1,000,000; 0.02 is 5 sd there.
    W = 1_000_000
    X = draws(171, (W, F), 2, W)
    Y = np.hstack([np.ones((W, 1)), X]) @ B + draws(171, (W, N), 3, W) @ chol.T
    assert abs(forecast.ols_predictive(Y, X, x_t, y_t, None) - plug_in) < 0.02


def split_panel(f: object, y: object, n_train: int) -> PanelArrays:
    days = np.asarray(f).shape[0]
    return PanelArrays(
        np.arange(days).astype("datetime64[D]"), np.asarray(f), np.asarray(y),
        np.arange(days) >= n_train, ("f0", "f1"), ("a", "b", "c"),
    )  # fmt: skip


def rolling_cfg(every: int = 40, restarts: int = 1) -> object:
    smoke = load_config("configs/smoke.toml")
    evaluation = replace(smoke.evaluation, refit_every=every, rolling_restarts=restarts)
    return replace(smoke, evaluation=evaluation)


def test_rolling_scores_are_causal() -> None:  # T28
    spec = ModelSpec(K=2, N=3, F=2)
    truth = random_params(spec, seed=180)
    f, y, _ = simulate.simulate(truth, spec, 360, key_for(180, TEST, 1))
    panel = split_panel(f, y, 240)
    cfg = rolling_cfg()
    train = em.fit(panel, spec, cfg.estimation, key_for(1, INIT, 2, 0, 1), n_days=240)
    scores = forecast.rolling_hmm("hmm_rolling", cfg, panel, train).conditional_scores(panel)
    assert np.isnan(scores[:240]).all() and np.isfinite(scores[240:]).all()
    later = split_panel(f, y.at[301:].add(3.0), 240)  # data after day t0 = 300 change
    again = forecast.rolling_hmm("hmm_rolling", cfg, later, train).conditional_scores(later)
    assert np.array_equal(again[:301], scores[:301], equal_nan=True)
    assert not np.array_equal(again[301:], scores[301:])


def fake_origin_fits(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """em.fit stand-in: origin 1 all degenerate, origin 2 uncertified, later ones certified."""
    calls: list[int] = []

    def fake(panel, spec, est, key, sigma0=None, warm_start=None, previous=None, n_days=None,
             restarts=0):  # noqa: ANN001, ANN202  # fmt: skip
        calls.append(n_days)
        j = len(calls)
        cert = Certificate(1e-12, 1.0, 2.0, 2.0, 1, 0.0, {}, j != 2, "" if j != 2 else "gradient")
        moved = warm_start._replace(B=warm_start.B + 0.01 * j)
        return em.FitResult(spec, moved, 0.0, 0.0, None, None, cert, {"all_degenerate": j == 1})

    monkeypatch.setattr(em, "fit", fake)
    return calls


def test_degenerate_origins_keep_and_uncertified_origins_are_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # T28
    spec = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulate.simulate(random_params(spec, seed=181), spec, 360, key_for(181, TEST, 1))
    panel = split_panel(f, y, 240)
    train = em.fit_result(random_params(spec, seed=181), f, y, jnp.ones(360), spec, None, {})
    calls = fake_origin_fits(monkeypatch)
    fc = forecast.rolling_hmm("hmm_rolling", rolling_cfg(), panel, train)
    assert calls == [280, 320]  # one refit per origin after the first, on the earlier days
    assert [b[0] for b in fc.blocks] == [240, 280, 320]
    assert np.array_equal(np.asarray(fc.blocks[1][2].B), np.asarray(train.params.B))
    assert fc.origins[1]["kept_previous"] and not fc.origins[2]["kept_previous"]
    assert fc.origins[2]["certified"] is False and fc.origins[2]["reason"] == "gradient"
    assert np.allclose(np.asarray(fc.blocks[2][2].B), np.asarray(train.params.B) + 0.02)


def test_masked_prefixes_equal_truncated_arrays() -> None:  # T28
    spec = ModelSpec(K=2, N=3, F=2, scale_link="shared")
    params = random_params(spec, seed=182)
    f, y, _ = simulate.simulate(params, spec, 300, key_for(182, TEST, 1))
    mask = jnp.asarray(np.arange(300) < 250, dtype=jnp.float64)
    masked = likelihood.posterior(params, f, y, spec, mask)
    alone = likelihood.posterior(params, f[:250], y[:250], spec)
    assert float(masked.loglik) == pytest.approx(float(alone.loglik), rel=1e-12)
    for name, rows in (("gamma", 250), ("xi", 249), ("joint_score", 250), ("cond_score", 250)):
        a, b = np.asarray(getattr(masked, name))[:rows], np.asarray(getattr(alone, name))
        assert np.allclose(a, b, rtol=1e-12, atol=1e-14), name


def test_a_train_fit_ignores_the_test_days() -> None:  # T28
    spec = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulate.simulate(random_params(spec, seed=183), spec, 300, key_for(183, TEST, 1))
    est = rolling_cfg().estimation
    key = key_for(1, INIT, 2, 0, 1)
    base = em.fit(split_panel(f, y, 220), spec, est, key, n_days=220)
    for poison_f, poison_y in ((draws(184, (80, 2), 1), draws(184, (80, 3), 2)), (np.inf, np.inf)):
        bad = split_panel(f.at[220:].set(poison_f), y.at[220:].set(poison_y), 220)
        again = em.fit(bad, spec, est, key, n_days=220)
        eta_a = np.asarray(to_unconstrained(base.params, spec))
        eta_b = np.asarray(to_unconstrained(again.params, spec))
        assert np.array_equal(eta_a, eta_b)


def test_without_a_regime_model_only_the_benchmarks_remain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # T49
    spec2 = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulate.simulate(random_params(spec2, seed=185), spec2, 360, key_for(185, TEST, 1))
    panel = split_panel(f, y, 240)
    fits = {
        m: em.fit_result(random_params(s, seed=185), f, y, jnp.ones(360), s, None, {})
        for m, s in (("k2_independent", spec2), ("k1_independent", ModelSpec(K=1, N=3, F=2)))
    }
    fake_origin_fits(monkeypatch)
    cfg = rolling_cfg()
    names = [fc.name for fc in forecast.build_forecasters(cfg, panel, fits, None)]
    assert names == ["ols60_gauss", "ols60_t"]
    labelled = forecast.build_forecasters(cfg, panel, fits, "k2_independent", exploratory=True)
    assert [fc.name for fc in labelled][:3] == ["hmm_frozen", "hmm_rolling", "static_rolling"]
    assert all(fc.exploratory for fc in labelled[:3]) and not labelled[3].exploratory


# --- V2: forecast comparisons ----------------------------------------------------------------


def test_compare_runs_the_score_tests_with_holm_and_episodes() -> None:
    cfg = load_config("configs/default.toml")
    dates = pd.bdate_range("2025-01-02", periods=300)
    names = ["hmm_rolling", "ols126_t", "static_rolling", "hmm_frozen"]
    base = draws(190, (300,), 1)
    cs = {n: base + 0.05 * i + 0.3 * draws(190, (300,), 2 + i) for i, n in enumerate(names)}
    scores = pd.concat(
        [pd.DataFrame({"date": dates, "forecaster": n, "CS": v}) for n, v in cs.items()]
    )
    pairs = [*forecast.primary_pairs(126), ("hmm_frozen", "ols126_t")]
    table = forecast.compare(scores, pairs, cfg)
    assert list(table["family"]) == ["primary", "primary", "secondary"]
    ev = cfg.evaluation
    for i, (a, b) in enumerate(pairs):
        direct = stats_mod.equal_score_test(
            cs[a], cs[b], key_for(cfg.estimation.seed, TEST, i), ev.ewc_terms, ev.sb_resamples,
            ev.sb_mean_block, ev.influence_days,
        )  # fmt: skip
        assert table.loc[i, "p_decision"] == direct.p_decision and table.loc[i, "n"] == 300
    adjusted, _ = stats_mod.holm(table["p_decision"].to_numpy()[:2], 0.05)
    assert np.allclose(table["p_adjusted"].to_numpy()[:2], adjusted)
    assert np.isnan(table.loc[2, "p_adjusted"])
    tariff = (dates >= "2025-02-20") & (dates <= "2025-04-08")
    kept = stats_mod.equal_score_test(
        cs["hmm_rolling"][~tariff], cs["ols126_t"][~tariff], key_for(cfg.estimation.seed, TEST, 0),
        ev.ewc_terms, ev.sb_resamples, ev.sb_mean_block, ev.influence_days,
    )  # fmt: skip
    assert table.loc[0, "p_decision_ex_episodes"] == kept.p_decision
    assert not validate_frame(table, CSV_COLUMNS["oos/tests.csv"])


# --- V3: beta paths, rolling loading, path comparison ----------------------------------------


def test_beta_paths_and_the_rolling_loading() -> None:
    spec = ModelSpec(K=2, N=3, F=2)
    params = random_params(spec, seed=195)
    f, y, _ = simulate.simulate(params, spec, 200, key_for(195, TEST, 1))
    panel = split_panel(f, y, 150)
    fit = em.fit_result(params, f, y, jnp.ones(200), spec, None, {"n_days": 200})
    paths = betas.beta_paths(fit, panel)
    assert len(paths) == 200 * 3
    capm = np.asarray(moments.capm_beta(params, spec))
    row = paths[(paths["ticker"] == "b")].iloc[37]
    gamma = np.asarray(fit.posterior.gamma)[37]
    assert row["capm_smoothed"] == pytest.approx(gamma @ capm[:, 1], rel=1e-12)
    pred = np.asarray(fit.posterior.predicted)[37]
    assert row["loading_predicted"] == pytest.approx(
        pred @ np.asarray(params.B[:, 1, 1]), rel=1e-12
    )
    rolling = betas.rolling_ols_loading(panel, 50)
    assert np.isnan(rolling[:49]).all() and np.isfinite(rolling[49:]).all()
    z = np.hstack([np.ones((50, 1)), np.asarray(f)[71:121]])
    direct = np.linalg.lstsq(z, np.asarray(y)[71:121], rcond=None)[0][1]
    assert np.allclose(rolling[120], direct, rtol=1e-10)


def test_path_comparison_finds_the_lag() -> None:
    regime = np.cumsum(draws(196, (400,), 1))
    rolling = np.concatenate([np.full(5, regime[0]), regime[:-5]])  # trails by five days
    result = betas.path_comparison(regime, rolling)
    assert result["lag"] == 5.0 and result["lag_correlation"] == pytest.approx(1.0)
    assert result["mean_abs_diff"] == pytest.approx(np.mean(np.abs(regime - rolling)))
    assert betas.path_comparison(rolling, regime)["lag"] == -5.0


# --- V4: the RQ1 table and the sensitivity to K (T47, T50) -----------------------------------

RQ1_TICKERS = ("XLU", "XLP", "XLV", "XLK")
RQ1_PRIMARY = ("XLU", "XLP", "XLV")


def fake_estimates(K: int, seed: int) -> pd.DataFrame:
    spec = ModelSpec(K=K, N=4, F=2)
    labels = moments.quantity_table(spec, ("Mkt-RF", "SMB"), RQ1_TICKERS)
    values = np.asarray(moments.quantity_values(random_params(spec, seed=seed), spec))
    frame = pd.DataFrame(
        {
            "quantity": [q.quantity for q in labels], "regime": [q.regime for q in labels],
            "ticker": [q.ticker for q in labels], "factor": [q.factor for q in labels],
            "estimate": values, "se_obs": 0.05 + 0.01 * np.arange(len(labels)) % 0.03,
        }
    )  # fmt: skip
    frame["se_rob"] = frame["se_obs"] * 1.05
    return frame


def test_the_rq1_table_adjusts_each_family_its_own_way() -> None:
    est = fake_estimates(2, 197)
    draws_ = est["estimate"].to_numpy() + est["se_obs"].to_numpy() * draws(197, (1999, len(est)), 1)
    decisions = betas.rq1_decisions(est, draws_, 63, RQ1_PRIMARY, 0.10, 0.05)
    table = betas.rq1_table(decisions, RQ1_PRIMARY, 0.05, 0.10)
    assert not validate_frame(table, CSV_COLUMNS["{model}/rq1.csv"])
    counts = table["family"].value_counts().to_dict()
    assert counts == {"primary": 3, "level": 3, "dispersion": 1, "secondary": 8}
    for family, adjust, level in (
        ("primary", stats_mod.holm, 0.05),
        ("secondary", stats_mod.benjamini_hochberg, 0.10),
    ):
        rows = table[table["family"] == family]
        assert np.allclose(rows["p_adjusted"], adjust(rows["p_dec"].to_numpy(), level)[0])
        assert np.allclose(rows["p_equiv_adjusted"], adjust(rows["p_equiv"].to_numpy(), level)[0])
        expected = [
            inference_boot.classify(a, b, level)
            for a, b in zip(rows["p_adjusted"], rows["p_equiv_adjusted"], strict=True)
        ]
        assert list(rows["classification"]) == expected
    level_rows = table[table["family"] == "level"]
    assert (level_rows["alternative"] == "less").all() and (level_rows["null"] == 1.0).all()
    assert level_rows["p_equiv"].isna().all()
    top = est[(est["quantity"] == "beta_capm") & (est["regime"] == 1) & (est["ticker"] == "XLU")]
    assert level_rows.iloc[0]["estimate"] == float(top["estimate"].iloc[0])
    dispersion = table[table["family"] == "dispersion"].iloc[0]
    assert dispersion["p_adjusted"] == dispersion["p_dec"] and np.isnan(dispersion["p_equiv"])


def test_k_sensitivity_repeats_certified_fits_without_p_values() -> None:  # T50
    def fake(K: int, link: str, certified: bool) -> em.FitResult:
        spec = ModelSpec(K=K, N=4, F=2, scale_link=link)
        cert = Certificate(1e-12, 1.0, 2.0, 2.0, 1, 0.0, {}, certified, "")
        return em.FitResult(spec, random_params(spec, seed=K), 0.0, 0.0, None, None, cert, {})

    fits = {"k1_shared": fake(1, "shared", True), "k2_shared": fake(2, "shared", True),
            "k3_shared": fake(3, "shared", True), "k4_shared": fake(4, "shared", False),
            "k2_independent": fake(2, "independent", True)}  # fmt: skip
    estimates = {m: fake_estimates(f.spec.K, 198) for m, f in fits.items()}
    eligible = {"k2_shared": True, "k3_shared": False}
    table = betas.k_sensitivity(
        fits,
        estimates,
        eligible,
        "k2_shared",
        "k3_shared",
        RQ1_PRIMARY,
        {"k2_shared": 63, "k3_shared": 63},
    )
    assert not validate_frame(table, CSV_COLUMNS["k_sensitivity.csv"])
    assert sorted(table["model"].unique()) == ["k2_shared", "k3_shared"]
    k3 = table[table["model"] == "k3_shared"]
    assert k3["analysis"].all() and not k3["selected"].any() and not k3["eligible"].any()
    assert table[table["model"] == "k2_shared"]["selected"].all()
    disp = estimates["k3_shared"]
    row = disp[disp["quantity"] == "log_dispersion"]
    got = k3[k3["quantity"] == "log_dispersion"].iloc[0]
    assert got["estimate"] == float(row["estimate"].iloc[0]) and got["se_rob"] == float(
        row["se_rob"].iloc[0]
    )
    assert not {"p_dec", "p_boot", "p_rob", "rejected"} & set(table.columns)


@pytest.mark.slow
def test_the_log_dispersion_se_matches_its_monte_carlo_sd() -> None:  # T47 (slow)
    spec = ModelSpec(K=2, N=6, F=2)
    truth = random_params(spec, seed=199)
    est = load_config("configs/default.toml").estimation
    estimates, ses = [], []
    for r in range(100):
        f, y, _ = simulate.simulate(truth, spec, 2000, key_for(199, TEST, r))
        panel = split_panel(f, y, 2000)
        fit = em.fit(panel, spec, est, key_for(1, INIT, 2, 0, 0), warm_start=truth)
        info = information.observed_information(fit, panel, None)
        params = information.params_of(fit)

        def log_d(e: jnp.ndarray, params: object = params) -> jnp.ndarray:
            return betas.log_dispersion_ratio(moments.capm_beta(params(e), spec), 1, 0)

        value, se, _ = information.delta_method(log_d, info)
        estimates.append(float(value))
        ses.append(float(se))
    ratio = np.median(ses) / np.std(estimates, ddof=1)
    print(
        f"T47: median se_obs {np.median(ses):.4f}, "
        f"MC sd {np.std(estimates, ddof=1):.4f}, ratio {ratio:.3f}"
    )
    assert abs(ratio - 1) <= 0.15


# --- V5: diagnostics, episodes, regime source, composition breaks (T46, T48) ------------------


def hand_break_test(X: np.ndarray, y: np.ndarray, block: np.ndarray, cols: slice) -> tuple:
    """SPEC 8.9 written out with explicit inverses: weights from an unweighted first fit,
    HC3 errors, Wald F of the shift coefficients."""
    b0 = np.linalg.inv(X.T @ X) @ X.T @ y
    r0 = y - X @ b0
    var = np.array([np.mean(r0[block == b] ** 2) for b in range(block.max() + 1)])
    sw = np.sqrt(1.0 / var[block])
    Xw, yw = X * sw[:, None], y * sw
    inv = np.linalg.inv(Xw.T @ Xw)
    beta = inv @ Xw.T @ yw
    e = yw - Xw @ beta
    h = np.array([Xw[t] @ inv @ Xw[t] for t in range(len(y))])
    meat = sum(np.outer(Xw[t], Xw[t]) * e[t] ** 2 / (1 - h[t]) ** 2 for t in range(len(y)))
    cov = inv @ meat @ inv
    b, v = beta[cols], cov[cols, cols]
    q = b.size
    wald = float(b @ np.linalg.inv(v) @ b) / q
    return wald, float(stats.f.sf(wald, q, len(y) - X.shape[1])), beta


def direct_wald(X: np.ndarray, y: np.ndarray, w: np.ndarray, cols: slice) -> tuple:
    """Weighted HC3 Wald F with given weights, by explicit inverses (placebo days, A2)."""
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    inv = np.linalg.inv(Xw.T @ Xw)
    beta = inv @ Xw.T @ yw
    e = yw - Xw @ beta
    h = np.einsum("ti,ij,tj->t", Xw, inv, Xw)
    s = Xw * (e / (1.0 - h))[:, None]
    cov = inv @ (s.T @ s) @ inv
    b, v = beta[cols], cov[cols, cols]
    wald = float(b @ np.linalg.inv(v) @ b) / b.size
    return wald, float(stats.f.sf(wald, b.size, len(y) - X.shape[1]))


def test_a_small_pooled_block_joins_the_largest_block() -> None:  # T48 (A2)
    path = np.repeat([0, 1, 2, 3], [500, 80, 10, 5])  # the pooled block would have 15 days
    assert np.array_equal(diagnostics._blocks(path), np.repeat([0, 1, 0, 0], [500, 80, 10, 5]))
    path = np.repeat([0, 1, 2, 3], [500, 80, 20, 15])  # 35 days: the pooled block stays
    assert np.array_equal(diagnostics._blocks(path), np.repeat([1, 2, 0, 0], [500, 80, 20, 15]))


def test_an_unidentified_event_is_listed_not_fitted() -> None:  # T48 (A2)
    T = 700
    f = draws(202, (T, 2), 1)
    y = np.stack([0.1 + f @ np.array([1.0, 0.3]) + draws(202, (T,), 2 + i) for i in range(2)], 1)
    path = np.where(np.arange(T) < 350, 0, 1)  # no regime on both sides of day 350
    dates = np.datetime64("2018-01-01") + np.arange(T)
    panel = PanelArrays(dates, f, y, np.zeros(T, bool), ("Mkt-RF", "SMB"), ("a", "b"))
    events = (
        CompositionEvent("switch", dates[350].astype(object), ("a",)),
        CompositionEvent("later", dates[400].astype(object), ("b",)),  # regime 1 straddles it
    )
    table = diagnostics.composition_breaks(panel, events, path)
    assert not validate_frame(table, CSV_COLUMNS["composition_breaks.csv"])
    switch = table[table["event"] == "switch"].iloc[0]
    assert not switch["identified"] and np.isnan(switch["wald_f"]) and np.isnan(switch["p_value"])
    assert switch["events_in_regression"] == 0
    later = table[table["event"] == "later"].iloc[0]
    assert later["identified"] and np.isfinite(later["p_value"])
    assert later["events_in_regression"] == 1
    assert (table["n_placebo"] == 0).all() and table["placebo_reject_share"].isna().all()


def test_placebo_statistics_match_direct_regressions() -> None:  # T48 (A2)
    T, event = 900, 450
    f = draws(203, (T, 2), 1)
    noise = draws(203, (T,), 2) * np.where(np.arange(T) % 300 < 150, 1.0, 2.0)
    y = 0.1 + f @ np.array([1.0, 0.3]) + noise
    path = (np.arange(T) // 150) % 2
    block = diagnostics._blocks(path)
    Z = np.hstack([np.ones((T, 1)), f])
    X = np.hstack(
        [Z * (block == b)[:, None] for b in range(block.max() + 1)]
        + [Z * (np.arange(T) >= event)[:, None]]
    )
    days, wald_d, p_d = diagnostics.placebo_statistics(X, y, block, Z, [event], [event])
    assert list(days) == [d for d in range(250, T - 250 + 1) if abs(d - event) > 126]
    b0 = np.linalg.lstsq(X, y, rcond=None)[0]
    r0 = y - X @ b0
    var = np.array([np.mean(r0[block == b] ** 2) for b in range(block.max() + 1)])
    w = 1.0 / var[block]
    for i, d in enumerate(days):
        Xd = np.hstack([X, Z * (np.arange(T) >= d)[:, None]])
        wald, p = direct_wald(Xd, y, w, slice(X.shape[1], X.shape[1] + 3))
        assert wald_d[i] == pytest.approx(wald, rel=1e-10)
        assert p_d[i] == pytest.approx(p, rel=1e-10, abs=1e-14)
    dates = np.datetime64("2018-01-01") + np.arange(T)
    panel = PanelArrays(dates, f, y[:, None], np.zeros(T, bool), ("Mkt-RF", "SMB"), ("a",))
    table = diagnostics.composition_breaks(
        panel, (CompositionEvent("mid", dates[event].astype(object), ("a",)),), path
    )
    row = table.iloc[0]
    assert row["identified"] and row["n_placebo"] == len(days)
    assert row["placebo_reject_share"] == pytest.approx(np.mean(p_d <= 0.05), abs=1e-15)
    assert row["placebo_percentile"] == pytest.approx(np.mean(wald_d < row["wald_f"]), abs=1e-15)


def test_composition_breaks_match_the_hand_computation() -> None:  # T48
    T = 600
    f = draws(200, (T, 2), 1)
    path = np.where(np.arange(T) < 300, 0, 1)
    path[100:110] = 2  # a 10-day regime: its pooled block is too small and joins the largest (A2)
    y = np.stack([0.1 + f @ np.array([1.0, 0.3]) + draws(200, (T,), 2 + i) for i in range(3)], 1)
    panel = PanelArrays(
        np.datetime64("2018-01-01") + np.arange(T), f, y, np.zeros(T, bool), ("Mkt-RF", "SMB"),
        ("a", "b", "c"),
    )  # fmt: skip
    events = (
        CompositionEvent("first", date(2018, 9, 18), ("a", "b")),  # day 260
        CompositionEvent("second", date(2018, 12, 7), ("b",)),  # day 340
        CompositionEvent("early", date(2018, 3, 1), ("c",)),  # day 59: outside
    )
    table = diagnostics.composition_breaks(panel, events, path)
    assert not validate_frame(table, CSV_COLUMNS["composition_breaks.csv"])
    Z = np.hstack([np.ones((T, 1)), f])
    counts = np.bincount(path)
    small = counts < 30
    labels = np.where(small[path], -1, path)
    if 0 < (labels == -1).sum() < 30:  # A2: a pooled block of fewer than 30 days joins the largest
        labels = np.where(labels == -1, int(np.argmax(np.where(small, -1, counts))), labels)
    block = np.unique(labels, return_inverse=True)[1]
    regimes = [Z * (block == b)[:, None] for b in range(block.max() + 1)]
    d1, d2 = (np.arange(T) >= 260)[:, None], (np.arange(T) >= 340)[:, None]
    base = 3 * (block.max() + 1)
    for ticker, shifts, event, k in (
        ("a", [d1], "first", 0),
        ("b", [d1, d2], "first", 0),
        ("b", [d1, d2], "second", 1),
    ):
        X = np.hstack(regimes + [Z * s for s in shifts])
        cols = slice(base + 3 * k, base + 3 * (k + 1))
        wald, p, beta = hand_break_test(X, y[:, "abc".index(ticker)], block, cols)
        row = table[(table["ticker"] == ticker) & (table["event"] == event)].iloc[0]
        assert row["wald_f"] == pytest.approx(wald, rel=1e-9) and row["p_value"] == pytest.approx(
            p, rel=1e-9
        )
        assert row["shift_market_loading"] == pytest.approx(beta[base + 3 * k + 1], rel=1e-9)
        assert row["events_in_regression"] == len(shifts) and row["df_den"] == T - X.shape[1]
    outside = table[table["event"] == "early"].iloc[0]
    assert np.isnan(outside["wald_f"]) and outside["events_in_regression"] == 0


def test_regime_diagnostics_episodes_and_coherence() -> None:
    spec = ModelSpec(K=2, N=3, F=2)
    params = random_params(spec, seed=201)
    f, y, _ = simulate.simulate(params, spec, 300, key_for(201, TEST, 1))
    panel = PanelArrays(
        np.datetime64("2020-01-01") + np.arange(300), np.asarray(f), np.asarray(y),
        np.zeros(300, bool), ("f0", "f1"), ("a", "b", "c"),
    )  # fmt: skip
    fit = em.fit_result(params, f, y, jnp.ones(300), spec, None, {"n_days": 300})
    diag = diagnostics.regime_diagnostics(fit, panel)
    assert sum(diag["occupancy"]) == pytest.approx(300) and sum(
        diag["viterbi_share"]
    ) == pytest.approx(1)
    assert all(0 <= a <= 1 for a in diag["app"]) and 0 <= diag["entropy"] <= 1
    episodes = (
        Episode("inside", date(2020, 2, 1), date(2020, 3, 1)),
        Episode("later", date(2023, 1, 1), date(2023, 2, 1)),
    )
    table = diagnostics.episode_table(fit, panel, episodes)
    inside = table[table["episode"] == "inside"]
    assert (inside["n_days"] == 30).all() and inside["viterbi_share"].sum() == pytest.approx(1)
    assert table[table["episode"] == "later"]["outside_sample"].all()
    one = em.fit_result(
        random_params(ModelSpec(K=1, N=3, F=2), seed=1),
        f,
        y,
        jnp.ones(300),
        ModelSpec(K=1, N=3, F=2),
        None,
        {},
    )
    check = diagnostics.coherence(fit, one, ("a", "b", "c"))
    static = np.asarray(moments.static_moments(params, spec).capm_beta)
    assert np.allclose(check["static_capm_beta"], static) and list(check["ticker"]) == [
        "a",
        "b",
        "c",
    ]


def test_coherence_without_the_factor_block_uses_the_factor_moments() -> None:
    # SPEC 8.10 with the gamma-weighted factor moments of SPEC 5.9 (ablation_beta_only once
    # failed here: the static moments need V_f and mu, which this model does not have)
    full = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulate.simulate(random_params(full, seed=202), full, 300, key_for(202, TEST, 1))
    spec = ModelSpec(K=2, N=3, F=2, factor_block=False)
    single = ModelSpec(K=1, N=3, F=2, factor_block=False)
    days = {"n_days": 300}
    fit = em.fit_result(random_params(spec, seed=203), f, y, jnp.ones(300), spec, None, days)
    one = em.fit_result(random_params(single, seed=204), f, y, jnp.ones(300), single, None, days)
    with pytest.raises(ValueError, match="factors"):
        diagnostics.coherence(fit, one, ("a", "b", "c"))
    check = diagnostics.coherence(fit, one, ("a", "b", "c"), f)
    mu, v_f = moments.factor_moments(fit.posterior.gamma, f)
    static = moments.static_moments(fit.params, spec, mu=mu, V_f=v_f).capm_beta
    assert np.allclose(check["static_capm_beta"], np.asarray(static), rtol=1e-12)
    itself = diagnostics.coherence(one, one, ("a", "b", "c"), f)  # one regime: no difference
    assert np.allclose(itself["difference"], 0.0, atol=1e-12)


@pytest.mark.slow
def test_the_regime_source_tells_market_states_from_beta_regimes() -> None:  # T46
    # Five factors, as in the real panel and the designs of Appendix C, with the market
    # volatility ratio 0.7 : 1.1 : 2.2 of SPEC 8.13 when the regimes drive the factors.
    spec = ModelSpec(K=3, N=4, F=5)
    est = load_config("configs/default.toml").estimation
    base = random_params(spec, seed=202)
    common = base.sigma_f[1] / base.sigma_f[1][0, 0]
    shared = base._replace(
        mu=jnp.broadcast_to(base.mu[1], base.mu.shape),
        nu_f=jnp.broadcast_to(base.nu_f[1], base.nu_f.shape),
    )
    driving = shared._replace(sigma_f=(jnp.array([0.7, 1.1, 2.2]) ** 2)[:, None, None] * common)
    flat = shared._replace(sigma_f=jnp.broadcast_to(1.21 * common, base.sigma_f.shape))
    names = tuple(f"f{j}" for j in range(5))
    agreement = {}
    for name, params in (("factors", driving), ("betas only", flat)):
        f, y, _ = simulate.simulate(params, spec, 1990, key_for(202, TEST, len(agreement)))
        panel = PanelArrays(
            np.arange(1990).astype("datetime64[D]"), np.asarray(f), np.asarray(y),
            np.zeros(1990, bool), names, ("a", "b", "c", "d"),
        )  # fmt: skip
        fit = em.fit(panel, spec, est, key_for(1, INIT, 3, 0, 0), warm_start=params)
        result, path = diagnostics.regime_source(fit, panel, est, key_for(est.seed, SOURCE, 3, 0))
        assert path.shape == (1990,)
        agreement[name] = result["agreement"]
    print(f"T46: agreement {agreement}")
    assert agreement["factors"] >= 0.9 and agreement["betas only"] <= 0.7


# --- V6: calibration (T41) -------------------------------------------------------------------


def test_kupiec_and_ljung_box_match_worked_examples() -> None:  # T41
    pit = np.full(500, 0.5)
    pit[:15] = 0.001  # 15 of 500 days outside the central 98% interval
    coverage, outside, p = calibration.kupiec(pit, 0.98)
    assert coverage == pytest.approx(0.97) and outside == 15
    lr = -2 * (485 * np.log(0.98) + 15 * np.log(0.02) - 485 * np.log(0.97) - 15 * np.log(0.03))
    assert p == pytest.approx(stats.chi2.sf(lr, 1), rel=1e-12)
    assert calibration.kupiec(np.full(100, 0.5), 0.98)[1] == 0  # no day outside: finite p
    u = stats.norm.cdf(draws(205, (300,), 1))
    z2 = stats.norm.ppf(u) ** 2
    s = z2 - z2.mean()
    q_hand = (
        300
        * 302
        * sum((np.sum(s[k:] * s[:-k]) / np.sum(s * s)) ** 2 / (300 - k) for k in range(1, 11))
    )
    q, p_lb = calibration.ljung_box_squared(u, 10)
    assert q == pytest.approx(q_hand, rel=1e-10) and p_lb == pytest.approx(
        stats.chi2.sf(q_hand, 10)
    )


def test_calibration_checks_hold_their_size_under_the_true_model() -> None:  # T41
    samples, days = 2000, 400
    u = stats.norm.cdf(draws(206, (samples, days), 1))  # PITs of a correct forecaster
    p_kupiec = np.array([calibration.kupiec(row, 0.98)[2] for row in u])
    p_lb = np.array([calibration.ljung_box_squared(row, 10)[1] for row in u])
    mcse = np.sqrt(0.05 * 0.95 / samples)
    for p in (p_kupiec, p_lb):
        assert abs(np.mean(p <= 0.05) - 0.05) <= 3 * mcse


def test_hmm_pits_are_a_weighted_mixture_of_t_marginals() -> None:
    T, K, N = 4, 2, 3
    pred = np.array([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5], [0.9, 0.1]])
    a = draws(207, (T, K), 1)
    loc, scale = draws(207, (T, K, N), 2), 0.5 + uniforms(207, (T, K, N), 3)
    y, df = draws(207, (T, N), 4), np.array([5.0, np.inf])
    pit = calibration.hmm_marginal_pit(pred, a, loc, scale, df, y)
    w = pred * np.exp(a)
    w /= w.sum(axis=1, keepdims=True)
    hand = w[:, :1] * stats.t.cdf((y - loc[:, 0]) / scale[:, 0], 5.0) + w[:, 1:] * stats.norm.cdf(
        (y - loc[:, 1]) / scale[:, 1]
    )
    assert np.allclose(pit, hand, rtol=1e-12)
    table = calibration.calibration_table(
        {"x": np.vstack([np.full((1, N), np.nan), pit])}, ("a", "b", "c")
    )
    assert not validate_frame(table, CSV_COLUMNS["oos/calibration.csv"]) and (table["n"] == T).all()


# --- T48 (slow): the break test on the realistic K = 3 design --------------------------------

BREAK_EVENTS = (1120, 1500)  # SPEC 8.9's designs: events after days 1,120 and 1,500
BREAK_PANELS = 1000
BREAK_SCENARIOS = ("no change", "stressed regime rarer", "shift at the first event")
smoothed_path = jax.jit(
    lambda params, f, y, spec: likelihood.posterior(params, f, y, spec).gamma.argmax(axis=1),
    static_argnames=("spec",),
)


def rarer_top(A: np.ndarray, factor: float = 5.0) -> np.ndarray:
    """Transitions into the top (stressed) regime divided by factor, the difference kept on
    the diagonal, so the stressed regime becomes about factor times rarer."""
    A = np.array(A, dtype=np.float64)
    top = A.shape[0] - 1
    for j in range(top):
        moved = A[j, top] * (1.0 - 1.0 / factor)
        A[j, top] -= moved
        A[j, j] += moved
    return A


def break_rates(scenario: str) -> dict[str, float]:
    """Rejection rates at 5% of the composition-break tests on panels simulated from the
    realistic K = 3 design: XLU in the first event, XLK in both. The regime path is that of
    the full model at the true parameters, as in the evidence of SPEC 8.9; the regime chain
    continues across the event, and rates count the panels in which the event is identified
    (A2)."""
    spec, params, record = realistic_design(3)
    T, first, _ = record["days"], *BREAK_EVENTS
    tickers, factors = tuple(record["tickers"]), tuple(record["factors"])
    dates = np.datetime64("2010-01-01") + np.arange(T)
    events = (
        CompositionEvent("first", dates[BREAK_EVENTS[0]].astype(object), ("XLU", "XLK")),
        CompositionEvent("second", dates[BREAK_EVENTS[1]].astype(object), ("XLK",)),
    )
    after = params
    if scenario == "stressed regime rarer":
        after = params._replace(A=jnp.asarray(rarer_top(np.asarray(params.A))))
    xlu, xlk = tickers.index("XLU"), tickers.index("XLK")
    tests = {"XLU first": ("XLU", "first"), "XLK first": ("XLK", "first"),
             "XLK second": ("XLK", "second")}  # fmt: skip
    rejected, identified = dict.fromkeys(tests, 0), dict.fromkeys(tests, 0)
    for r in range(BREAK_PANELS):
        k1, k2, k3 = jax.random.split(key_for(48, TEST, BREAK_SCENARIOS.index(scenario), r), 3)
        f1, y1, s1 = simulate.simulate(params, spec, first, k1)
        start = jax.random.categorical(k3, jnp.log(after.A)[s1[-1]])  # the chain continues
        f2, y2, _ = simulate.simulate(after, spec, T - first, k2, first_state=start)
        f, y = jnp.concatenate([f1, f2]), jnp.concatenate([y1, y2])
        if scenario == "shift at the first event":
            bump = jnp.where(jnp.arange(T) >= first, 0.15 * f[:, 0], 0.0)
            y = y.at[:, xlu].add(bump).at[:, xlk].add(bump)
        path = np.asarray(smoothed_path(params, f, y, spec=spec))
        panel = PanelArrays(
            dates, np.asarray(f), np.asarray(y), np.zeros(T, bool), factors, tickers
        )
        table = diagnostics.composition_breaks(panel, events, path, placebo=False)
        for name, (ticker, event) in tests.items():
            row = table[(table["ticker"] == ticker) & (table["event"] == event)].iloc[0]
            if row["identified"]:
                identified[name] += 1
                rejected[name] += bool(row["p_value"] <= 0.05)
    print(f"T48 {scenario}: events identified in {identified} of {BREAK_PANELS} panels")
    return {name: rejected[name] / max(identified[name], 1) for name in tests}


@pytest.mark.slow
@pytest.mark.parametrize("scenario", BREAK_SCENARIOS)
def test_the_break_test_on_the_realistic_design(scenario: str) -> None:  # T48 (slow)
    rates = break_rates(scenario)
    print(f"T48 {scenario}: {rates}")
    if scenario == "shift at the first event":
        assert rates["XLU first"] >= 0.5
        assert 0.03 <= rates["XLK second"] <= 0.08  # the other event of a two-event ticker
    else:
        assert 0.03 <= rates["XLU first"] <= 0.08
