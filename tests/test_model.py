"""Model layer: ModelSpec rules (M1), parameters and bijector (T12, T13, T16), likelihood
(T17), moments (T21) and simulation."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from helpers import CONFIGURATIONS, PARAMETER_TABLE, draws, random_params, spd, uniforms

from regime_beta.config import load_config
from regime_beta.core.keys import TEST, key_for
from regime_beta.model import likelihood, moments, simulate
from regime_beta.model import params as params_mod
from regime_beta.model.spec import ModelSpec

# --- M1: ModelSpec rules -----------------------------------------------------------------------


def test_shared_scale_needs_the_factor_block_and_t_tails() -> None:
    ModelSpec(K=2, N=3, F=2, scale_link="shared")
    with pytest.raises(ValueError, match="factor block and t tails"):
        ModelSpec(K=2, N=3, F=2, scale_link="shared", factor_block=False)
    with pytest.raises(ValueError, match="factor block and t tails"):
        ModelSpec(K=2, N=3, F=2, scale_link="shared", tails="gaussian")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"K": 0}, "positive"),
        ({"scale_link": "joint"}, "scale_link"),
        ({"residual_cov": "banded"}, "residual_cov"),
        ({"tails": "laplace"}, "tails"),
        ({"dynamics": "random_walk"}, "static"),
    ],
)
def test_invalid_specs_are_refused(changes: dict[str, object], message: str) -> None:
    fields: dict[str, object] = {"K": 2, "N": 3, "F": 2, **changes}
    with pytest.raises(ValueError, match=message):
        ModelSpec(**fields)  # type: ignore[arg-type]


def test_nu_fields_follow_the_scale_link() -> None:
    independent = ModelSpec(K=2, N=3, F=2)
    shared = ModelSpec(K=2, N=3, F=2, scale_link="shared")
    beta_only = ModelSpec(K=2, N=3, F=2, factor_block=False)
    gaussian = ModelSpec(K=2, N=3, F=2, tails="gaussian")
    assert (independent.has_nu_f, independent.has_nu_e, independent.nu_per_regime) == (
        True,
        True,
        2,
    )
    assert (shared.has_nu_f, shared.has_nu_e, shared.nu_per_regime) == (False, True, 1)
    assert (beta_only.has_nu_f, beta_only.has_nu_e, beta_only.nu_per_regime) == (False, True, 1)
    assert (gaussian.has_nu_f, gaussian.has_nu_e, gaussian.nu_per_regime) == (False, False, 0)
    assert shared.name == "k2_shared" and independent.name == "k2_independent"


def test_from_config_takes_only_candidate_links() -> None:
    model = load_config("configs/ablation_gaussian.toml").model
    spec = ModelSpec.from_config(model, K=3, scale_link="independent", N=11, F=5)
    assert spec.tails == "gaussian" and spec.K == 3 and spec.name == "k3_independent"
    with pytest.raises(ValueError, match="scale_links"):
        ModelSpec.from_config(model, K=3, scale_link="shared", N=11, F=5)
    with pytest.raises(ValueError, match="factor block and t tails"):
        ModelSpec(K=3, N=11, F=5, scale_link="shared", tails="gaussian")


# --- M2: parameters, bijector, ordering (T12, T13, T16) -------------------------------------------


def spec_for(name: str, k: int, n: int = 11, f: int = 5) -> ModelSpec:
    return ModelSpec(K=k, N=n, F=f, **CONFIGURATIONS[name])  # type: ignore[arg-type]


@pytest.mark.parametrize("name", list(CONFIGURATIONS))
def test_parameter_count_matches_the_table_and_eta(name: str) -> None:  # T12
    for k in (1, 2, 3, 4):
        spec = spec_for(name, k)
        expected = PARAMETER_TABLE[name][k - 1]
        assert params_mod.n_params(spec) == expected
        eta = params_mod.to_unconstrained(random_params(spec, seed=k), spec)
        assert eta.shape == (expected,)
        assert len(params_mod.coordinate_names(spec)) == expected


@pytest.mark.parametrize("name", list(CONFIGURATIONS))
def test_bijector_round_trip(name: str) -> None:  # T16
    spec = spec_for(name, 3, n=4, f=3)
    params = random_params(spec, seed=40)
    eta = params_mod.to_unconstrained(params, spec)
    back = params_mod.from_unconstrained(eta, spec)
    for field in params._fields:
        a, b = np.asarray(getattr(params, field)), np.asarray(getattr(back, field))
        assert a.shape == b.shape, field
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12), field
    assert np.allclose(
        np.asarray(params_mod.to_unconstrained(back, spec)), np.asarray(eta), atol=1e-10
    )


def test_bijector_is_finite_at_the_boundary() -> None:  # T16
    spec = ModelSpec(K=3, N=4, F=3)
    params = random_params(spec, seed=41)
    a = np.asarray(params.A).copy()
    a[0, 2] = 0.0  # an unvisited transition
    a[0] /= a[0].sum()
    nu_f = np.asarray(params.nu_f).copy()
    nu_f[1] = spec.nu_bounds[1]  # exactly on the upper bound
    nu_e = np.asarray(params.nu_e).copy()
    nu_e[0] = spec.nu_bounds[0]
    edge = params._replace(A=jnp.asarray(a), nu_f=jnp.asarray(nu_f), nu_e=jnp.asarray(nu_e))
    eta = np.asarray(params_mod.to_unconstrained(edge, spec))
    assert np.isfinite(eta).all()
    back = params_mod.from_unconstrained(jnp.asarray(eta), spec)
    assert float(back.A[0, 2]) < 1e-290 and np.allclose(np.asarray(back.A).sum(axis=1), 1)
    assert float(back.nu_f[1]) == pytest.approx(spec.nu_bounds[1], rel=1e-9)
    assert float(back.nu_e[0]) == pytest.approx(spec.nu_bounds[0], rel=1e-9)


def test_coordinate_names_follow_the_vector() -> None:
    spec = ModelSpec(K=2, N=2, F=2, residual_cov="diag")
    names = params_mod.coordinate_names(spec)
    assert names[:2] == ["logit A[0,1]", "logit A[1,0]"]
    assert names[2:6] == ["mu[0][0]", "mu[0][1]", "mu[1][0]", "mu[1][1]"]
    assert names[6:9] == ["log L_f[0][0,0]", "L_f[0][1,0]", "log L_f[0][1,1]"]
    assert "logit nu_f[1]" in names and "B[1][2,1]" in names and "log sigma_e[0][1,1]" in names
    assert names[-1] == "logit nu_e[1]" and len(set(names)) == len(names)


def test_free_mask_count_and_bound_rules() -> None:
    spec = ModelSpec(K=3, N=2, F=2)
    est = load_config("configs/default.toml").estimation
    params = random_params(spec, seed=42)
    nu_e = np.asarray(params.nu_e).copy()
    nu_e[2] = spec.nu_bounds[1] - 0.5 * est.bound_margin
    params = params._replace(nu_e=jnp.asarray(nu_e))
    counts = np.full((3, 3), 50.0)
    counts[1, 2] = 0.3  # fewer than one expected move
    clamped = params_mod.clamp_nu(params, spec, est.bound_margin)
    assert float(clamped.nu_e[2]) == pytest.approx(spec.nu_bounds[1] - est.bound_margin)
    free = params_mod.initial_free_mask(clamped, counts, spec, est)
    names = params_mod.coordinate_names(spec)
    fixed = {names[i]: why for i, why in free.reasons.items()}
    assert fixed == {"logit A[1,2]": "transition count", "logit nu_e[2]": "nu bound"}
    assert free.mask.sum() == params_mod.n_params(spec) - 2


def test_regimes_are_ordered_by_market_variance_with_the_t_factor() -> None:  # T13
    spec = ModelSpec(K=2, N=2, F=2)
    params = random_params(spec, seed=43)
    sigma_f = np.asarray(params.sigma_f).copy()
    sigma_f[0, 0, 0], sigma_f[1, 0, 0] = 1.0, 1.5  # scale entries sort 0 before 1 ...
    params = params._replace(sigma_f=jnp.asarray(sigma_f), nu_f=jnp.asarray([3.0, 30.0]))
    # ... but the variances are 1.0 * 3 / 1 = 3.0 and 1.5 * 30 / 28 = 1.61, so 1 comes first
    assert params_mod.order_regimes(params, spec).tolist() == [1, 0]
    shared = ModelSpec(K=2, N=2, F=2, scale_link="shared")
    sp = params._replace(nu_f=jnp.zeros((0,)), nu_e=jnp.asarray([3.0, 30.0]))
    assert params_mod.order_regimes(sp, shared).tolist() == [1, 0]
    gauss = ModelSpec(K=2, N=2, F=2, tails="gaussian")
    gp = params._replace(nu_f=jnp.zeros((0,)), nu_e=jnp.zeros((0,)))
    assert params_mod.order_regimes(gp, gauss).tolist() == [0, 1]
    beta_only = ModelSpec(K=2, N=2, F=2, factor_block=False)
    bp = random_params(beta_only, seed=44)
    assert params_mod.order_regimes(bp, beta_only, factor_var=np.array([2.0, 1.0])).tolist() == [
        1,
        0,
    ]
    with pytest.raises(ValueError, match="factor_var"):
        params_mod.order_regimes(bp, beta_only)


def test_permute_moves_every_regime_indexed_array() -> None:  # T13
    spec = ModelSpec(K=3, N=2, F=2)
    params = random_params(spec, seed=45)
    perm = np.array([2, 0, 1])
    out = params_mod.permute(params, perm)
    a, a_out = np.asarray(params.A), np.asarray(out.A)
    assert np.allclose(a_out, a[np.ix_(perm, perm)]) and np.allclose(a_out.sum(axis=1), 1)
    for field in ("mu", "sigma_f", "nu_f", "B", "sigma_e", "nu_e"):
        assert np.allclose(
            np.asarray(getattr(out, field)), np.asarray(getattr(params, field))[perm]
        )
    beta_only = ModelSpec(K=3, N=2, F=2, factor_block=False)
    empty = params_mod.permute(random_params(beta_only, seed=46), perm)
    assert empty.mu.shape == (0,) and empty.sigma_f.shape == (0,)


def test_stationary_distribution() -> None:
    a = jnp.asarray([[0.9, 0.1], [0.3, 0.7]])
    pi = np.asarray(params_mod.stationary_distribution(a))
    assert np.allclose(pi, [0.75, 0.25]) and np.allclose(pi @ np.asarray(a), pi)
    assert np.allclose(np.asarray(params_mod.stationary_distribution(jnp.ones((1, 1)))), [1.0])


def test_json_round_trip_is_exact() -> None:
    spec = ModelSpec(K=2, N=3, F=2, scale_link="shared")
    params = random_params(spec, seed=47)
    obj = params_mod.to_json(params, spec)
    text = json.dumps(obj)
    back = params_mod.from_json(json.loads(text), spec)
    for field in params._fields:
        assert np.array_equal(np.asarray(getattr(params, field)), np.asarray(getattr(back, field)))
    assert obj["model"] == "k2_shared"


# --- M3: likelihood (T17) ---------------------------------------------------------------


def toy_data(spec: ModelSpec, days: int, seed: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    f = draws(seed, (days, spec.F), 1)
    b = draws(seed, (spec.F + 1, spec.N), 2) * 0.5
    y = np.hstack([np.ones((days, 1)), f]) @ b + 0.7 * draws(seed, (days, spec.N), 3)
    return jnp.asarray(f), jnp.asarray(y)


@pytest.mark.parametrize("name", list(CONFIGURATIONS))
def test_scores_sum_to_the_loglik_and_vanish_on_masked_days(name: str) -> None:
    spec = ModelSpec(K=2, N=3, F=2, **CONFIGURATIONS[name])  # type: ignore[arg-type]
    params = random_params(spec, seed=51)
    f, y = toy_data(spec, 60, 51)
    pred = likelihood.predictive_logdens(params, f, y, spec)
    post = likelihood.posterior(params, f, y, spec)
    assert float(jnp.sum(pred.joint)) == pytest.approx(float(post.loglik), rel=1e-13)
    if not spec.factor_block:
        assert np.allclose(np.asarray(pred.joint), np.asarray(pred.conditional))
    mask = jnp.asarray(np.arange(60) < 45, dtype=jnp.float64)
    poisoned_f = f.at[50].set(jnp.inf)
    poisoned_y = y.at[55].set(jnp.nan)
    masked = likelihood.predictive_logdens(params, poisoned_f, poisoned_y, spec, mask)
    assert np.isfinite(np.asarray(masked.joint)).all()
    assert np.array_equal(np.asarray(masked.joint)[45:], np.zeros(15))
    head = likelihood.predictive_logdens(params, f[:45], y[:45], spec)
    assert np.allclose(np.asarray(masked.joint)[:45], np.asarray(head.joint), rtol=1e-12)


def test_penalty_matches_the_formula() -> None:
    spec = ModelSpec(K=2, N=3, F=2, cov_prior_days=10.0)
    params = random_params(spec, seed=52)
    sigma0 = likelihood.PooledScale(
        sigma_f=jnp.asarray(spd(52, 2)), sigma_e=jnp.asarray(spd(53, 3))
    )
    expected = 0.0
    for blocks, s0 in ((params.sigma_f, sigma0.sigma_f), (params.sigma_e, sigma0.sigma_e)):
        for s in np.asarray(blocks):
            inv = np.linalg.inv(s)
            expected += 0.5 * spec.ridge * np.trace(inv)
            expected += 0.5 * 10.0 * (np.linalg.slogdet(s)[1] + np.trace(np.asarray(s0) @ inv))
    assert float(likelihood.penalty(params, spec, sigma0)) == pytest.approx(expected, rel=1e-12)
    single = ModelSpec(K=1, N=3, F=2, cov_prior_days=10.0)  # m is always 0 at K = 1
    p1 = random_params(single, seed=52)
    ridge_only = sum(
        0.5 * single.ridge * np.trace(np.linalg.inv(s))
        for s in (*np.asarray(p1.sigma_f), *np.asarray(p1.sigma_e))
    )
    assert float(likelihood.penalty(p1, single, None)) == pytest.approx(ridge_only, rel=1e-12)
    with pytest.raises(ValueError, match="sigma0"):
        likelihood.penalty(params, spec, None)


@pytest.mark.parametrize("name", list(CONFIGURATIONS))
def test_pooled_scale_comes_from_the_single_regime_fit(name: str) -> None:
    # Sigma_0 of SPEC 4.4; ablation_beta_only once failed here, indexing the empty sigma_f
    single = ModelSpec(K=1, N=3, F=2, **CONFIGURATIONS[name])  # type: ignore[arg-type]
    p1 = random_params(single, seed=57)
    sigma0 = likelihood.pooled_scale(p1, single)
    assert np.array_equal(np.asarray(sigma0.sigma_e), np.asarray(p1.sigma_e)[0])
    if single.factor_block:
        assert np.array_equal(np.asarray(sigma0.sigma_f), np.asarray(p1.sigma_f)[0])
    else:  # the field stays empty, as in every Params of this configuration
        assert np.asarray(sigma0.sigma_f).size == 0
    spec = ModelSpec(
        K=2,
        N=3,
        F=2,
        cov_prior_days=10.0,
        **CONFIGURATIONS[name],  # type: ignore[arg-type]
    )
    params = random_params(spec, seed=58)
    assert np.isfinite(float(likelihood.penalty(params, spec, sigma0)))
    with pytest.raises(ValueError, match="K = 1"):
        likelihood.pooled_scale(params, spec)


@pytest.mark.parametrize("link", ["independent", "shared"])
def test_objective_gradient_matches_richardson_differences(link: str) -> None:  # T17
    spec = ModelSpec(K=2, N=3, F=2, scale_link=link, cov_prior_days=5.0)
    params = random_params(spec, seed=53)
    f, y = toy_data(spec, 150, 53)
    mask = jnp.asarray(np.arange(150) < 130, dtype=jnp.float64)
    sigma0 = likelihood.PooledScale(
        sigma_f=jnp.asarray(spd(54, 2)), sigma_e=jnp.asarray(spd(55, 3))
    )

    def objective(eta: jnp.ndarray) -> jnp.ndarray:
        return likelihood.objective(
            params_mod.from_unconstrained(eta, spec), f, y, spec, sigma0, mask
        )

    value = jax.jit(objective)
    eta0 = params_mod.to_unconstrained(params, spec)
    grad = np.asarray(jax.jit(jax.grad(objective))(eta0))
    directions = draws(56, (20, eta0.shape[0]))
    h = 1e-3
    for v in directions:
        v = jnp.asarray(v / np.linalg.norm(v))
        exact = float(grad @ np.asarray(v))

        def central(step: float, v: jnp.ndarray = v) -> float:
            return (float(value(eta0 + step * v)) - float(value(eta0 - step * v))) / (2 * step)

        richardson = (4 * central(h / 2) - central(h)) / 3
        assert abs(exact - richardson) <= 1e-7 * abs(exact)


# --- M5: simulation ------------------------------------------------------------------------


def test_simulate_is_deterministic_and_well_formed() -> None:
    spec = ModelSpec(K=3, N=3, F=2)
    params = random_params(spec, seed=60)
    f1, y1, s1 = simulate.simulate(params, spec, 500, key_for(60, TEST, 1))
    f2, y2, s2 = simulate.simulate(params, spec, 500, key_for(60, TEST, 1))
    assert f1.shape == (500, 2) and y1.shape == (500, 3) and s1.shape == (500,)
    assert f1.dtype == jnp.float64 and y1.dtype == jnp.float64
    assert np.array_equal(np.asarray(f1), np.asarray(f2)) and np.array_equal(
        np.asarray(s1), np.asarray(s2)
    )
    assert set(np.unique(np.asarray(s1))) <= {0, 1, 2}


def test_a_given_first_state_changes_only_the_first_state() -> None:  # A2
    spec = ModelSpec(K=3, N=3, F=2)
    params = random_params(spec, seed=64)
    key = key_for(64, TEST, 1)
    f, y, s = (np.asarray(x) for x in simulate.simulate(params, spec, 400, key))
    same = simulate.simulate(params, spec, 400, key, first_state=int(s[0]))
    assert all(np.array_equal(a, np.asarray(b)) for a, b in zip((f, y, s), same, strict=True))
    other = (int(s[0]) + 1) % 3
    _, _, s2 = simulate.simulate(params, spec, 400, key, first_state=other)
    assert int(s2[0]) == other


def test_simulated_regimes_and_covariances_match_the_model() -> None:
    spec = ModelSpec(K=2, N=3, F=2)
    params = random_params(spec, seed=61)._replace(
        nu_f=jnp.asarray([9.0, 7.0]), nu_e=jnp.asarray([8.0, 10.0])
    )
    f, y, s = (
        np.asarray(x) for x in simulate.simulate(params, spec, 200_000, key_for(61, TEST, 1))
    )
    stationary = np.asarray(params_mod.stationary_distribution(params.A))
    assert np.allclose(np.bincount(s, minlength=2) / len(s), stationary, atol=0.03)
    x = np.hstack([np.ones((len(f), 1)), f])
    for k in range(2):
        on = s == k
        nu_f, nu_e = float(params.nu_f[k]), float(params.nu_e[k])
        v_f = np.asarray(params.sigma_f[k]) * nu_f / (nu_f - 2)
        assert np.allclose(np.cov(f[on].T), v_f, rtol=0.06, atol=0.02)
        resid = y[on] - x[on] @ np.asarray(params.B[k])
        v_e = np.asarray(params.sigma_e[k]) * nu_e / (nu_e - 2)
        assert np.allclose(np.cov(resid.T), v_e, rtol=0.06, atol=0.02)


def scale_coupling(link: str) -> float:
    spec = ModelSpec(K=1, N=3, F=2, scale_link=link)
    params = random_params(spec, seed=62)
    params = params._replace(
        nu_e=jnp.asarray([5.0]), nu_f=jnp.asarray([5.0]) if link == "independent" else params.nu_f
    )
    f, y, _ = simulate.simulate(params, spec, 100_000, key_for(62, TEST, 2))
    em = likelihood.emission_logdens(params, f, y, spec)
    return float(
        np.corrcoef(np.log(np.asarray(em.delta_f[:, 0])), np.log(np.asarray(em.delta_e[:, 0])))[
            0, 1
        ]
    )


def test_a_shared_scale_couples_the_two_blocks() -> None:
    assert scale_coupling("shared") > 0.1
    assert abs(scale_coupling("independent")) < 0.02


def test_beta_only_simulation_is_conditional_on_the_given_factors() -> None:
    spec = ModelSpec(K=2, N=3, F=2, factor_block=False)
    params = random_params(spec, seed=63)
    given = jnp.asarray(draws(63, (300, 2)))
    f, y, _ = simulate.simulate(params, spec, 300, key_for(63, TEST, 1), F_given=given)
    assert np.array_equal(np.asarray(f), np.asarray(given)) and y.shape == (300, 3)
    with pytest.raises(ValueError, match="F_given"):
        simulate.simulate(params, spec, 300, key_for(63, TEST, 1))


# --- M4: moments (T21) ---------------------------------------------------------------------


def test_covariances_follow_the_scale_link() -> None:
    for name in ("default, independent scales", "default, shared scale", "Gaussian tails"):
        spec = ModelSpec(K=2, N=3, F=2, **CONFIGURATIONS[name])  # type: ignore[arg-type]
        params = random_params(spec, seed=70)
        v_f, v_e = (np.asarray(x) for x in moments.covariances(params, spec))
        if spec.tails == "gaussian":
            assert np.allclose(v_f, params.sigma_f) and np.allclose(v_e, params.sigma_e)
            continue
        nu_f = np.asarray(params.nu_f if spec.scale_link == "independent" else params.nu_e)
        nu_e = np.asarray(params.nu_e)
        assert np.allclose(v_f, np.asarray(params.sigma_f) * (nu_f / (nu_f - 2))[:, None, None])
        assert np.allclose(v_e, np.asarray(params.sigma_e) * (nu_e / (nu_e - 2))[:, None, None])


def test_capm_beta_includes_correlated_factors() -> None:
    spec = ModelSpec(K=1, N=2, F=2, tails="gaussian")
    params = random_params(spec, seed=71)
    v_f = np.array([[1.0, 0.5], [0.5, 2.0]])
    b = np.array([[[0.0, 0.0], [1.0, 0.8], [0.4, -0.2]]])
    params = params._replace(sigma_f=jnp.asarray(v_f[None]), B=jnp.asarray(b))
    # beta = (Bl' V_f)[:, Mkt] / V_f[Mkt, Mkt] = (1 + 0.4 * 0.5, 0.8 - 0.2 * 0.5) / 1
    assert np.allclose(np.asarray(moments.capm_beta(params, spec)), [[1.2, 0.7]])
    cov_y = np.asarray(moments.regime_cov_y(params, spec))[0]
    loadings = b[0, 1:]
    assert np.allclose(cov_y, loadings.T @ v_f @ loadings + np.asarray(params.sigma_e)[0])


def test_contrast_and_durations() -> None:
    values = jnp.asarray([[0.6, 0.9], [0.7, 1.0], [0.75, 1.3]])
    assert np.allclose(np.asarray(moments.contrast(values)), [0.15, 0.4])
    params = random_params(ModelSpec(K=2, N=2, F=1), seed=72)._replace(
        A=jnp.asarray([[0.98, 0.02], [0.1, 0.9]])
    )
    assert np.allclose(np.asarray(moments.durations(params)), [50.0, 10.0])


def test_factor_moments_are_gamma_weighted() -> None:
    gamma = uniforms(73, (40, 2))
    gamma = gamma / gamma.sum(axis=1, keepdims=True)
    f = draws(73, (40, 3))
    mean, cov = (np.asarray(x) for x in moments.factor_moments(jnp.asarray(gamma), jnp.asarray(f)))
    for k in range(2):
        w = gamma[:, k]
        m = w @ f / w.sum()
        assert np.allclose(mean[k], m) and np.allclose(
            cov[k], (w[:, None] * (f - m)).T @ (f - m) / w.sum()
        )
    mask = jnp.asarray(np.arange(40) < 30, dtype=jnp.float64)
    mean_m, _ = moments.factor_moments(jnp.asarray(gamma), jnp.asarray(f).at[35].set(jnp.inf), mask)
    assert np.allclose(np.asarray(mean_m)[0], gamma[:30, 0] @ f[:30] / gamma[:30, 0].sum())


def test_static_capm_betas_match_simulated_days() -> None:  # T21
    spec = ModelSpec(K=3, N=3, F=2)
    params = random_params(spec, seed=74)
    params = params._replace(
        nu_f=jnp.asarray([8.0, 10.0, 7.0]),
        nu_e=jnp.asarray([9.0, 8.0, 12.0]),
        mu=jnp.asarray([[0.08, 0.0], [0.02, 0.03], [-0.15, 0.05]]),
    )
    f, y, _ = (
        np.asarray(x) for x in simulate.simulate(params, spec, 400_000, key_for(74, TEST, 1))
    )
    static = moments.static_moments(params, spec)
    empirical = np.array(
        [np.cov(y[:, i], f[:, 0])[0, 1] / np.var(f[:, 0], ddof=1) for i in range(3)]
    )
    assert np.allclose(np.asarray(static.capm_beta), empirical, atol=0.02)
    emp_loadings = np.linalg.lstsq(np.hstack([np.ones((len(f), 1)), f]), y, rcond=None)[0][1:].T
    assert np.allclose(np.asarray(static.loadings), emp_loadings, atol=0.02)
    assert np.allclose(np.asarray(static.mean_f), f.mean(axis=0), atol=0.02)
