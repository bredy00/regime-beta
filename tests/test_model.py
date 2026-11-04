"""Model layer: ModelSpec rules (M1), parameters and bijector (T12, T13, T16), likelihood
(T17), moments (T21) and simulation."""

from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np
import pytest
from helpers import CONFIGURATIONS, PARAMETER_TABLE, random_params

from regime_beta.config import load_config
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
