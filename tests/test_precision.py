"""T27 and the keyed random streams of SPEC 9.6."""

from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import regime_beta  # noqa: F401  (configures JAX before any array exists)
from regime_beta.config import load_config
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import BOOTSTRAP, INIT, key_for
from regime_beta.model.params import regime_names
from regime_beta.model.spec import ModelSpec


def test_float64_is_on() -> None:
    assert jax.config.jax_enable_x64
    assert jnp.zeros(3).dtype == jnp.float64
    assert (jnp.ones(2) / 3).dtype == jnp.float64
    assert jax.random.normal(key_for(1, INIT), (2,)).dtype == jnp.float64


def test_cpu_backend_by_default() -> None:
    if os.environ.get("JAX_PLATFORMS", "cpu") == "cpu":
        assert jax.default_backend() == "cpu"


def _data(key: jax.Array) -> np.ndarray:
    return np.asarray(jax.random.key_data(key))


def test_keys_are_deterministic_and_distinct() -> None:
    a = _data(key_for(7, INIT, 3, 1))
    assert np.array_equal(a, _data(key_for(7, INIT, 3, 1)))
    assert not np.array_equal(a, _data(key_for(7, BOOTSTRAP, 3, 1)))
    assert not np.array_equal(a, _data(key_for(7, INIT, 3, 2)))
    assert not np.array_equal(a, _data(key_for(8, INIT, 3, 1)))


@pytest.mark.parametrize(("purpose", "ids"), [(99, ()), (INIT, (-1,)), (INIT, (2**32,))])
def test_bad_keys_are_rejected(purpose: int, ids: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        key_for(1, purpose, *ids)


def test_model_spec_from_config_is_hashable() -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.toml")
    spec = ModelSpec.from_config(cfg.model, K=3, scale_link="shared", N=11, F=5)
    assert hash(spec) == hash(ModelSpec.from_config(cfg.model, K=3, scale_link="shared", N=11, F=5))
    assert spec.name == "k3_shared"
    assert (spec.has_nu_f, spec.has_nu_e, spec.nu_per_regime) == (False, True, 1)
    ind = ModelSpec.from_config(cfg.model, K=3, scale_link="independent", N=11, F=5)
    assert (ind.has_nu_f, ind.has_nu_e, ind.nu_per_regime) == (True, True, 2)
    assert ModelSpec(K=2, N=11, F=5, tails="gaussian").nu_per_regime == 0
    assert ModelSpec(K=2, N=11, F=5, factor_block=False).nu_per_regime == 1
    with pytest.raises(ValueError):
        ModelSpec(K=0, N=11, F=5)
    with pytest.raises(ValueError, match="shared"):
        ModelSpec(K=2, N=11, F=5, scale_link="shared", factor_block=False)
    assert regime_names(3) == ("calm", "neutral", "stressed")
    assert regime_names(6)[-1] == "regime_5"


def test_panel_head() -> None:
    T = 10
    panel = PanelArrays(
        dates=np.arange(T).astype("datetime64[D]"),
        F=np.zeros((T, 5)),
        Y=np.zeros((T, 11)),
        test_mask=np.arange(T) >= 8,
        factor_names=("Mkt-RF", "SMB", "HML", "RMW", "CMA"),
        tickers=tuple(f"X{i}" for i in range(11)),
    )
    assert (panel.T, panel.n_train, panel.head(4).T) == (10, 8, 4)
