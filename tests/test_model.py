"""Model layer: ModelSpec rules (M1), parameters and bijector (T12, T13, T16), likelihood
(T17), moments (T21) and simulation."""

from __future__ import annotations

import pytest

from regime_beta.config import load_config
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
