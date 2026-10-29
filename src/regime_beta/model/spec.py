"""ModelSpec: the static description of one candidate model (SPEC 4.3, 9.2)."""

from __future__ import annotations

from dataclasses import dataclass

from regime_beta.config import ModelConfig, model_id


@dataclass(frozen=True)
class ModelSpec:
    """Hashable, so it can be a static argument of jitted functions.

    scale_link "independent": the factor and asset blocks have separate latent scales and
    separate degrees of freedom (nu_f, nu_e). "shared": one latent scale per day drives both
    blocks, which makes (f, y) jointly Student-t within a regime with one nu, stored in nu_e
    (SPEC 4.2).
    """

    K: int
    N: int
    F: int
    scale_link: str = "independent"
    factor_block: bool = True
    residual_cov: str = "full"
    tails: str = "t"
    nu_bounds: tuple[float, float] = (2.01, 200.0)
    nu_init: float = 10.0
    ridge: float = 0.001
    cov_prior_days: float = 0.0
    dynamics: str = "static"

    def __post_init__(self) -> None:
        if self.K < 1 or self.N < 1 or self.F < 1:
            raise ValueError("K, N and F must be positive")
        if self.scale_link not in ("independent", "shared"):
            raise ValueError('scale_link must be "independent" or "shared"')
        if self.scale_link == "shared" and not (self.factor_block and self.tails == "t"):
            raise ValueError("a shared latent scale needs the factor block and t tails")
        if self.residual_cov not in ("full", "diag"):
            raise ValueError('residual_cov must be "full" or "diag"')
        if self.tails not in ("t", "gaussian"):
            raise ValueError('tails must be "t" or "gaussian"')
        if self.dynamics != "static":
            raise ValueError('Stage 1 supports only dynamics = "static"')

    @classmethod
    def from_config(cls, model: ModelConfig, K: int, scale_link: str, N: int, F: int) -> ModelSpec:
        if scale_link not in model.scale_links:
            raise ValueError(f"{scale_link!r} is not among model.scale_links")
        return cls(
            K=K,
            N=N,
            F=F,
            scale_link=scale_link,
            factor_block=model.factor_block,
            residual_cov=model.residual_cov,
            tails=model.tails,
            nu_bounds=model.nu_bounds,
            nu_init=model.nu_init,
            ridge=model.ridge,
            cov_prior_days=model.cov_prior_days,
            dynamics=model.dynamics,
        )

    @property
    def name(self) -> str:
        """Model id used in artifact paths, e.g. "k3_shared" (SPEC 9.5)."""
        return model_id(self.K, self.scale_link)

    @property
    def has_nu_f(self) -> bool:
        """A separate factor-block nu exists only for independent t scales with the factor block."""
        return self.tails == "t" and self.factor_block and self.scale_link == "independent"

    @property
    def has_nu_e(self) -> bool:
        """nu_e is the asset-block nu (independent) or the common nu (shared)."""
        return self.tails == "t"

    @property
    def nu_per_regime(self) -> int:
        return int(self.has_nu_f) + int(self.has_nu_e)
