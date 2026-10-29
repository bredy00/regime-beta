"""Small-EM initialisation, the EM loop and the fit driver (SPEC 6.1 to 6.4, 9.3)."""

from __future__ import annotations

from dataclasses import dataclass, field

import jax

from regime_beta.config import EstimationConfig
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.hmm import Posterior
from regime_beta.model.likelihood import PooledScale
from regime_beta.model.params import FreeMask, Params
from regime_beta.model.spec import ModelSpec


@dataclass(frozen=True)
class Certificate:
    """SPEC 6.8. certified = gradient, information and degeneracy checks all pass."""

    grad_max_abs: float
    eig_min: float
    eig_max: float
    condition: float
    newton_steps: int
    ridge_influence: float
    fixed: dict[str, str]  # coordinate name -> reason ("transition count", "nu bound", ...)
    certified: bool
    reason: str = ""


@dataclass
class FitResult:
    """What every fitting engine returns (SPEC 9.3).

    ``diagnostics`` holds at least: "iterations", "restarts", "best_hits", "reliable"
    (best_hits >= est.min_best_hits, or K = 1), "escalated" (an escalation round ran),
    "n_degenerate" (long runs dropped as degenerate before ranking) and "competitive" (the
    objective and parameters of every other distinct non-degenerate optimum within
    est.competitive_window of the best, for the answer-stability check of SPEC 6.3).
    """

    spec: ModelSpec
    params: Params
    loglik: float  # unpenalised, for AIC, BIC and ICL
    objective: float  # penalised, ranks runs
    posterior: Posterior
    free: FreeMask | None
    certificate: Certificate | None
    diagnostics: dict[str, object] = field(default_factory=dict)


def e_step(
    params: Params,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    spec: ModelSpec,
    sigma0: PooledScale | None,
) -> tuple[Posterior, jax.Array, jax.Array, jax.Array]:
    """Jitted E-step on the masked sample: (posterior, u_f, u_e, penalised objective).
    PLAN E1."""
    raise NotImplementedError("inference.em.e_step (PLAN E1)")


def m_step(
    gamma: jax.Array,
    xi: jax.Array,
    u_f: jax.Array,
    u_e: jax.Array,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    prev: Params,
    spec: ModelSpec,
    sigma0: PooledScale | None,
    update_nu: bool = True,
) -> Params:
    """Jitted closed-form M-step of SPEC 6.2 for either scale link, with the penalty of
    SPEC 4.4; masked days are left out of every sum (SPEC 6.4). PLAN E1, tests T5, T7, T22."""
    raise NotImplementedError("inference.em.m_step (PLAN E1)")


def init_candidates(
    panel: PanelArrays,
    spec: ModelSpec,
    est: EstimationConfig,
    key: jax.Array,
    previous: FitResult | None = None,
    n_short: int | None = None,
) -> jax.Array:
    """(n_short, T) integer start paths (SPEC 6.3): two volatility candidates; K - 1 split
    candidates from previous (the K - 1 fit), each moving the days of one of its regimes
    whose 21-day market volatility is above that regime's median into a new regime; the rest
    random, with keys derived from ``key`` = key_for(seed, INIT, K, link_id, sample, round)
    by candidate index. n_short defaults to est.n_short (doubled in an escalation round).
    PLAN E2."""
    raise NotImplementedError("inference.em.init_candidates (PLAN E2)")


def run_em(
    params: Params,
    panel: PanelArrays,
    spec: ModelSpec,
    est: EstimationConfig,
    sigma0: PooledScale | None,
    max_iter: int,
) -> FitResult:
    """EM from params until em_tol or max_iter; aborts on a drop of the objective (SPEC 6.4)."""
    raise NotImplementedError("inference.em.run_em (PLAN E2)")


def fit(
    panel: PanelArrays,
    spec: ModelSpec,
    est: EstimationConfig,
    key: jax.Array,
    sigma0: PooledScale | None = None,
    warm_start: Params | None = None,
    previous: FitResult | None = None,
    n_days: int | None = None,
) -> FitResult:
    """Small-EM of SPEC 6.3 and the EM loop of 6.4, then refinement and certification.

    The fit uses the first n_days days of the panel (default: all) through a day mask, so the
    train sample, the full sample and every rolling-origin window share one compilation.

    Steps:
    - short runs from every candidate (init_candidates, with split candidates when previous,
      the best fit with K - 1 regimes for the same link and sample, is given);
    - long runs of the best n_long to em_tol;
    - every long run gets the boundary rules and polish of inference.refine (SPEC 6.5, 6.6);
    - degenerate runs are dropped before ranking (SPEC 6.9), and best_hits is counted with
      distinct_tol;
    - if best_hits < min_best_hits: one escalation round with doubled n_short and n_long and
      round = 1 keys, its long runs pooled with the first round's before recounting;
    - every other distinct non-degenerate optimum within competitive_window of the best is
      kept in diagnostics["competitive"] for the answer-stability check (SPEC 6.3);
    - the best optimum gets the flat-direction rule, Newton refinement and certificate
      (SPEC 6.7, 6.8), and regimes are ordered for reporting (SPEC 6.10).

    With warm_start, runs EM from it instead (bootstrap replicates, rolling origins). K = 1
    uses a single run and is always reliable. PLAN E4, E5.
    """
    raise NotImplementedError("inference.em.fit (PLAN E4)")
