"""The fit and bootstrap steps behind experiment.run (SPEC 6, 7, 8.1, 9.5): fitting every
candidate on both samples, the per-model records and estimates, and reloading fits from their
artifacts so that later steps never refit."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from regime_beta.config import Config, parse_model_id
from regime_beta.core import hmm
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import INIT, key_for
from regime_beta.inference import bootstrap as boot
from regime_beta.inference import em, information, robust
from regime_beta.inference.em import Certificate, FitResult, day_mask
from regime_beta.model import moments
from regime_beta.model.likelihood import PooledScale, emission_logdens, masked_data
from regime_beta.model.params import FreeMask, coordinate_names, from_json, n_params, to_json
from regime_beta.model.spec import ModelSpec

SAMPLES = ("full", "train")
SAMPLE_IDS = {"full": 0, "train": 1}
LINK_IDS = {"independent": 0, "shared": 1}
KEPT_DIAGNOSTICS = (
    "n_days", "iterations", "converged", "restarts", "best_hits", "reliable", "escalated",
    "n_degenerate", "all_degenerate", "long_objectives", "polish_rejected", "polish_iterations",
    "newly_fixed", "newton_steps",
)  # fmt: skip


def spec_of(cfg: Config, model: str, arrays: PanelArrays) -> ModelSpec:
    k, link = parse_model_id(model)
    return ModelSpec.from_config(cfg.model, k, link, arrays.Y.shape[1], arrays.F.shape[1])


def sample_days(arrays: PanelArrays, sample: str) -> int:
    return arrays.T if sample == "full" else arrays.n_train


def fit_models(
    cfg: Config, arrays: PanelArrays, models: Sequence[str] | None = None
) -> tuple[dict[tuple[str, str], FitResult], dict[tuple[str, str], PooledScale | None]]:
    """Fit the requested models (default: every candidate) and, for split candidates and the
    shrinkage prior, every smaller K of the same link, on the full and the train sample, in
    increasing K (SPEC 6.3, 4.4). Returns the fits and their pooled scales by (model, sample)."""
    wanted = list(models or cfg.model_ids())
    fits: dict[tuple[str, str], FitResult] = {}
    pooled: dict[tuple[str, str], PooledScale | None] = {}
    for link in cfg.model.scale_links:
        top = max((parse_model_id(m)[0] for m in wanted if parse_model_id(m)[1] == link), default=0)
        ks = sorted(k for k in cfg.model.k_values if k <= top)
        for sample in SAMPLES:
            n = sample_days(arrays, sample)
            previous: FitResult | None = None
            sigma0: PooledScale | None = None
            for k in ks:
                model = f"k{k}_{link}"
                spec = spec_of(cfg, model, arrays)
                key = key_for(cfg.estimation.seed, INIT, k, LINK_IDS[link], SAMPLE_IDS[sample])
                prior = sigma0 if k > 1 and spec.cov_prior_days > 0 else None
                split = previous if previous is not None and k - 1 == previous.spec.K else None
                fit = em.fit(arrays, spec, cfg.estimation, key, prior, previous=split, n_days=n)
                print(f"fit: {model} {sample}: objective {fit.objective:.4f}, "
                      f"certified {fit.certificate.certified}, best_hits "
                      f"{fit.diagnostics['best_hits']}")  # fmt: skip
                fits[(model, sample)] = fit
                pooled[(model, sample)] = prior
                if k == 1:
                    sigma0 = PooledScale(
                        sigma_f=fit.params.sigma_f[0], sigma_e=fit.params.sigma_e[0]
                    )
                previous = fit
    return fits, pooled


def _plain_competitive(fit: FitResult) -> list[dict[str, Any]]:
    return [
        {"objective": c["objective"], "params": to_json(c["params"], fit.spec), "V_f": c.get("V_f")}
        for c in fit.diagnostics.get("competitive", [])
    ]


def fit_record(fit: FitResult, sigma0: PooledScale | None) -> dict[str, Any]:
    """Everything needed to rebuild a fit without refitting (load_fit)."""
    cert = fit.certificate
    return {
        "params": to_json(fit.params, fit.spec),
        "fixed": dict(cert.fixed) if cert else {},
        "certificate": dataclasses.asdict(cert) if cert else None,
        "loglik": fit.loglik,
        "objective": fit.objective,
        "diagnostics": {k: fit.diagnostics[k] for k in KEPT_DIAGNOSTICS if k in fit.diagnostics},
        "competitive": _plain_competitive(fit),
        "V_f": fit.diagnostics.get("V_f"),
        "sigma0": None
        if sigma0 is None
        else {"sigma_f": sigma0.sigma_f, "sigma_e": sigma0.sigma_e},
    }


def params_record(
    model: str,
    full: FitResult,
    train: FitResult | None,
    pooled: dict[tuple[str, str], PooledScale | None],
    df_rob: int | None,
) -> dict[str, Any]:
    """{model}/params.json: the full-sample fit at the top level (natural parameters, fixed
    coordinates with reasons, certificate) and the train fit under "train" (SPEC 9.5)."""
    record = {"model": model, **fit_record(full, pooled.get((model, "full"))), "df_rob": df_rob}
    if train is not None:
        record["train"] = fit_record(train, pooled.get((model, "train")))
    return record


def load_fit(
    cfg: Config, record: dict[str, Any], model: str, arrays: PanelArrays, sample: str = "full"
) -> tuple[FitResult, PooledScale | None]:
    """Rebuild a fit from its params.json record: the stored parameters, the posterior
    recomputed on the panel, the free mask from the fixed coordinates and the certificate."""
    part = record if sample == "full" else record["train"]
    spec = spec_of(cfg, model, arrays)
    params = from_json(part["params"], spec)
    diagnostics = dict(part["diagnostics"])
    n = int(diagnostics.get("n_days", sample_days(arrays, sample)))
    sigma0 = None
    if part.get("sigma0"):
        sigma0 = PooledScale(
            sigma_f=jnp.asarray(part["sigma0"]["sigma_f"]),
            sigma_e=jnp.asarray(part["sigma0"]["sigma_e"]),
        )
    F, Y = jnp.asarray(arrays.F), jnp.asarray(arrays.Y)
    fit = em.fit_result(params, F, Y, day_mask(arrays.T, n), spec, sigma0, diagnostics)
    names = coordinate_names(spec)
    reasons = {names.index(name): reason for name, reason in part["fixed"].items()}
    mask = np.ones(n_params(spec), dtype=bool)
    mask[list(reasons)] = False
    if part.get("V_f") is not None:
        fit.diagnostics["V_f"] = np.asarray(part["V_f"])
    fit.diagnostics["competitive"] = [
        {"objective": c["objective"], "params": from_json(c["params"], spec),
         "V_f": None if c.get("V_f") is None else np.asarray(c["V_f"])}
        for c in part.get("competitive", [])
    ]  # fmt: skip
    cert = Certificate(**part["certificate"]) if part.get("certificate") else None
    return dataclasses.replace(fit, free=FreeMask(mask, reasons), certificate=cert), sigma0


def _factor_inputs(fit: FitResult, arrays: PanelArrays) -> tuple[Any, Any]:
    """(V_f, mu_f) of SPEC 5.9 without the factor block, held fixed; (None, None) with it."""
    if fit.spec.factor_block:
        return None, None
    n = int(fit.diagnostics.get("n_days", arrays.T))
    mean, cov = moments.factor_moments(
        fit.posterior.gamma, jnp.asarray(arrays.F), day_mask(arrays.T, n)
    )
    return cov, mean


def _boundary(labels: list[moments.Quantity], fixed: dict[str, str]) -> np.ndarray:
    """Rows reported as "boundary": transitions and nu whose coordinate is fixed (SPEC 6.5)."""
    out = np.zeros(len(labels), dtype=bool)
    for i, q in enumerate(labels):
        if q.quantity == "A" and str(q.regime) != q.factor:
            out[i] = f"logit A[{q.regime},{q.factor}]" in fixed
        elif q.quantity in ("nu_f", "nu_e"):
            out[i] = f"logit {q.quantity}[{q.regime}]" in fixed
    return out


def estimates_frame(
    fit: FitResult, arrays: PanelArrays, sigma0: PooledScale | None, terms: int | str
) -> tuple[pd.DataFrame, int | None]:
    """{model}/estimates.csv before the bootstrap: every quantity of SPEC 5 with se_obs (7.1,
    7.3), se_rob (7.2) and se_cond (7.6, B only); se_boot and the interval stay NaN until the
    bootstrap step. Returns the frame and the robust degrees of freedom."""
    spec = fit.spec
    labels = moments.quantity_table(spec, arrays.factor_names, arrays.tickers)
    V_f, mu_f = _factor_inputs(fit, arrays)
    values = np.asarray(moments.quantity_values(fit.params, spec, V_f, mu_f))
    q = len(labels)
    se_obs = np.full(q, np.nan)
    se_rob = np.full(q, np.nan)
    df_rob = None
    info = information.observed_information(fit, arrays, sigma0)
    if info.cov_obs is not None:
        params_of = information.params_of(fit)

        def quantities(e: jax.Array) -> jax.Array:
            return moments.quantity_values(params_of(e), spec, V_f, mu_f)

        G = np.asarray(jax.jacrev(quantities)(info.eta))
        se_obs = np.sqrt(np.maximum(np.einsum("qi,ij,qj->q", G, np.asarray(info.cov_obs), G), 0.0))
        psi = robust.influence(robust.scores(fit, arrays), np.asarray(info.info), G)
        se_rob, df_rob = robust.robust_se(psi, terms)
    se_cond = np.full(q, np.nan)
    cond = np.asarray(information.conditional_se(fit, arrays))
    for i, lab in enumerate(labels):
        if lab.quantity == "alpha":
            se_cond[i] = cond[lab.regime, 0, arrays.tickers.index(lab.ticker)]
        elif lab.quantity == "beta_ff":
            j = arrays.factor_names.index(lab.factor) + 1
            se_cond[i] = cond[lab.regime, j, arrays.tickers.index(lab.ticker)]
    boundary = _boundary(labels, fit.certificate.fixed if fit.certificate else {})
    se_obs[boundary] = np.nan
    se_rob[boundary] = np.nan
    frame = pd.DataFrame(
        {
            "quantity": [lab.quantity for lab in labels],
            "regime": np.array([lab.regime for lab in labels], dtype=np.int64),
            "ticker": [lab.ticker for lab in labels],
            "factor": [lab.factor for lab in labels],
            "estimate": values, "se_obs": se_obs, "se_rob": se_rob, "se_cond": se_cond,
            "se_boot": np.full(q, np.nan), "ci_lo": np.full(q, np.nan), "ci_hi": np.full(q, np.nan),
            "boundary": boundary, "scale_flag": [lab.scale_flag for lab in labels],
        }
    )  # fmt: skip
    for column in ("quantity", "ticker", "factor"):
        frame[column] = frame[column].astype("string")
    return frame, df_rob


def regimes_frame(fit: FitResult, arrays: PanelArrays) -> pd.DataFrame:
    """{model}/regimes.csv: date, split, smoothed, filtered and predicted probabilities per
    regime and the Viterbi path, over the fit's sample (SPEC 9.5)."""
    spec = fit.spec
    n = int(fit.diagnostics.get("n_days", arrays.T))
    F0, Y0, keep = masked_data(jnp.asarray(arrays.F), jnp.asarray(arrays.Y), day_mask(arrays.T, n))
    em_ = emission_logdens(fit.params, F0, Y0, spec)
    log_b = jnp.where(keep[:, None], em_.a + em_.c, 0.0)
    path = np.asarray(hmm.viterbi(jnp.full(spec.K, 1.0 / spec.K), fit.params.A, log_b))[:n]
    post = fit.posterior
    split = np.where(arrays.test_mask[:n], "test", "train")
    frame = pd.DataFrame(
        {"date": pd.Series(arrays.dates[:n]).dt.strftime("%Y-%m-%d"), "split": split}
    )
    for name, probs in (
        ("smoothed", post.gamma),
        ("filtered", post.filtered),
        ("predicted", post.predicted),
    ):
        values = np.asarray(probs)[:n]
        for k in range(spec.K):
            frame[f"{name}_{k}"] = values[:, k]
    frame["viterbi"] = path.astype(np.int64)
    frame["date"] = frame["date"].astype("string")
    frame["split"] = frame["split"].astype("string")
    return frame


def bootstrap_draws(
    fit: FitResult, arrays: PanelArrays, result: boot.BootstrapResult
) -> np.ndarray:
    """(replicates, quantities) of every quantity of SPEC 5 for the aligned replicates;
    without the factor block each replicate's V_f comes from its own posterior on the
    observed factors (SPEC 5.9)."""
    spec = fit.spec
    if not result.replicates:
        return np.zeros((0, len(moments.quantity_table(spec, arrays.factor_names, arrays.tickers))))
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *result.replicates)
    if spec.factor_block:
        return np.asarray(jax.vmap(lambda p: moments.quantity_values(p, spec))(stacked))
    rows = []
    for params in result.replicates:
        rep = em.fit_result(
            params, jnp.asarray(arrays.F), jnp.asarray(arrays.Y),
            day_mask(arrays.T, int(fit.diagnostics.get("n_days", arrays.T))), spec, None,
            fit.diagnostics,
        )  # fmt: skip
        V_f, mu_f = _factor_inputs(rep, arrays)
        rows.append(np.asarray(moments.quantity_values(params, spec, V_f, mu_f)))
    return np.stack(rows)
