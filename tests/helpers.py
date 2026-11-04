"""Shared test helpers: keyed draws and random valid parameters (no np.random, SPEC 9.6)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from regime_beta.config import Config, EstimationConfig, load_config
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import INIT, TEST, key_for
from regime_beta.inference import em
from regime_beta.model import simulate
from regime_beta.model.params import Params
from regime_beta.model.spec import ModelSpec

EMPTY = jnp.zeros((0,))
GOLDEN = Path(__file__).resolve().parent / "golden"
GOLDEN_SEED = 20261104
GOLDEN_DAYS = 500
GOLDEN_LINKS = ("independent", "shared")
GOLDEN_ESTIMATION = {"n_short": 16, "n_long": 4}  # default settings otherwise


def draws(seed: int, shape: tuple[int, ...], *ids: int) -> np.ndarray:
    return np.asarray(jax.random.normal(key_for(seed, TEST, *ids), shape), dtype=np.float64)


def uniforms(seed: int, shape: tuple[int, ...], *ids: int) -> np.ndarray:
    return np.asarray(jax.random.uniform(key_for(seed, TEST, *ids), shape), dtype=np.float64)


def spd(seed: int, d: int, *ids: int, scale: float = 1.0) -> np.ndarray:
    a = draws(seed, (d, d), *ids)
    return scale * (a @ a.T / d + np.eye(d))


def transition_matrix(seed: int, k: int, stay: float = 0.95) -> np.ndarray:
    if k == 1:
        return np.ones((1, 1))
    off = uniforms(seed, (k, k), 99) + 0.1
    np.fill_diagonal(off, 0.0)
    off = (1 - stay) * off / off.sum(axis=1, keepdims=True)
    return off + stay * np.eye(k)


def random_params(spec: ModelSpec, seed: int = 0) -> Params:
    """Valid parameters for any configuration, regimes ordered by market variance."""
    k, n, f = spec.K, spec.N, spec.F
    scales = np.linspace(0.6, 2.0, k)  # market variance grows with the regime index
    mu = (draws(seed, (k, f), 1) * 0.05) if spec.factor_block else None
    sigma_f = (
        np.stack([spd(seed, f, 2, j, scale=scales[j]) for j in range(k)])
        if spec.factor_block
        else None
    )
    if spec.residual_cov == "full":
        sigma_e = np.stack([spd(seed, n, 3, j, scale=0.5) for j in range(k)])
    else:
        sigma_e = np.stack([np.diag(0.3 + uniforms(seed, (n,), 3, j)) for j in range(k)])
    b = draws(seed, (k, f + 1, n), 4) * 0.3
    b[:, 1, :] += 1.0  # market loadings near one
    nu_f = 4.0 + 8.0 * uniforms(seed, (k,), 5) if spec.has_nu_f else None
    nu_e = 4.0 + 8.0 * uniforms(seed, (k,), 6) if spec.has_nu_e else None
    return Params(
        A=jnp.asarray(transition_matrix(seed, k)),
        mu=jnp.asarray(mu) if mu is not None else EMPTY,
        sigma_f=jnp.asarray(sigma_f) if sigma_f is not None else EMPTY,
        nu_f=jnp.asarray(nu_f) if nu_f is not None else EMPTY,
        B=jnp.asarray(b),
        sigma_e=jnp.asarray(sigma_e),
        nu_e=jnp.asarray(nu_e) if nu_e is not None else EMPTY,
    )


CONFIGURATIONS = {
    "default, independent scales": {"scale_link": "independent"},
    "default, shared scale": {"scale_link": "shared"},
    "factor block off": {"factor_block": False},
    "diagonal residual covariance, independent scales": {"residual_cov": "diag"},
    "Gaussian tails": {"tails": "gaussian"},
}
# SPEC 4.6, N = 11 and F = 5, K = 1 to 4
PARAMETER_TABLE = {
    "default, independent scales": (154, 310, 468, 628),
    "default, shared scale": (153, 308, 465, 624),
    "factor block off": (133, 268, 405, 544),
    "diagonal residual covariance, independent scales": (99, 200, 303, 408),
    "Gaussian tails": (152, 306, 462, 620),
}


def golden_estimation() -> EstimationConfig:
    return replace(load_config("configs/default.toml").estimation, **GOLDEN_ESTIMATION)


def golden_panel(link: str) -> PanelArrays:
    """The committed simulated panel of T43 for one scale link: columns f0, f1, a, b, c."""
    data = np.loadtxt(GOLDEN / f"panel_{link}.csv", delimiter=",", skiprows=1)
    days = data.shape[0]
    dates = np.arange(days).astype("datetime64[D]")
    no_test = np.zeros(days, dtype=bool)
    return PanelArrays(dates, data[:, :2], data[:, 2:], no_test, ("f0", "f1"), ("a", "b", "c"))


def golden_fit(panel: PanelArrays, link: str) -> em.FitResult:
    """K = 1, then K = 2 with the K = 1 fit for its split candidates (SPEC 6.3, T43)."""
    est = golden_estimation()
    link_id = GOLDEN_LINKS.index(link)
    previous = None
    for k in (1, 2):
        spec = ModelSpec(K=k, N=3, F=2, scale_link=link)
        previous = em.fit(
            panel, spec, est, key_for(est.seed, INIT, k, link_id, 0), previous=previous
        )
    return previous


def panel_of(f: jnp.ndarray, y: jnp.ndarray) -> PanelArrays:
    days = f.shape[0]
    dates = np.arange(days).astype("datetime64[D]")
    return PanelArrays(
        dates, np.asarray(f), np.asarray(y), np.zeros(days, bool), ("f0", "f1"), ("a", "b", "c")
    )


def simulated(spec: ModelSpec, days: int, seed: int) -> tuple[jnp.ndarray, jnp.ndarray, np.ndarray]:
    truth = random_params(spec, seed=seed)
    f, y, s = simulate.simulate(truth, spec, days, key_for(seed, TEST, 1))
    return f, y, np.asarray(s)


def smoke_config(root: Path) -> Config:
    """configs/smoke.toml with every data, results and figures path inside root."""
    from regime_beta.config import load_config

    base = load_config("configs/smoke.toml")
    data = replace(base.data, processed_dir=root / "processed", raw_dir=root / "raw")
    report = replace(base.report, results_dir=root / "results", figures_dir=root / "figures")
    return replace(base, data=data, report=report)


def write_synthetic_panel(cfg: Config, seed: int, K: int = 2) -> PanelArrays:
    """A panel with the shape, dates and split of cfg, simulated from random K-regime
    parameters with a fixed key, saved where cfg.processed_dir points (SPEC 11, T39)."""
    import pandas as pd

    from regime_beta.data.panel import data_id, save_panel, to_arrays

    data = cfg.data
    dates = pd.bdate_range(data.start, data.end, name="date")
    spec = ModelSpec(K=K, N=len(data.tickers), F=len(data.factors))
    f, y, _ = simulate.simulate(
        random_params(spec, seed=seed), spec, len(dates), key_for(seed, TEST, 9)
    )
    panel = pd.DataFrame(index=dates)
    panel["split"] = np.where(dates >= pd.Timestamp(data.test_start), "test", "train")
    for j, name in enumerate(data.factors):
        panel[name] = np.asarray(f, dtype=np.float64)[:, j]
    panel["RF"] = 0.005
    for i, name in enumerate(data.tickers):
        panel[name] = np.asarray(y, dtype=np.float64)[:, i]
    meta = {
        "data_id": data_id(panel),
        "raw_sha256": {"etf_prices": "0" * 64, "french_factors": "0" * 64},
    }
    save_panel(panel, meta, cfg.processed_dir)
    return to_arrays(panel, data)


REALISTIC = Path(__file__).resolve().parent / "fixtures" / "realistic.json"


def realistic_design(K: int) -> tuple[ModelSpec, Params, dict]:
    """(spec, parameters, record) of the realistic K = 3 or K = 4 design of the slow parts of
    T45 and T48: the real fits exported by tests/fixtures/make_realistic.py (the owner's
    decision of 2026-11-04). REGIME_BETA_REALISTIC may name another file, for dry runs before
    the real fit exists. Skips the test while there is no such file."""
    import json
    import os

    import pytest

    from regime_beta.config import parse_model_id
    from regime_beta.model.params import from_json

    path = Path(os.environ.get("REGIME_BETA_REALISTIC") or REALISTIC)
    if not path.exists():
        pytest.skip(
            "needs tests/fixtures/realistic.json: run tests/fixtures/make_realistic.py after "
            "the first real fit (realistic designs come from the real fit)"
        )
    record = json.loads(path.read_text(encoding="ascii"))
    entry = record[f"k{K}"]
    k, link = parse_model_id(entry["model"])
    model = load_config("configs/default.toml").model
    spec = ModelSpec.from_config(model, k, link, len(record["tickers"]), len(record["factors"]))
    return spec, from_json(entry["params"], spec), record
