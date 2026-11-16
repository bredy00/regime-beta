"""The exploratory steps behind `regime-beta extend` and `regime-beta health` (owner request of
2026-11-16; not pre-registered).

Both write to results/<experiment>_extensions/, beside results/<experiment>/, so the
pre-registered artifacts and their checksums never change. extend refuses inputs from another
data_id or config, like every pipeline step, and writes its own checksums.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd

from regime_beta.config import Config
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import EXTENSION, key_for
from regime_beta.data.panel import data_id, load_panel, to_arrays
from regime_beta.evaluation import forecast
from regime_beta.experiment import artifacts, fitting
from regime_beta.experiment.evaluating import analysis_or_fallback
from regime_beta.experiment.schemas import CSV_COLUMNS, JSON_KEYS, validate_frame, validate_keys
from regime_beta.extensions import backtests, health, network, propagator, td, wasserstein
from regime_beta.extensions.settings import (
    TD_BOOT,
    TD_GAMMAS,
    TD_LAMBDA,
    W_HORIZONS,
    W_SIMULATIONS,
    W_WINDOW,
)
from regime_beta.inference.em import FitResult
from regime_beta.model import moments, simulate
from regime_beta.model.likelihood import posterior


def extension_dir(cfg: Config) -> Path:
    """results/<experiment>_extensions/"""
    return cfg.results_dir.parent / f"{cfg.name}_extensions"


def _load(cfg: Config) -> tuple[PanelArrays, str]:
    panel = load_panel(cfg.processed_dir)
    return to_arrays(panel, cfg.data), data_id(panel)


def _pit_arrays(path: Path, arrays: PanelArrays) -> dict[str, np.ndarray]:
    """oos/pits.parquet as (T, N) arrays per forecaster, NaN where no PIT exists."""
    frame = pd.read_parquet(path)
    dates = pd.Series(arrays.dates.astype("datetime64[D]")).dt.strftime("%Y-%m-%d")
    out = {}
    for name, part in frame.groupby("forecaster", sort=True):
        wide = part.pivot(index="date", columns="ticker", values="pit")
        out[str(name)] = wide.reindex(index=dates, columns=list(arrays.tickers)).to_numpy()
    return out


def _market(fit: FitResult, arrays: PanelArrays) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Market mean and variance per regime, and the market's mixture components."""
    spec = fit.spec
    if spec.factor_block:
        m = np.asarray(fit.params.mu)[:, 0]
        v = np.asarray(moments.covariances(fit.params, spec)[0])[:, 0, 0]
        return m, v, wasserstein.market_components(fit.params, spec)
    n = int(fit.diagnostics.get("n_days", arrays.T))
    mask = jnp.asarray(np.arange(arrays.T) < n, dtype=jnp.float64)
    mu_f, V_f = moments.factor_moments(fit.posterior.gamma, jnp.asarray(arrays.F), mask)
    comps = wasserstein.market_components(fit.params, spec, np.asarray(mu_f), np.asarray(V_f))
    return np.asarray(mu_f)[:, 0], np.asarray(V_f)[:, 0, 0], comps


def _td_rows(sample: str, x: np.ndarray, r: np.ndarray, A: np.ndarray, v: np.ndarray,
             m: np.ndarray, seed: int) -> tuple[list[dict], list[dict]]:  # fmt: skip
    rows, summary = [], []
    for i, gamma in enumerate(TD_GAMMAS):
        key = key_for(seed, EXTENSION, 4, int(sample == "test"), i)
        check = td.td_check(x, r, A, v + m**2, gamma, key, TD_BOOT, TD_LAMBDA)
        summary.append({"sample": sample, "gamma": gamma, "p_value": check["p_value"],
                        "wald": check["wald"], "n": check["n"]})  # fmt: skip
        for k in range(len(check["w_model"])):
            rows.append({
                "sample": sample, "gamma": gamma, "regime": k,
                "w_model": check["w_model"][k], "w_lstd0": check["w_lstd0"][k],
                "w_lstd_lambda": check["w_lstd_lambda"][k], "se_lstd0": check["se_lstd0"][k],
                "ratio": check["ratio"][k], "p_value": check["p_value"],
            })  # fmt: skip
    return rows, summary


def extend(cfg: Config) -> Path:
    """Backtests, network modulators, volatility propagators, Wasserstein mean reversion and
    TD checks for M_A (full sample) and M_A_train (frozen, on the test days)."""
    started = time.perf_counter()
    arrays, did = _load(cfg)
    artifacts.check_inputs(cfg, "evaluate", did)
    res, out = cfg.results_dir, extension_dir(cfg)
    seed = cfg.estimation.seed
    table = artifacts.read_csv(res / "selection.csv")
    records = {m: artifacts.read_json(res / m / "params.json") for m in sorted(set(table["model"]))}
    m_a, _ = analysis_or_fallback(table, "full", cfg)
    m_train, _ = analysis_or_fallback(table, "train", cfg)
    summary: dict[str, Any] = {"analysis_model": m_a, "train_model": m_train, "data_id": did,
                               "spectral": {}, "wasserstein": {}, "td": []}  # fmt: skip
    pits = _pit_arrays(res / "oos" / "pits.parquet", arrays)
    artifacts.write_csv(out / "backtests.csv", backtests.backtest_table(pits, arrays.tickers))
    td_rows: list[dict] = []
    r_mkt = np.asarray(arrays.F[:, 0], dtype=np.float64)
    if m_train is not None:
        train, _ = fitting.load_fit(cfg, records[m_train], m_train, arrays, "train")
        W = cfg.evaluation.rolling_window
        frozen = forecast.HMMForecaster(
            "hmm_frozen", train.spec, [(arrays.n_train, arrays.T, train.params)]
        )
        betas = {"hmm_frozen": frozen.market_beta_path(arrays, "predicted"),
                 f"ols{W}": forecast.OLSForecaster(f"ols{W}", W, None).market_beta_path(
                     arrays, "predicted")}  # fmt: skip
        hedge = backtests.hedge_backtest(
            arrays.Y, r_mkt, betas, arrays.test_mask, f"ols{W}", key_for(seed, EXTENSION, 1),
            tickers=arrays.tickers,
        )  # fmt: skip
        artifacts.write_csv(out / "hedge.csv", hedge)
        filtered = np.asarray(
            posterior(
                train.params, jnp.asarray(arrays.F), jnp.asarray(arrays.Y), train.spec
            ).filtered
        )
        A_train = np.asarray(train.params.A)
        m, v, _ = _market(train, arrays)
        prop = propagator.propagator_backtest(r_mkt, filtered, A_train, m, v, arrays.n_train)
        artifacts.write_csv(out / "propagator.csv", prop)
        summary["spectral"]["train"] = propagator.spectral(A_train)
        start = arrays.n_train - 1
        rows, tds = _td_rows("test", filtered[start:], r_mkt[start:] ** 2, A_train, v, m, seed)
        td_rows += rows
        summary["td"] += tds
    if m_a is not None:
        fit, sigma0 = fitting.load_fit(cfg, records[m_a], m_a, arrays)
        artifacts.write_csv(
            out / "network.csv",
            network.network_table(fit, arrays, sigma0, cfg.inference.robust_terms),
        )
        A = np.asarray(fit.params.A)
        m, v, comps = _market(fit, arrays)
        summary["spectral"]["full"] = propagator.spectral(A)
        summary["impulse_responses"] = {
            "horizons": list(W_HORIZONS),
            "by_start_regime": propagator.impulse_responses(A, m, v, W_HORIZONS).tolist(),
        }
        K = fit.spec.K
        curves = {
            f"start_regime_{k}": wasserstein.reversion_curve(np.eye(K)[k], A, comps, W_HORIZONS)
            for k in (0, K - 1)
        }
        wass: dict[str, Any] = {
            "horizons": list(W_HORIZONS),
            "curves": {name: c.tolist() for name, c in curves.items()},
            "half_lives": {
                name: wasserstein.curve_half_life(W_HORIZONS, c) for name, c in curves.items()
            },  # fmt: skip
        }
        if fit.spec.factor_block:
            keys = [key_for(seed, EXTENSION, 2, i) for i in range(W_SIMULATIONS)]

            def simulate_market(key: object, fit: FitResult = fit) -> np.ndarray:
                return np.asarray(simulate.simulate(fit.params, fit.spec, arrays.T, key)[0][:, 0])

            wass["check"] = wasserstein.reversion_check(r_mkt, simulate_market, keys, W_WINDOW)
        summary["wasserstein"] = wass
        n = int(fit.diagnostics.get("n_days", arrays.T))
        x = np.asarray(fit.posterior.filtered)[:n]
        rows, tds = _td_rows("full", x, r_mkt[:n] ** 2, A, v, m, seed)
        td_rows += rows
        summary["td"] += tds
    if td_rows:
        frame = pd.DataFrame(td_rows)
        frame["sample"] = frame["sample"].astype("string")
        artifacts.write_csv(out / "td.csv", frame)
    artifacts.write_json(out / "extensions.json", summary)
    artifacts.write_json(
        out / "inputs" / "extend.json",
        {"step": "extend", "data_id": did, "config_hash": cfg.config_hash,
         "version": artifacts.package_version()},
    )  # fmt: skip
    (out / "timings.json").write_text(
        json.dumps({"extend_seconds": time.perf_counter() - started}) + "\n", encoding="ascii"
    )
    artifacts.write_checksums(out)
    print(f"extend: {out.as_posix()} (M_A {m_a or 'none'}, M_A_train {m_train or 'none'})")
    return out


def artifact_checks(results: Path) -> list[health.Check]:
    """Contracts of every CSV and JSON artifact, the checksums and the inputs of a run."""
    if not results.exists():
        return []
    problems: list[str] = []
    for path in sorted(results.rglob("*")):
        key = artifacts.contract_key(path)
        if path.suffix == ".csv" and key in CSV_COLUMNS:
            problems += [
                f"{path.name}: {p}"
                for p in validate_frame(artifacts.read_csv(path), CSV_COLUMNS[key])
            ]
        elif path.suffix == ".json" and key in JSON_KEYS:
            problems += [
                f"{path.name}: {p}"
                for p in validate_keys(artifacts.read_json(path), JSON_KEYS[key])
            ]
    status = "PASS" if not problems else "FAIL"
    value = "all valid" if not problems else "; ".join(problems)[:160]
    checks = [
        health.Check("artifacts", f"contracts in {results.name}", status, value, "valid", 0.0)
    ]
    if (results / artifacts.CHECKSUMS).exists():
        changed = artifacts.verify_checksums(results)
        checks.append(health.Check("artifacts", f"checksums of {results.name}",
                                   "PASS" if not changed else "FAIL",
                                   "match" if not changed else ", ".join(changed)[:160],
                                   "no change", 0.0))  # fmt: skip
    inputs = sorted((results / "inputs").glob("*.json")) if (results / "inputs").exists() else []
    seen = {
        (artifacts.read_json(p)["data_id"], artifacts.read_json(p)["config_hash"]) for p in inputs
    }
    if inputs:
        checks.append(health.Check("artifacts", f"inputs of {results.name}",
                                   "PASS" if len(seen) == 1 else "FAIL",
                                   f"{len(inputs)} steps, {len(seen)} data/config pair(s)",
                                   "one pair", 0.0))  # fmt: skip
    return checks


def health_step(cfg: Config) -> tuple[Path, pd.DataFrame]:
    """Every health check, plus the artifact checks of this experiment's results; writes
    health.csv beside the results and prints the table."""
    frame = health.run_health(cfg, Path.cwd())
    extra = artifact_checks(cfg.results_dir) + artifact_checks(extension_dir(cfg))
    if extra:
        frame = pd.concat([frame, health.as_frame(extra)], ignore_index=True)
    out = extension_dir(cfg)
    artifacts.write_csv(out / "health.csv", frame)
    for row in frame.itertuples(index=False):
        print(f"[{row.status}] {row.area}: {row.name} - {row.value}"
              .encode("ascii", errors="replace").decode("ascii"))  # fmt: skip
    return out / "health.csv", frame
