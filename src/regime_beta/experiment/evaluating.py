"""The evaluate step behind experiment.run (SPEC 8.2 to 8.10, 9.5): forecasts and their tests,
calibration, beta paths, the RQ1 table, the sensitivity to K, regime diagnostics, the regime
source, composition breaks and the coherence check, all from the fit and bootstrap artifacts."""

from __future__ import annotations

import dataclasses
import itertools
from typing import Any

import numpy as np
import pandas as pd

from regime_beta.config import Config, parse_model_id
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import INIT, SOURCE, key_for
from regime_beta.evaluation import betas, calibration, diagnostics, forecast, selection
from regime_beta.experiment import artifacts, fitting
from regime_beta.inference import bootstrap as boot
from regime_beta.inference import em
from regime_beta.inference.em import FitResult
from regime_beta.model.spec import ModelSpec


def analysis_or_fallback(table: pd.DataFrame, sample: str, cfg: Config) -> tuple[str | None, bool]:
    """(analysis model of the sample, exploratory): the analysis model, else the exploratory
    fit of SPEC 8.1 (K = max(2, min_regimes) on full, 2 on train), else None."""
    rows = table[(table["sample"] == sample) & table["analysis"].astype(bool)]
    if len(rows):
        return str(rows["model"].iloc[0]), False
    k = max(2, cfg.evaluation.min_regimes) if sample == "full" else 2
    fallback = selection.exploratory_fallback(table, sample, k)
    return fallback, fallback is not None


def _train_fits(
    cfg: Config, arrays: PanelArrays, records: dict[str, dict], models: list[str]
) -> dict[str, FitResult]:
    """The train fits of models, and of k1_independent when it is a candidate (benchmark_nu)."""
    extra = ["k1_independent"] if "k1_independent" in records else []
    wanted = list(dict.fromkeys([*models, *extra]))
    return {m: fitting.load_fit(cfg, records[m], m, arrays, "train")[0] for m in wanted}


def benchmark_nu(cfg: Config, arrays: PanelArrays, fits: dict[str, FitResult]) -> float:
    """nu of the rolling t benchmark (SPEC 8.3): nu_e of the K = 1 train fit with independent
    scales. When that fit is not a candidate, or has no nu because the experiment's tails are
    Gaussian, it is fitted for this purpose as SPEC 8.3 says: the experiment's K = 1 model with
    independent t scales, on train, with that candidate's key. Under ablation_gaussian this is
    exactly the default experiment's k1_independent train fit, so the benchmark is unchanged."""
    single = fits.get("k1_independent")
    if single is None or not single.spec.has_nu_e:
        model = dataclasses.replace(cfg.model, scale_links=("independent",), tails="t")
        spec = ModelSpec.from_config(model, 1, "independent", arrays.Y.shape[1], arrays.F.shape[1])
        key = key_for(cfg.estimation.seed, INIT, 1, 0, 1)
        single = em.fit(arrays, spec, cfg.estimation, key, n_days=arrays.n_train)
    return float(np.asarray(single.params.nu_e)[0])


def forecasts(
    cfg: Config, arrays: PanelArrays, table: pd.DataFrame, records: dict[str, dict]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Any], dict[str, Any]]:
    """Scores, tests and calibration of every forecaster of SPEC 8.3 (RQ3)."""
    m_train, exploratory = analysis_or_fallback(table, "train", cfg)
    needed = [] if m_train is None else [m_train, f"k1_{parse_model_id(m_train)[1]}"]
    fits = _train_fits(cfg, arrays, records, needed)
    nu = benchmark_nu(cfg, arrays, fits)
    found = forecast.build_forecasters(cfg, arrays, fits, m_train, exploratory, nu)
    dates = pd.Series(arrays.dates.astype("datetime64[D]")).dt.strftime("%Y-%m-%d").to_numpy()
    frames = []
    for fc in found:
        cs = fc.conditional_scores(arrays)
        js = fc.joint_scores(arrays) if hasattr(fc, "joint_scores") else np.full(arrays.T, np.nan)
        days = np.isfinite(cs)
        frames.append(
            pd.DataFrame(
                {"date": dates[days], "forecaster": fc.name, "CS": cs[days], "JS": js[days]}
            )
        )
    scores = pd.concat(frames, ignore_index=True)
    names = [fc.name for fc in found]
    window = cfg.evaluation.rolling_window
    primary = [p for p in forecast.primary_pairs(window) if set(p) <= set(names)]
    secondary = [
        p for p in itertools.combinations(names, 2) if p not in primary and p[::-1] not in primary
    ]
    tests = forecast.compare(scores, primary + secondary, cfg)
    pits = {fc.name: fc.marginal_pits(arrays) for fc in found}
    ev = cfg.evaluation
    calib = calibration.calibration_table(
        pits, arrays.tickers, ev.calibration_level, ev.calibration_lags
    )
    origins = {fc.name: fc.origins for fc in found if fc.origins}
    info = {"m_train": m_train, "exploratory": exploratory, "origins": origins, "pits": pits}
    return scores, tests, calib, found, info


def candidate_scores(
    cfg: Config, arrays: PanelArrays, table: pd.DataFrame, records: dict[str, dict]
) -> pd.DataFrame:
    """Rows of oos/candidates.csv: the out-of-sample score of every candidate reported next
    to BIC (SPEC 8.1, 8.11). Each candidate's train fit, frozen, scores the test days with one
    forward pass, as hmm_frozen does (SPEC 8.3): mean conditional and joint log score per
    day. Reporting only; no decision uses it."""
    rows = []
    for model in sorted(set(table.loc[table["sample"] == "train", "model"])):
        if model not in records:
            continue
        fit = fitting.load_fit(cfg, records[model], model, arrays, "train")[0]
        fc = forecast.HMMForecaster(model, fit.spec, [(arrays.n_train, arrays.T, fit.params)])
        cs = fc.conditional_scores(arrays)[arrays.n_train :]
        js = fc.joint_scores(arrays)[arrays.n_train :]
        rows.append(
            {"model": model, "K": fit.spec.K, "scale_link": fit.spec.scale_link,
             "n": int(np.isfinite(cs).sum()), "mean_cs": float(np.nanmean(cs)),
             "mean_js": float(np.nanmean(js))}
        )  # fmt: skip
    frame = pd.DataFrame(rows, columns=["model", "K", "scale_link", "n", "mean_cs", "mean_js"])
    for column in ("model", "scale_link"):
        frame[column] = frame[column].astype("string")
    return frame


def _agreement(estimates: pd.DataFrame) -> dict[str, Any]:
    """se_rob / se_obs (and se_obs / se_boot when bootstrapped) over loadings (SPEC 7.7)."""
    load = estimates[estimates["quantity"] == "beta_ff"]
    if not len(load):
        return {}
    se_boot = load["se_boot"].to_numpy()
    if np.isfinite(se_boot).all():
        return boot.diagnostics(load["se_obs"].to_numpy(), load["se_rob"].to_numpy(), se_boot)
    ratio = load["se_rob"].to_numpy() / load["se_obs"].to_numpy()
    return {"rob_obs_median": float(np.nanmedian(ratio)),
            "misspecification": bool(np.nanmedian(ratio) > 1.1)}  # fmt: skip


def model_diagnostics(
    cfg: Config, arrays: PanelArrays, model: str, fit: FitResult, estimates: pd.DataFrame
) -> dict[str, Any]:
    """{model}/diagnostics.json (SPEC 8.9, 9.5); regime_source is set for M_A only."""
    diag = diagnostics.regime_diagnostics(fit, arrays)
    durations = estimates[estimates["quantity"] == "duration"]
    path = cfg.results_dir / model / "bootstrap.json"
    best = selection.secondary_contrasts(fit.params, fit.spec, fit.diagnostics.get("V_f"))
    sensitivity = []
    for c in fit.diagnostics.get("competitive", []):
        contrasts = selection.secondary_contrasts(c["params"], fit.spec, c.get("V_f"))
        gap = float(np.max(np.abs(contrasts - best)))
        sensitivity.append(
            {"objective": c["objective"], "contrasts": contrasts, "max_abs_difference": gap}
        )
    episodes = diagnostics.episode_table(fit, arrays, cfg.evaluation.episodes)
    return {
        "model": model,
        "occupancy": diag["occupancy"],
        "viterbi_share": diag["viterbi_share"],
        "durations": {"estimate": diag["durations"], "se_rob": durations["se_rob"].tolist()},
        "app": diag["app"],
        "entropy": diag["entropy"],
        "episodes": episodes.to_dict("records"),
        "ridge_influence": fit.certificate.ridge_influence if fit.certificate else None,
        "bootstrap": artifacts.read_json(path) if path.exists() else None,
        "agreement": _agreement(estimates),
        "regime_source": None,
        "optimum_sensitivity": sensitivity,
    }


def evaluate_models(
    cfg: Config, arrays: PanelArrays, table: pd.DataFrame, records: dict[str, dict]
) -> dict[str, Any]:
    """RQ1, the sensitivity to K, diagnostics, regime source, breaks and coherence."""
    out, ev = cfg.results_dir, cfg.evaluation
    full = {m: fitting.load_fit(cfg, records[m], m, arrays)[0] for m in records}
    estimates = {m: artifacts.read_csv(out / m / "estimates.csv") for m in records}
    for frame in estimates.values():
        for column in ("quantity", "ticker", "factor"):
            frame[column] = frame[column].fillna("").astype("string")
    m_a, exploratory = analysis_or_fallback(table, "full", cfg)
    rq1 = None
    if m_a is not None and (out / m_a / "bootstrap.parquet").exists():
        draws = pd.read_parquet(out / m_a / "bootstrap.parquet").to_numpy()
        df_rob = int(records[m_a].get("df_rob") or 1)
        decisions = betas.rq1_decisions(
            estimates[m_a], draws, df_rob, ev.primary_family, ev.sesoi, ev.alpha
        )
        rq1 = betas.rq1_table(decisions, ev.primary_family, ev.alpha, ev.fdr_q)
        rq1["exploratory"] = exploratory
    full_rows = table[table["sample"] == "full"].set_index("model")
    star = full_rows.index[full_rows["selected"].astype(bool)]
    sens = None
    if m_a is not None:
        df_robs = {m: int(r.get("df_rob") or 0) for m, r in records.items()}
        eligible = full_rows["eligible"].astype(bool).to_dict()
        selected = str(star[0]) if len(star) else ""
        sens = betas.k_sensitivity(
            full, estimates, eligible, selected, m_a, ev.primary_family, df_robs
        )
    per_model = {m: model_diagnostics(cfg, arrays, m, full[m], estimates[m]) for m in records}
    factor_path = None
    if m_a is not None:
        fit = full[m_a]
        key = key_for(cfg.estimation.seed, SOURCE, fit.spec.K, 0)
        source, factor_path = diagnostics.regime_source(fit, arrays, cfg.estimation, key)
        per_model[m_a]["regime_source"] = source
        single = f"k1_{fit.spec.scale_link}"
        if single in full:
            check = diagnostics.coherence(fit, full[single], arrays.tickers, arrays.F)
            per_model[m_a]["coherence"] = check.to_dict("records")
    breaks = diagnostics.composition_breaks(arrays, ev.composition_events, factor_path)
    return {"m_a": m_a, "exploratory": exploratory, "rq1": rq1, "k_sensitivity": sens,
            "diagnostics": per_model, "breaks": breaks, "fits": full}  # fmt: skip


def beta_path_frame(fit: FitResult, arrays: PanelArrays, window: int) -> pd.DataFrame:
    """{model}/beta_paths.parquet: the paths of SPEC 5.6 and the rolling OLS loading of 5.7."""
    frame = betas.beta_paths(fit, arrays)
    n = int(fit.diagnostics.get("n_days", arrays.T))
    frame["rolling_ols_loading"] = betas.rolling_ols_loading(arrays, window)[:n].reshape(-1)
    days = frame["date"].to_numpy().astype("datetime64[D]")
    frame["date"] = pd.Series(days).dt.strftime("%Y-%m-%d").to_numpy()
    return frame


def path_comparisons(cfg: Config, arrays: PanelArrays, found: list[Any]) -> list[dict[str, Any]]:
    """SPEC 8.7 for the highlighted sectors: the filtered loading of M_A_train (frozen) against
    the rolling OLS loading over the test period."""
    frozen = [fc for fc in found if fc.name == "hmm_frozen"]
    if not frozen:
        return []
    regime = frozen[0].market_beta_path(arrays, "filtered")
    rolling = betas.rolling_ols_loading(arrays, cfg.evaluation.rolling_window)
    test = arrays.test_mask
    out = []
    for ticker in cfg.report.highlight:
        i = arrays.tickers.index(ticker)
        out.append({"ticker": ticker, **betas.path_comparison(regime[test, i], rolling[test, i])})
    return out


def pit_frame(arrays: PanelArrays, pits: dict[str, np.ndarray]) -> pd.DataFrame:
    """oos/pits.parquet: date, forecaster, ticker and PIT on every scored test day, so the
    report draws the PIT histograms from artifacts alone."""
    dates = pd.Series(arrays.dates.astype("datetime64[D]")).dt.strftime("%Y-%m-%d").to_numpy()
    frames = []
    for name, pit in pits.items():
        for i, ticker in enumerate(arrays.tickers):
            days = np.isfinite(pit[:, i])
            frames.append(pd.DataFrame(
                {"date": dates[days], "forecaster": name, "ticker": ticker, "pit": pit[days, i]}
            ))  # fmt: skip
    return pd.concat(frames, ignore_index=True)
