"""Column and key contracts of the artifacts (SPEC 9.5).

A later stage may add columns or keys but never remove or change one listed here; the
end-to-end test validates every artifact a run writes against these contracts (SPEC 11, T39).
Column kinds: "str", "int", "float", "bool", "date". "{model}" stands for a model id,
"{step}" for a pipeline step (fit, bootstrap, evaluate, report), and regime-indexed column
groups such as smoothed_0, smoothed_1, ... are checked by the writer, not listed here.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

CSV_COLUMNS: dict[str, dict[str, str]] = {
    "selection.csv": {
        "model": "str", "K": "int", "scale_link": "str", "sample": "str", "n_params": "int",
        "loglik": "float", "objective": "float", "aic": "float", "bic": "float", "icl": "float",
        "entropy": "float", "bic_weight": "float", "certified": "bool", "reliable": "bool",
        "answer_stable": "bool", "eligible": "bool", "reason": "str", "grad_max_abs": "float",
        "eig_min": "float", "condition": "float", "n_fixed": "int", "best_hits": "int",
        "n_degenerate": "int", "n_competitive": "int", "answer_spread": "float",
        "selected": "bool", "analysis": "bool", "analysis_status": "str",
    },
    "{model}/estimates.csv": {
        "quantity": "str", "regime": "int", "ticker": "str", "factor": "str",
        "estimate": "float", "se_obs": "float", "se_rob": "float", "se_cond": "float",
        "se_boot": "float", "ci_lo": "float", "ci_hi": "float", "boundary": "bool",
        "scale_flag": "bool",
    },
    "{model}/regimes.csv": {"date": "date", "split": "str", "viterbi": "int"},
    "{model}/rq1.csv": {
        "family": "str", "ticker": "str", "quantity": "str", "estimate": "float",
        "null": "float", "alternative": "str", "se_obs": "float", "se_rob": "float",
        "df_rob": "int", "se_boot": "float", "half_width": "float", "p_boot": "float",
        "p_boot_mcse": "float", "p_rob": "float", "p_dec": "float", "p_adjusted": "float",
        "rejected": "bool", "fragile": "bool", "p_equiv_boot": "float", "p_equiv_rob": "float",
        "p_equiv": "float", "p_equiv_adjusted": "float", "equivalent": "bool",
        "classification": "str", "exclusion_bound": "float",
    },
    "oos/tests.csv": {
        "family": "str", "forecaster_a": "str", "forecaster_b": "str", "n": "int",
        "mean_diff": "float", "p_adjusted": "float",
        "ewc_t": "float", "ewc_terms": "int", "p_ewc": "float", "p_sb": "float",
        "p_decision": "float", "nw_t": "float", "nw_lag": "int", "p_nw": "float",
        "influence_share": "float", "p_decision_ex_episodes": "float",
    },
    "composition_breaks.csv": {
        "event": "str", "date": "date", "ticker": "str", "n_before": "int", "n_after": "int",
        "regimes": "int", "wald_f": "float", "df_num": "int", "df_den": "int", "p_value": "float",
        "p_bh": "float", "shift_market_loading": "float", "events_in_regression": "int",
        "identified": "bool", "n_placebo": "int", "placebo_reject_share": "float",
        "placebo_percentile": "float",  # amendment A2
    },
    "k_sensitivity.csv": {
        "model": "str", "K": "int", "scale_link": "str", "eligible": "bool", "selected": "bool",
        "analysis": "bool", "family": "str", "ticker": "str", "quantity": "str",
        "estimate": "float", "se_obs": "float", "se_rob": "float", "df_rob": "int",
    },
    "oos/candidates.csv": {
        "model": "str", "K": "int", "scale_link": "str", "n": "int", "mean_cs": "float",
        "mean_js": "float",
    },
    "oos/calibration.csv": {
        "forecaster": "str", "ticker": "str", "n": "int", "level": "float", "coverage": "float",
        "n_outside": "int", "p_kupiec": "float", "lb_lags": "int", "lb_stat": "float",
        "p_ljung_box_sq": "float",
    },
    # exploratory extensions (results/<experiment>_extensions/, not pre-registered)
    "backtests.csv": {
        "forecaster": "str", "ticker": "str", "tail": "str", "level": "float", "n": "int",
        "hits": "int", "rate": "float", "p_pof": "float", "p_ind": "float", "p_ks": "float",
        "es_u": "float", "p_es": "float", "p_cc": "float", "p_dq": "float",
        "necessary_ok": "bool", "joint_ok": "bool",
    },
    "hedge.csv": {
        "forecaster": "str", "reference": "str", "ticker": "str", "n": "int", "mse": "float",
        "mse_reference": "float", "mse_ratio": "float", "p_ewc": "float", "p_sb": "float",
        "p_decision": "float",
    },
    "network.csv": {
        "quantity": "str", "regime": "int", "ticker": "str", "estimate": "float",
        "se_obs": "float", "se_rob": "float", "scale_flag": "bool",
    },
    "propagator.csv": {
        "horizon": "int", "n": "int", "mz_intercept": "float", "mz_slope": "float",
        "se_slope": "float", "p_mz": "float", "bench_slope": "float", "p_mz_bench": "float",
        "qlike_model": "float", "qlike_bench": "float",
    },
    "td.csv": {
        "sample": "str", "gamma": "float", "regime": "int", "w_model": "float",
        "w_lstd0": "float", "w_lstd_lambda": "float", "se_lstd0": "float", "ratio": "float",
        "p_value": "float",
    },
    "health.csv": {
        "area": "str", "name": "str", "status": "str", "value": "str", "threshold": "str",
        "seconds": "float",
    },
}  # fmt: skip

JSON_KEYS: dict[str, tuple[str, ...]] = {
    "manifest.json": (
        "schema_version", "config", "config_hash", "data_id", "panel_meta", "versions",
        "platform", "git_commit",
    ),
    "{model}/params.json": ("schema_version", "model", "params", "fixed", "certificate"),
    # n_objective_not_finite (2026-11-24) is written by every bootstrap since; it joins this
    # tuple once R4 has rewritten the bootstrap.json files made before it
    "{model}/bootstrap.json": (
        "schema_version", "model", "n_requested", "n_excluded", "n_relabelled",
        "excluded_share", "excluded_flag", "excluded_reasons", "iterations_median",
        "iterations_max",
    ),
    "{model}/diagnostics.json": (
        "schema_version", "occupancy", "durations", "app", "entropy", "episodes",
        "ridge_influence", "bootstrap", "agreement", "regime_source", "optimum_sensitivity",
    ),
    "inputs/{step}.json": ("schema_version", "step", "data_id", "config_hash", "version"),
    "extensions.json": (
        "schema_version", "analysis_model", "train_model", "spectral", "wasserstein", "td",
    ),
}  # fmt: skip

KIND_CHECKS = {
    "str": pd.api.types.is_string_dtype,
    "int": pd.api.types.is_integer_dtype,
    "float": pd.api.types.is_float_dtype,
    "bool": pd.api.types.is_bool_dtype,
    "date": lambda s: pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_string_dtype(s),
}


def validate_frame(frame: pd.DataFrame, columns: Mapping[str, str]) -> list[str]:
    """Problems with a frame against a column contract (empty list: valid). Extra columns are
    allowed; missing columns and wrong kinds are not."""
    problems = []
    for name, kind in columns.items():
        if name not in frame.columns:
            problems.append(f"missing column {name!r}")
        elif not KIND_CHECKS[kind](frame[name]):
            problems.append(f"column {name!r} is {frame[name].dtype}, expected {kind}")
    return problems


def validate_keys(obj: Mapping[str, object], keys: tuple[str, ...]) -> list[str]:
    """Missing keys of a JSON artifact (empty list: valid)."""
    return [f"missing key {k!r}" for k in keys if k not in obj]
