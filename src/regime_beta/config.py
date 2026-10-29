"""Load, extend, validate and hash experiment configurations (SPEC 9.7).

An experiment is one TOML file. A file that starts with ``extends = "other.toml"``
is merged onto that file: tables merge recursively, arrays and scalars replace.
Paths inside the config are relative to the repository root, where every command
runs; the ``extends`` path is relative to the file that names it.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

DEFAULT_CONFIG = Path("configs/default.toml")
PANEL_FILE = "panel.parquet"  # inside Config.processed_dir (SPEC 3.3)
PANEL_META_FILE = "panel_meta.json"  # inside Config.processed_dir; lists raw_sha256 (SPEC 3.3)
KNOWN_FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA")
SCALE_LINKS = ("independent", "shared")
STAGE_FOR_DYNAMICS = {"random_walk": "Stage 3 (Kim filter)"}
SELECTION_RULES = ("bic", "icl")
ALIGNMENT_METHODS = ("posterior", "parameters")
MAX_EXTENDS_DEPTH = 8
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
MODEL_ID_RE = re.compile(r"^k([1-8])_(independent|shared)$")

SECTION_KEYS: dict[str, set[str]] = {
    "experiment": {"name"},
    "data": {
        "tickers", "start", "end", "test_start", "french_url", "factors", "raw_dir",
        "processed_dir", "qa",
    },
    "data.qa": {
        "min_coverage", "rf_range", "alignment_margin", "max_abs_return", "max_zero_run",
        "min_train_days", "min_test_days", "end_gap_days",
    },
    "model": {
        "k_values", "scale_links", "factor_block", "residual_cov", "tails", "nu_bounds",
        "nu_init", "ridge", "cov_prior_days", "dynamics",
    },
    "estimation": {
        "n_short", "short_iter", "n_long", "init_persistence", "em_tol", "em_max_iter",
        "min_occupancy", "max_condition", "polish_gtol", "polish_max_iter", "newton_max_steps",
        "newton_gtol", "grad_tol", "info_max_condition", "min_transition_count", "bound_margin",
        "distinct_tol", "min_best_hits", "competitive_window", "seed",
    },
    "inference": {
        "observed_information", "robust", "robust_terms", "n_boot", "boot_polish",
        "boot_models", "max_excluded_share", "alignment",
    },
    "evaluation": {
        "selection_rule", "min_regimes", "rolling_window", "refit_every", "rolling_restarts",
        "ewc_terms",
        "sb_resamples", "sb_mean_block", "influence_days", "primary_family", "alpha", "fdr_q",
        "sesoi", "calibration_level", "calibration_lags", "episodes", "composition_events",
    },
    "evaluation.episodes": {"name", "start", "end"},
    "evaluation.composition_events": {"name", "date", "tickers"},
    "report": {"model", "highlight", "results_dir", "figures_dir", "dpi"},
}  # fmt: skip


class ConfigError(ValueError):
    """The configuration is missing a key, has an unknown key or holds an invalid value."""


# ----------------------------------------------------------------------------- dataclasses


@dataclass(frozen=True)
class QAConfig:
    min_coverage: float
    rf_range: tuple[float, float]
    alignment_margin: float
    max_abs_return: float
    max_zero_run: int
    min_train_days: int
    min_test_days: int
    end_gap_days: int  # the last panel date must lie at most this many days before data.end


@dataclass(frozen=True)
class DataConfig:
    tickers: tuple[str, ...]
    start: date
    end: date | None  # None means "latest" (never in the pre-registered default)
    test_start: date  # first day of the test split
    french_url: str
    factors: tuple[str, ...]
    raw_dir: Path  # raw downloads, shared by every experiment
    processed_dir: Path  # each experiment's panel lives in processed_dir / <experiment name>
    qa: QAConfig


@dataclass(frozen=True)
class ModelConfig:
    k_values: tuple[int, ...]
    scale_links: tuple[str, ...]  # candidates, each "independent" or "shared"
    factor_block: bool
    residual_cov: str  # "full" or "diag"
    tails: str  # "t" or "gaussian"
    nu_bounds: tuple[float, float]
    nu_init: float
    ridge: float
    cov_prior_days: float
    dynamics: str


@dataclass(frozen=True)
class EstimationConfig:
    n_short: int
    short_iter: int
    n_long: int
    init_persistence: float
    em_tol: float
    em_max_iter: int
    min_occupancy: float
    max_condition: float
    polish_gtol: float
    polish_max_iter: int
    newton_max_steps: int
    newton_gtol: float
    grad_tol: float
    info_max_condition: float
    min_transition_count: float
    bound_margin: float
    distinct_tol: float
    min_best_hits: int  # long runs that must reach the best optimum for a reliable fit
    competitive_window: float  # nats; optima this close to the best must give the same answers
    seed: int


@dataclass(frozen=True)
class InferenceConfig:
    observed_information: bool
    robust: bool
    robust_terms: str | int  # EWC cosine terms for influence series: "auto" = floor(0.4 T^(2/3))
    n_boot: int
    boot_polish: bool
    boot_models: str | tuple[str, ...]  # "analysis" (M_A) or model ids such as "k3_shared"
    max_excluded_share: float
    alignment: str  # "posterior" or "parameters"


@dataclass(frozen=True)
class Episode:
    name: str
    start: date
    end: date


@dataclass(frozen=True)
class CompositionEvent:
    """A change of index rules or membership that may shift loadings (SPEC 3.1, 8.9)."""

    name: str
    date: date  # first trading day under the new composition
    tickers: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationConfig:
    selection_rule: str
    min_regimes: int  # RQ1 and RQ3 use at least this many regimes; BIC may add more (SPEC 8.1)
    rolling_window: int
    refit_every: int
    rolling_restarts: int
    ewc_terms: str | int  # "auto" = floor(0.4 n^(2/3)), or a fixed number of cosine terms
    sb_resamples: int
    sb_mean_block: str | int  # "auto" = ceil(n^(1/3)), or a fixed mean block length
    influence_days: int
    primary_family: tuple[str, ...]
    alpha: float
    fdr_q: float
    sesoi: float  # smallest beta difference of interest, for the equivalence tests
    calibration_level: float  # central predictive interval checked with Kupiec's test
    calibration_lags: int  # Ljung-Box lags on squared PIT z-scores
    episodes: tuple[Episode, ...]
    composition_events: tuple[CompositionEvent, ...]


@dataclass(frozen=True)
class ReportConfig:
    model: str  # "analysis" (M_A) or a model id such as "k3_shared"
    highlight: tuple[str, ...]
    results_dir: Path
    figures_dir: Path
    dpi: int


@dataclass(frozen=True)
class Config:
    name: str
    data: DataConfig
    model: ModelConfig
    estimation: EstimationConfig
    inference: InferenceConfig
    evaluation: EvaluationConfig
    report: ReportConfig
    source: Path
    config_hash: str
    resolved: dict[str, Any] = field(repr=False, compare=False, hash=False)

    @property
    def processed_dir(self) -> Path:
        """data/processed/<experiment name>/: this experiment's panel and panel_meta.json, so
        experiments with different windows or factors never overwrite each other (SPEC 3.3)."""
        return self.data.processed_dir / self.name

    @property
    def results_dir(self) -> Path:
        """results/<experiment name>/"""
        return self.report.results_dir / self.name

    @property
    def figures_dir(self) -> Path:
        """figures/<experiment name>/"""
        return self.report.figures_dir / self.name

    def model_ids(self) -> tuple[str, ...]:
        """Every candidate model of the experiment, e.g. ("k1_independent", "k1_shared", ...)."""
        return tuple(
            model_id(k, link) for k in self.model.k_values for link in self.model.scale_links
        )


def model_id(k: int, link: str) -> str:
    """Canonical name of a candidate model, used in artifact paths (SPEC 9.5)."""
    if link not in SCALE_LINKS:
        raise ValueError(f"unknown scale link {link!r}")
    return f"k{k}_{link}"


def parse_model_id(name: str) -> tuple[int, str]:
    """Inverse of model_id."""
    match = MODEL_ID_RE.match(name)
    if not match:
        raise ValueError(f"not a model id: {name!r}")
    return int(match.group(1)), match.group(2)


# ----------------------------------------------------------------------------- loading


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    """Resolve ``extends``, validate every section and return frozen dataclasses."""
    path = Path(path)
    resolved = resolve(path)
    sections = {name for name in SECTION_KEYS if "." not in name}
    _check_keys(resolved, "", sections, required=True)

    data = _data(_table(resolved, "data"))
    model = _model(_table(resolved, "model"))
    estimation = _estimation(_table(resolved, "estimation"), model)
    inference = _inference(_table(resolved, "inference"), model)
    evaluation = _evaluation(_table(resolved, "evaluation"), data, model)
    report = _report(_table(resolved, "report"), data, model)
    experiment = _table(resolved, "experiment")
    _check_keys(experiment, "experiment", SECTION_KEYS["experiment"])
    name = _get(experiment, "name", str, "experiment")
    _check(bool(NAME_RE.match(name)), "experiment.name must be lower-case letters, digits, _ or -")

    return Config(
        name=name,
        data=data,
        model=model,
        estimation=estimation,
        inference=inference,
        evaluation=evaluation,
        report=report,
        source=path,
        config_hash=config_hash(resolved),
        resolved=resolved,
    )


def resolve(path: Path, _depth: int = 0, _seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    """Read a TOML file and merge it onto the file it extends, recursively."""
    real = path.resolve()
    if real in _seen:
        raise ConfigError(f"extends cycle through {path}")
    if _depth > MAX_EXTENDS_DEPTH:
        raise ConfigError(f"extends chain deeper than {MAX_EXTENDS_DEPTH} at {path}")
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    if not isinstance(parent, str):
        raise ConfigError(f"extends in {path} must be a file name")
    base = resolve(path.parent / parent, _depth + 1, _seen | {real})
    return deep_merge(base, raw)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Tables merge recursively; arrays (including arrays of tables) and scalars replace."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def canonical_json(obj: Any) -> str:
    """Sorted keys, no whitespace, ISO dates, ASCII: the input of config_hash."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=_iso)


def config_hash(resolved: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a resolved configuration."""
    return hashlib.sha256(canonical_json(resolved).encode("ascii")).hexdigest()


# ----------------------------------------------------------------------------- sections


def _data(t: dict[str, Any]) -> DataConfig:
    _check_keys(t, "data", SECTION_KEYS["data"])
    tickers = _str_tuple(t, "tickers", "data")
    _check(len(tickers) > 0, "data.tickers must not be empty")
    _check(len(set(tickers)) == len(tickers), "data.tickers has duplicates")
    _check(all(x == x.upper() for x in tickers), "data.tickers must be upper-case")

    start = _as_date(t.get("start"), "data.start")
    end_raw = t.get("end", "latest")
    end = None if end_raw == "latest" else _as_date(end_raw, "data.end")
    _check(end is None or end > start, "data.end must be after data.start")

    factors = _str_tuple(t, "factors", "data")
    _check(len(factors) > 0, "data.factors must not be empty")
    _check(set(factors) <= set(KNOWN_FACTORS), f"data.factors must be drawn from {KNOWN_FACTORS}")
    _check(len(set(factors)) == len(factors), "data.factors has duplicates")
    _check(factors[0] == "Mkt-RF", "data.factors must start with Mkt-RF (regime ordering uses it)")

    test_start = _as_date(t.get("test_start"), "data.test_start")
    _check(test_start > start, "data.test_start must be after data.start")
    _check(end is None or test_start < end, "data.test_start must be before data.end")
    url = _get(t, "french_url", str, "data")
    _check(url.startswith("https://"), "data.french_url must be an https URL")

    q = _table(t, "qa", "data")
    _check_keys(q, "data.qa", SECTION_KEYS["data.qa"])
    rf = _num_pair(q, "rf_range", "data.qa")
    _check(rf[0] < rf[1], "data.qa.rf_range must be increasing")
    qa = QAConfig(
        min_coverage=_num(q, "min_coverage", "data.qa"),
        rf_range=rf,
        alignment_margin=_num(q, "alignment_margin", "data.qa"),
        max_abs_return=_num(q, "max_abs_return", "data.qa"),
        max_zero_run=_int(q, "max_zero_run", "data.qa"),
        min_train_days=_int(q, "min_train_days", "data.qa"),
        min_test_days=_int(q, "min_test_days", "data.qa"),
        end_gap_days=_int(q, "end_gap_days", "data.qa"),
    )
    _check(0.0 < qa.min_coverage <= 1.0, "data.qa.min_coverage must lie in (0, 1]")
    _check(0.0 < qa.alignment_margin <= 1.0, "data.qa.alignment_margin must lie in (0, 1]")
    _check(qa.max_abs_return > 0.0, "data.qa.max_abs_return must be > 0")
    _check(qa.max_zero_run >= 2, "data.qa.max_zero_run must be >= 2")
    _check(qa.min_train_days >= 50, "data.qa.min_train_days must be >= 50")
    _check(qa.min_test_days >= 20, "data.qa.min_test_days must be >= 20")
    _check(0 <= qa.end_gap_days <= 31, "data.qa.end_gap_days must lie between 0 and 31")

    return DataConfig(
        tickers=tickers,
        start=start,
        end=end,
        test_start=test_start,
        french_url=url,
        factors=factors,
        raw_dir=Path(_get(t, "raw_dir", str, "data")),
        processed_dir=Path(_get(t, "processed_dir", str, "data")),
        qa=qa,
    )


def _model(t: dict[str, Any]) -> ModelConfig:
    _check_keys(t, "model", SECTION_KEYS["model"])
    k_values = _int_tuple(t, "k_values", "model")
    _check(len(k_values) > 0, "model.k_values must not be empty")
    _check(all(1 <= k <= 8 for k in k_values), "model.k_values must lie between 1 and 8")
    _check(list(k_values) == sorted(set(k_values)), "model.k_values must be increasing, no repeats")

    residual_cov = _get(t, "residual_cov", str, "model")
    _check(residual_cov in ("full", "diag"), 'model.residual_cov must be "full" or "diag"')
    tails = _get(t, "tails", str, "model")
    _check(tails in ("t", "gaussian"), 'model.tails must be "t" or "gaussian"')
    factor_block = _get(t, "factor_block", bool, "model")

    links = _str_tuple(t, "scale_links", "model")
    _check(len(links) > 0, "model.scale_links must not be empty")
    _check(set(links) <= set(SCALE_LINKS), f"model.scale_links must be drawn from {SCALE_LINKS}")
    _check(len(set(links)) == len(links), "model.scale_links has duplicates")
    shared_ok = factor_block and tails == "t"
    _check(
        "shared" not in links or shared_ok,
        'model.scale_links may contain "shared" only with factor_block = true and tails = "t"',
    )

    lo, hi = _num_pair(t, "nu_bounds", "model")
    _check(2.0 < lo < hi, "model.nu_bounds must satisfy 2 < low < high")
    nu_init = _num(t, "nu_init", "model")
    _check(lo <= nu_init <= hi, "model.nu_init must lie inside model.nu_bounds")
    ridge = _num(t, "ridge", "model")
    _check(ridge >= 0.0, "model.ridge must be >= 0")
    m = _num(t, "cov_prior_days", "model")
    _check(m >= 0.0, "model.cov_prior_days must be >= 0")

    dynamics = _get(t, "dynamics", str, "model")
    if dynamics != "static":
        later = STAGE_FOR_DYNAMICS.get(dynamics)
        hint = f"; {dynamics!r} arrives in {later}" if later else ""
        raise ConfigError(f'model.dynamics must be "static" in Stage 1{hint}')

    return ModelConfig(
        k_values=k_values,
        scale_links=links,
        factor_block=factor_block,
        residual_cov=residual_cov,
        tails=tails,
        nu_bounds=(lo, hi),
        nu_init=nu_init,
        ridge=ridge,
        cov_prior_days=m,
        dynamics=dynamics,
    )


def _estimation(t: dict[str, Any], model: ModelConfig) -> EstimationConfig:
    _check_keys(t, "estimation", SECTION_KEYS["estimation"])
    e = EstimationConfig(
        n_short=_int(t, "n_short", "estimation"),
        short_iter=_int(t, "short_iter", "estimation"),
        n_long=_int(t, "n_long", "estimation"),
        init_persistence=_num(t, "init_persistence", "estimation"),
        em_tol=_num(t, "em_tol", "estimation"),
        em_max_iter=_int(t, "em_max_iter", "estimation"),
        min_occupancy=_num(t, "min_occupancy", "estimation"),
        max_condition=_num(t, "max_condition", "estimation"),
        polish_gtol=_num(t, "polish_gtol", "estimation"),
        polish_max_iter=_int(t, "polish_max_iter", "estimation"),
        newton_max_steps=_int(t, "newton_max_steps", "estimation"),
        newton_gtol=_num(t, "newton_gtol", "estimation"),
        grad_tol=_num(t, "grad_tol", "estimation"),
        info_max_condition=_num(t, "info_max_condition", "estimation"),
        min_transition_count=_num(t, "min_transition_count", "estimation"),
        bound_margin=_num(t, "bound_margin", "estimation"),
        distinct_tol=_num(t, "distinct_tol", "estimation"),
        min_best_hits=_int(t, "min_best_hits", "estimation"),
        competitive_window=_num(t, "competitive_window", "estimation"),
        seed=_int(t, "seed", "estimation"),
    )
    k_max = model.k_values[-1]
    _check(
        e.n_short >= k_max + 1,
        f"estimation.n_short must be >= {k_max + 1}: two volatility and K - 1 split candidates "
        f"for K = {k_max}",
    )
    _check(e.short_iter >= 1, "estimation.short_iter must be >= 1")
    _check(1 <= e.n_long <= e.n_short, "estimation.n_long must lie in [1, n_short]")
    _check(0.0 < e.init_persistence < 1.0, "estimation.init_persistence must lie in (0, 1)")
    _check(e.em_tol > 0.0, "estimation.em_tol must be > 0")
    _check(e.em_max_iter >= 1, "estimation.em_max_iter must be >= 1")
    _check(e.min_occupancy >= 0.0, "estimation.min_occupancy must be >= 0")
    _check(e.max_condition > 1.0, "estimation.max_condition must be > 1")
    _check(e.polish_gtol > 0.0, "estimation.polish_gtol must be > 0")
    _check(e.polish_max_iter >= 1, "estimation.polish_max_iter must be >= 1")
    _check(e.newton_max_steps >= 0, "estimation.newton_max_steps must be >= 0")
    _check(0.0 < e.newton_gtol <= e.grad_tol, "estimation.newton_gtol must lie in (0, grad_tol]")
    _check(e.info_max_condition > 1.0, "estimation.info_max_condition must be > 1")
    _check(e.min_transition_count >= 0.0, "estimation.min_transition_count must be >= 0")
    lo, hi = model.nu_bounds
    _check(0.0 <= e.bound_margin < (hi - lo) / 2, "estimation.bound_margin is too large")
    _check(e.distinct_tol > 0.0, "estimation.distinct_tol must be > 0")
    _check(
        1 <= e.min_best_hits <= 3 * e.n_long,
        "estimation.min_best_hits must lie in [1, 3 n_long]: one escalation round adds 2 n_long "
        "long runs",
    )
    _check(e.competitive_window >= 0.0, "estimation.competitive_window must be >= 0")
    _check(0 <= e.seed < 2**63, "estimation.seed must lie in [0, 2^63)")
    return e


def _inference(t: dict[str, Any], model: ModelConfig) -> InferenceConfig:
    _check_keys(t, "inference", SECTION_KEYS["inference"])
    raw = t.get("boot_models", "analysis")
    if isinstance(raw, str):
        _check(raw == "analysis", 'inference.boot_models must be "analysis" or a list of model ids')
        boot_models: str | tuple[str, ...] = raw
    else:
        boot_models = _str_tuple(t, "boot_models", "inference")
        for name in boot_models:
            try:
                k, link = parse_model_id(name)
            except ValueError as exc:
                raise ConfigError(f"inference.boot_models: {exc}") from exc
            ok = k in model.k_values and link in model.scale_links
            _check(ok, f"inference.boot_models: {name} is not a candidate model")
    n_boot = _int(t, "n_boot", "inference")
    _check(n_boot >= 0, "inference.n_boot must be >= 0")
    share = _num(t, "max_excluded_share", "inference")
    _check(0.0 <= share < 1.0, "inference.max_excluded_share must lie in [0, 1)")
    alignment = _get(t, "alignment", str, "inference")
    _check(
        alignment in ALIGNMENT_METHODS, f"inference.alignment must be one of {ALIGNMENT_METHODS}"
    )
    return InferenceConfig(
        observed_information=_get(t, "observed_information", bool, "inference"),
        robust=_get(t, "robust", bool, "inference"),
        robust_terms=_auto_or_int(t, "robust_terms", "inference", minimum=2),
        n_boot=n_boot,
        boot_polish=_get(t, "boot_polish", bool, "inference"),
        boot_models=boot_models,
        max_excluded_share=share,
        alignment=alignment,
    )


def _evaluation(t: dict[str, Any], data: DataConfig, model: ModelConfig) -> EvaluationConfig:
    _check_keys(t, "evaluation", SECTION_KEYS["evaluation"])
    rule = _get(t, "selection_rule", str, "evaluation")
    _check(rule in SELECTION_RULES, f"evaluation.selection_rule must be one of {SELECTION_RULES}")
    min_regimes = _int(t, "min_regimes", "evaluation")
    _check(
        1 <= min_regimes <= max(model.k_values),
        "evaluation.min_regimes must lie between 1 and the largest of model.k_values",
    )
    window = _int(t, "rolling_window", "evaluation")
    min_window = max(20, len(data.factors) + 2)
    _check(window >= min_window, f"evaluation.rolling_window must be >= {min_window}")
    refit = _int(t, "refit_every", "evaluation")
    _check(refit >= 1, "evaluation.refit_every must be >= 1")
    restarts = _int(t, "rolling_restarts", "evaluation")
    _check(restarts >= 0, "evaluation.rolling_restarts must be >= 0")
    ewc_terms = _auto_or_int(t, "ewc_terms", "evaluation", minimum=2)
    sb_resamples = _int(t, "sb_resamples", "evaluation")
    _check(sb_resamples >= 99, "evaluation.sb_resamples must be >= 99")
    sb_block = _auto_or_int(t, "sb_mean_block", "evaluation", minimum=1)
    influence = _int(t, "influence_days", "evaluation")
    _check(influence >= 1, "evaluation.influence_days must be >= 1")

    family = _str_tuple(t, "primary_family", "evaluation")
    _check(len(family) > 0, "evaluation.primary_family must not be empty")
    _check(set(family) <= set(data.tickers), "evaluation.primary_family must be data.tickers")
    alpha = _num(t, "alpha", "evaluation")
    fdr_q = _num(t, "fdr_q", "evaluation")
    _check(0.0 < alpha < 1.0 and 0.0 < fdr_q < 1.0, "evaluation.alpha and fdr_q lie in (0, 1)")
    sesoi = _num(t, "sesoi", "evaluation")
    _check(sesoi > 0.0, "evaluation.sesoi must be > 0")
    level = _num(t, "calibration_level", "evaluation")
    _check(0.5 < level < 1.0, "evaluation.calibration_level must lie in (0.5, 1)")
    lags = _int(t, "calibration_lags", "evaluation")
    _check(lags >= 1, "evaluation.calibration_lags must be >= 1")

    episodes = []
    raw_eps = t.get("episodes", [])
    _check(isinstance(raw_eps, list), "evaluation.episodes must be an array of tables")
    for i, ep in enumerate(raw_eps):
        where = f"evaluation.episodes[{i}]"
        _check(isinstance(ep, dict), f"{where} must be a table")
        _check_keys(ep, where, SECTION_KEYS["evaluation.episodes"])
        episode = Episode(
            name=_get(ep, "name", str, where),
            start=_as_date(ep.get("start"), f"{where}.start"),
            end=_as_date(ep.get("end"), f"{where}.end"),
        )
        _check(episode.end >= episode.start, f"{where} ends before it starts")
        episodes.append(episode)
    names = [ep.name for ep in episodes]
    _check(len(set(names)) == len(names), "evaluation.episodes names must be unique")

    events = []
    raw_ev = t.get("composition_events", [])
    _check(isinstance(raw_ev, list), "evaluation.composition_events must be an array of tables")
    for i, ev in enumerate(raw_ev):
        where = f"evaluation.composition_events[{i}]"
        _check(isinstance(ev, dict), f"{where} must be a table")
        _check_keys(ev, where, SECTION_KEYS["evaluation.composition_events"])
        tickers = _str_tuple(ev, "tickers", where)
        _check(len(tickers) > 0, f"{where}.tickers must not be empty")
        _check(set(tickers) <= set(data.tickers), f"{where}.tickers must be data.tickers")
        events.append(
            CompositionEvent(
                name=_get(ev, "name", str, where),
                date=_as_date(ev.get("date"), f"{where}.date"),
                tickers=tickers,
            )
        )
    names = [ev.name for ev in events]
    _check(len(set(names)) == len(names), "evaluation.composition_events names must be unique")

    return EvaluationConfig(
        selection_rule=rule,
        min_regimes=min_regimes,
        rolling_window=window,
        refit_every=refit,
        rolling_restarts=restarts,
        ewc_terms=ewc_terms,
        sb_resamples=sb_resamples,
        sb_mean_block=sb_block,
        influence_days=influence,
        primary_family=family,
        alpha=alpha,
        fdr_q=fdr_q,
        sesoi=sesoi,
        calibration_level=level,
        calibration_lags=lags,
        episodes=tuple(episodes),
        composition_events=tuple(events),
    )


def _report(t: dict[str, Any], data: DataConfig, model: ModelConfig) -> ReportConfig:
    _check_keys(t, "report", SECTION_KEYS["report"])
    name = _get(t, "model", str, "report")
    if name != "analysis":
        try:
            k, link = parse_model_id(name)
        except ValueError as exc:
            raise ConfigError(f'report.model must be "analysis" or a model id: {exc}') from exc
        ok = k in model.k_values and link in model.scale_links
        _check(ok, f"report.model: {name} is not a candidate model")
    highlight = _str_tuple(t, "highlight", "report")
    _check(set(highlight) <= set(data.tickers), "report.highlight must be a subset of data.tickers")
    dpi = _int(t, "dpi", "report")
    _check(50 <= dpi <= 600, "report.dpi must lie in [50, 600]")
    return ReportConfig(
        model=name,
        highlight=highlight,
        results_dir=Path(_get(t, "results_dir", str, "report")),
        figures_dir=Path(_get(t, "figures_dir", str, "report")),
        dpi=dpi,
    )


# ----------------------------------------------------------------------------- helpers


def _iso(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"not JSON serialisable: {value!r}")


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _check_keys(t: dict[str, Any], where: str, known: set[str], required: bool = False) -> None:
    unknown = sorted(set(t) - known)
    if unknown:
        prefix = f"{where}." if where else ""
        raise ConfigError(f"unknown key(s): {', '.join(prefix + k for k in unknown)}")
    missing = sorted(known - set(t)) if required else []
    if missing:
        raise ConfigError(f"missing section(s): {', '.join(missing)}")


def _table(t: dict[str, Any], name: str, parent: str = "") -> dict[str, Any]:
    value = t.get(name)
    where = f"{parent}.{name}" if parent else name
    _check(isinstance(value, dict), f"missing [{where}] table")
    return value


def _get(t: dict[str, Any], key: str, kind: type, where: str) -> Any:
    if key not in t:
        raise ConfigError(f"missing {where}.{key}")
    value = t[key]
    if kind is not bool and isinstance(value, bool):
        raise ConfigError(f"{where}.{key} has the wrong type: {value!r}")
    if not isinstance(value, kind):
        raise ConfigError(f"{where}.{key} has the wrong type: {value!r}")
    return value


def _int(t: dict[str, Any], key: str, where: str) -> int:
    return _get(t, key, int, where)


def _auto_or_int(t: dict[str, Any], key: str, where: str, minimum: int) -> str | int:
    value = t.get(key, "auto")
    if isinstance(value, str):
        _check(value == "auto", f'{where}.{key} must be "auto" or an integer')
        return value
    value = _int(t, key, where)
    _check(value >= minimum, f"{where}.{key} must be >= {minimum}")
    return value


def _num(t: dict[str, Any], key: str, where: str) -> float:
    if key not in t:
        raise ConfigError(f"missing {where}.{key}")
    value = t[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where}.{key} has the wrong type: {value!r}")
    return float(value)


def _num_pair(t: dict[str, Any], key: str, where: str) -> tuple[float, float]:
    value = _get(t, key, list, where)
    ok = len(value) == 2 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in value
    )
    _check(ok, f"{where}.{key} must be a list of two numbers")
    return float(value[0]), float(value[1])


def _str_tuple(t: dict[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = _get(t, key, list, where)
    _check(all(isinstance(v, str) for v in value), f"{where}.{key} must be a list of strings")
    return tuple(value)


def _int_tuple(t: dict[str, Any], key: str, where: str) -> tuple[int, ...]:
    value = _get(t, key, list, where)
    ok = all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    _check(ok, f"{where}.{key} must be a list of integers")
    return tuple(value)


def _as_date(value: Any, where: str) -> date:
    if isinstance(value, datetime):
        raise ConfigError(f"{where} must be a date such as 2018-10-01, not a date-time")
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ConfigError(f"{where} is not an ISO date: {value!r}") from exc
    raise ConfigError(f"{where} must be a date such as 2018-10-01")
