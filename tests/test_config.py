"""T26: configuration loading, extends, validation and hashing (SPEC 9.7)."""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path

import pytest

from regime_beta.config import ConfigError, load_config, model_id, parse_model_id

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DEFAULT = CONFIGS / "default.toml"


def test_default_config() -> None:
    cfg = load_config(DEFAULT)
    assert cfg.name == "default"
    assert cfg.data.tickers == (
        "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY",
    )  # fmt: skip
    assert cfg.data.start == date(2018, 10, 1)
    assert cfg.data.end == date(2026, 8, 31)
    assert cfg.data.test_start == date(2025, 1, 2)
    assert (cfg.data.qa.min_train_days, cfg.data.qa.min_test_days) == (1000, 250)
    assert cfg.data.qa.end_gap_days == 7
    assert cfg.data.factors == ("Mkt-RF", "SMB", "HML", "RMW", "CMA")
    assert cfg.model.k_values == (1, 2, 3, 4)
    assert cfg.model.scale_links == ("independent", "shared")
    assert (cfg.model.factor_block, cfg.model.residual_cov, cfg.model.tails) == (True, "full", "t")
    assert cfg.model.nu_bounds == (2.01, 200.0)
    assert (cfg.model.ridge, cfg.model.cov_prior_days) == (0.001, 0.0)
    assert (cfg.estimation.n_short, cfg.estimation.n_long) == (64, 8)
    assert cfg.estimation.em_tol == 1e-10
    assert cfg.estimation.min_best_hits == 3
    assert cfg.estimation.competitive_window == 5.0
    assert (cfg.estimation.newton_gtol, cfg.estimation.grad_tol) == (1e-9, 1e-6)
    assert cfg.estimation.info_max_condition == 1e10
    assert cfg.estimation.min_transition_count == 1.0
    assert cfg.inference.n_boot == 1999 and cfg.inference.boot_models == "analysis"
    assert cfg.inference.robust and cfg.inference.alignment == "posterior"
    assert cfg.inference.robust_terms == "auto"
    assert cfg.evaluation.sesoi == 0.10
    assert (cfg.evaluation.calibration_level, cfg.evaluation.calibration_lags) == (0.98, 10)
    assert cfg.evaluation.selection_rule == "bic"
    assert cfg.evaluation.min_regimes == 3
    assert (cfg.evaluation.ewc_terms, cfg.evaluation.sb_mean_block) == ("auto", "auto")
    assert cfg.evaluation.sb_resamples == 9999
    assert cfg.evaluation.primary_family == ("XLU", "XLP", "XLV")
    episodes = {ep.name: (ep.start, ep.end) for ep in cfg.evaluation.episodes}
    assert list(episodes) == [
        "Q4 2018 sell-off", "COVID crash", "2022 bear market", "2025 tariff drawdown",
    ]  # fmt: skip
    assert episodes["2025 tariff drawdown"] == (date(2025, 2, 20), date(2025, 4, 8))
    events = {ev.name: ev for ev in cfg.evaluation.composition_events}
    assert events["GICS 2023 reclassification"].date == date(2023, 3, 20)
    assert set(events["GICS 2023 reclassification"].tickers) == {"XLF", "XLI", "XLK", "XLP", "XLY"}
    assert events["Select Sector capping rule"].date == date(2024, 9, 23)
    assert cfg.report.model == "analysis"
    assert cfg.processed_dir == Path("data/processed/default")
    assert cfg.results_dir == Path("results/default")
    assert cfg.figures_dir == Path("figures/default")
    assert len(cfg.model_ids()) == 8
    assert cfg.model_ids()[:2] == ("k1_independent", "k1_shared")


def test_model_ids_round_trip() -> None:
    for k in (1, 4):
        for link in ("independent", "shared"):
            assert parse_model_id(model_id(k, link)) == (k, link)
    for bad in ("k0_shared", "k3_joint", "3_shared", "k3shared"):
        with pytest.raises(ValueError):
            parse_model_id(bad)


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.toml")), ids=lambda p: p.stem)
def test_every_shipped_config_loads(path: Path) -> None:
    cfg = load_config(path)
    assert cfg.name == path.stem


def test_experiments_never_share_a_panel() -> None:
    cfgs = [load_config(p) for p in sorted(CONFIGS.glob("*.toml"))]
    assert {c.data.raw_dir for c in cfgs} == {Path("data/raw")}  # one set of raw files
    dirs = [c.processed_dir for c in cfgs]
    assert len(set(dirs)) == len(dirs)  # but one panel per experiment (SPEC 3.3)


def test_extends_merges_tables_and_replaces_arrays() -> None:
    base = load_config(DEFAULT)
    gauss = load_config(CONFIGS / "ablation_gaussian.toml")
    assert gauss.model.tails == "gaussian"
    assert gauss.model.residual_cov == base.model.residual_cov  # sibling key kept
    assert gauss.estimation == base.estimation
    three = load_config(CONFIGS / "robust_three_factors.toml")
    assert three.data.factors == ("Mkt-RF", "SMB", "HML")  # array replaced
    assert three.data.tickers == base.data.tickers


def test_hash_is_stable_and_sensitive(tmp_path: Path) -> None:
    shutil.copy(DEFAULT, tmp_path / "default.toml")
    same = tmp_path / "same.toml"
    same.write_text('extends = "default.toml"\n\n[experiment]\nname = "default"\n', "utf-8")
    changed = tmp_path / "changed.toml"
    changed.write_text('extends = "default.toml"\n\n[model]\nridge = 0.02\n', "utf-8")
    h = load_config(DEFAULT).config_hash
    assert load_config(tmp_path / "default.toml").config_hash == h
    assert load_config(same).config_hash == h
    assert load_config(changed).config_hash != h
    assert len(h) == 64


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('residual_cov = "full"', 'residual_cov = "banded"'),
        ('residual_cov = "full"', 'residual_cov = "full"\nresidual_covv = "full"'),
        ('tails = "t"', 'tails = "cauchy"'),
        ("k_values = [1, 2, 3, 4]", "k_values = [2, 1]"),
        ("test_start = 2025-01-02", "test_start = 2017-01-03"),
        ("test_start = 2025-01-02", "test_start = 2027-01-04"),
        ("min_test_days = 250", "min_test_days = 5"),
        ("end_gap_days = 7", "end_gap_days = -1"),
        ("end_gap_days = 7", "end_gap_days = 7.5"),
        ('robust_terms = "auto"', "robust_terms = 1"),
        ("sesoi = 0.10", "sesoi = 0.0"),
        ("calibration_level = 0.98", "calibration_level = 1.5"),
        ("nu_bounds = [2.01, 200.0]", "nu_bounds = [1.5, 200.0]"),
        ('factors = ["Mkt-RF", "SMB"', 'factors = ["SMB", "Mkt-RF"'),
        ("seed = 20261021", "seed = true"),
        ("start = 2018-10-01", "start = 2018-10-01T00:00:00"),
        ("n_long = 8", "n_long = 100"),
        ("min_best_hits = 3", "min_best_hits = 0"),
        ("min_best_hits = 3", "min_best_hits = 25"),
        ("competitive_window = 5.0", "competitive_window = -1.0"),
        ('tickers = ["XLF", "XLI", "XLK", "XLP", "XLY"]', 'tickers = ["XLF", "SPY"]'),
        ("date = 2023-03-20", "date = 2023-03-20T09:30:00"),
        ("n_boot = 1999", "n_boot = -1"),
        ('boot_models = "analysis"', 'boot_models = ["k5_shared"]'),
        ('boot_models = "analysis"', 'boot_models = ["k3_joint"]'),
        ('boot_models = "analysis"', 'boot_models = "selected"'),
        ("min_regimes = 3", "min_regimes = 0"),
        ("min_regimes = 3", "min_regimes = 5"),
        ('alignment = "posterior"', 'alignment = "ordering"'),
        ('scale_links = ["independent", "shared"]', 'scale_links = ["shared", "shared"]'),
        ('scale_links = ["independent", "shared"]', "scale_links = []"),
        ("newton_gtol = 1e-9", "newton_gtol = 1e-3"),
        ("min_transition_count = 1.0", "min_transition_count = -1.0"),
        ('primary_family = ["XLU", "XLP", "XLV"]', 'primary_family = ["SPY"]'),
        ('ewc_terms = "auto"', 'ewc_terms = "nw"'),
        ('ewc_terms = "auto"', "ewc_terms = 1"),
        ("sb_resamples = 9999", "sb_resamples = 10"),
        ('model = "analysis"', 'model = "k7_shared"'),
        ("dpi = 200", "dpi = 5"),
        ('name = "default"', 'name = "Default Run"'),
        ("end = 2018-12-24", "end = 2018-09-01"),
    ],
)
def test_invalid_config_is_rejected(tmp_path: Path, old: str, new: str) -> None:
    text = DEFAULT.read_text(encoding="utf-8")
    assert old in text, f"test is stale: {old!r} not in default.toml"
    bad = tmp_path / "bad.toml"
    bad.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("factor_block = true", "factor_block = false"),
        ('tails = "t"', 'tails = "gaussian"'),
    ],
)
def test_shared_scale_needs_factor_block_and_t(tmp_path: Path, old: str, new: str) -> None:
    text = DEFAULT.read_text(encoding="utf-8").replace(old, new, 1)
    bad = tmp_path / "bad.toml"
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="shared"):
        load_config(bad)


def test_small_em_budget_covers_split_candidates(tmp_path: Path) -> None:
    shutil.copy(DEFAULT, tmp_path / "default.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text('extends = "default.toml"\n\n[estimation]\nn_short = 4\nn_long = 2\n', "utf-8")
    with pytest.raises(ConfigError, match="split"):
        load_config(bad)  # K = 4 needs 2 volatility + 3 split candidates


def test_future_dynamics_names_its_stage(tmp_path: Path) -> None:
    text = DEFAULT.read_text(encoding="utf-8").replace(
        'dynamics = "static"', 'dynamics = "random_walk"'
    )
    bad = tmp_path / "bad.toml"
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="Stage 3"):
        load_config(bad)


def test_missing_section_is_rejected(tmp_path: Path) -> None:
    text = DEFAULT.read_text(encoding="utf-8").split("[inference]")[0]
    bad = tmp_path / "bad.toml"
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="missing"):
        load_config(bad)


def test_extends_cycle_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.toml").write_text('extends = "b.toml"\n', "utf-8")
    (tmp_path / "b.toml").write_text('extends = "a.toml"\n', "utf-8")
    with pytest.raises(ConfigError, match="cycle"):
        load_config(tmp_path / "a.toml")
