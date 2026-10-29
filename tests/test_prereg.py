"""T40: the pre-registration lock and the data vintage (SPEC 9.9)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from regime_beta import prereg
from regime_beta.cli import main

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "docs" / "SPEC.md"
CONFIGS = ROOT / "configs"
LOCK = ROOT / "prereg.lock"


def test_repository_lock_matches_when_present() -> None:
    if not LOCK.exists():
        pytest.skip("not pre-registered yet: run `regime-beta prereg --init` when tagging")
    problems = prereg.check(SPEC, CONFIGS, LOCK)
    assert not problems, (
        "; ".join(problems) + ". Add an amendment, then `regime-beta prereg --update`."
    )


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, Path, Path]:
    spec = tmp_path / "SPEC.md"
    shutil.copy(SPEC, spec)
    shutil.copytree(CONFIGS, tmp_path / "configs")
    return spec, tmp_path / "configs", tmp_path / "prereg.lock"


def test_spec_has_decision_sections_and_amendments() -> None:
    text = SPEC.read_text(encoding="utf-8")
    locked = prereg.decision_sections(text)
    for heading in ("## 1. Questions", "## 3. Data", "## 4. Model", "## 8. Evaluation"):
        assert heading in locked
    assert "## 9. Architecture" not in locked
    assert prereg.count_amendments(text) >= 0


def test_every_analysis_config_is_locked_but_not_smoke() -> None:
    names = set(prereg.experiment_hashes(CONFIGS))
    assert "default" in names and "smoke" not in names
    assert names == {p.stem for p in CONFIGS.glob("*.toml")} - {"smoke"}


def test_init_check_update_cycle(repo: tuple[Path, Path, Path]) -> None:
    spec, configs, lock = repo
    prereg.init(spec, configs, lock)
    assert prereg.check(spec, configs, lock) == []
    with pytest.raises(prereg.PreregError):
        prereg.init(spec, configs, lock)

    text = spec.read_text(encoding="utf-8")
    spec.write_text(text.replace("## 3. Data", "## 3. Data\n\nA silent change.", 1), "utf-8")
    assert any("sections 1 to 8" in p for p in prereg.check(spec, configs, lock))
    with pytest.raises(prereg.PreregError, match="amendment"):
        prereg.update(spec, configs, lock)

    amended = spec.read_text(encoding="utf-8").replace(
        "## 15. Amendments\n", "## 15. Amendments\n\n### A1. Test amendment\n", 1
    )
    spec.write_text(amended, "utf-8")
    prereg.update(spec, configs, lock)
    assert prereg.check(spec, configs, lock) == []


def test_config_comments_do_not_count_but_values_do(repo: tuple[Path, Path, Path]) -> None:
    spec, configs, lock = repo
    prereg.init(spec, configs, lock)
    default = configs / "default.toml"
    default.write_text(default.read_text(encoding="utf-8") + "\n# a new comment\n", "utf-8")
    assert prereg.check(spec, configs, lock) == []
    default.write_text(
        default.read_text(encoding="utf-8").replace("sesoi = 0.10", "sesoi = 0.20"), "utf-8"
    )
    problems = prereg.check(spec, configs, lock)
    assert any("default.toml" in p for p in problems)
    assert any("robust_shrinkage.toml" in p for p in problems)  # experiments extend the default


def test_added_or_removed_experiments_are_reported(repo: tuple[Path, Path, Path]) -> None:
    spec, configs, lock = repo
    prereg.init(spec, configs, lock)
    (configs / "robust_new.toml").write_text(
        'extends = "default.toml"\n\n[experiment]\nname = "robust_new"\n', "utf-8"
    )
    (configs / "ablation_diag.toml").unlink()
    (configs / "smoke.toml").write_text(
        (configs / "smoke.toml").read_text(encoding="utf-8") + "\n# smoke may change\n", "utf-8"
    )
    problems = prereg.check(spec, configs, lock)
    assert any("robust_new.toml was added" in p for p in problems)
    assert any("ablation_diag.toml was removed" in p for p in problems)
    assert not any("smoke" in p for p in problems)


def _meta(path: Path, prices: str, factors: str) -> Path:
    digests = {
        "etf_prices": hashlib.sha256(prices.encode()).hexdigest(),
        "french_factors": hashlib.sha256(factors.encode()).hexdigest(),
    }
    path.write_text(json.dumps({prereg.RAW_SHA256_KEY: digests, "T": 1990}), "utf-8")
    return path


def test_data_vintage_is_recorded_once_and_enforced(
    repo: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    spec, configs, lock = repo
    first = _meta(tmp_path / "first.json", "prices fetched in November", "factors, CIZ vintage")
    refetched = _meta(tmp_path / "again.json", "prices after a dividend", "factors, CIZ vintage")

    assert prereg.check_data(first, lock) == []  # no lock yet: nothing to enforce
    prereg.init(spec, configs, lock)
    assert any("record-data" in p for p in prereg.check_data(first, lock))
    assert prereg.check(spec, configs, lock) == []  # decisions still match before the fetch

    assert prereg.pinned_vintage(lock) == {}  # fetch may still choose its files
    state = prereg.record_data(first, lock)
    assert set(state.data_vintage) == {"etf_prices", "french_factors"}
    assert prereg.pinned_vintage(lock) == state.data_vintage  # from now on fetch reuses them
    assert prereg.check_data(first, lock) == []
    problems = prereg.check_data(refetched, lock)
    assert problems and "etf_prices" in problems[0] and "french_factors" not in problems[0]
    with pytest.raises(prereg.PreregError, match="amendment"):
        prereg.record_data(refetched, lock)

    amended = spec.read_text(encoding="utf-8").replace(
        "## 15. Amendments\n", "## 15. Amendments\n\n### A1. New data vintage\n", 1
    )
    spec.write_text(amended, "utf-8")
    assert prereg.update(spec, configs, lock).data_vintage == state.data_vintage  # kept
    assert prereg.pinned_vintage(lock) == {}  # the amendment allows one new download
    assert prereg.check_data(refetched, lock)  # but fit waits until it is recorded
    prereg.record_data(refetched, lock)
    assert prereg.check_data(refetched, lock) == []
    assert prereg.pinned_vintage(lock)["etf_prices"] != state.data_vintage["etf_prices"]
    assert prereg.check(spec, configs, lock) == []


def test_panel_meta_without_digests_is_refused(tmp_path: Path) -> None:
    bad = tmp_path / "panel_meta.json"
    bad.write_text(json.dumps({prereg.RAW_SHA256_KEY: {"etf_prices": "not-a-digest"}}), "utf-8")
    with pytest.raises(prereg.PreregError, match="raw_sha256"):
        prereg.read_raw_sha256(bad)
    with pytest.raises(prereg.PreregError, match="fetch"):
        prereg.read_raw_sha256(tmp_path / "missing.json")


def test_fit_refuses_an_unrecorded_vintage(
    repo: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, configs, lock = repo  # all three live in tmp_path
    monkeypatch.chdir(tmp_path)  # the CLI uses the default lock path, relative to the root
    prereg.init(spec, configs, lock)
    processed = tmp_path / "data" / "processed" / "default"
    processed.mkdir(parents=True)
    _meta(processed / "panel_meta.json", "prices", "factors")
    assert main(["fit", "--config", "configs/default.toml"]) == 1  # not recorded yet
    assert main(["prereg", "--record-data", "--config", "configs/default.toml"]) == 0
    assert prereg.check_data(processed / "panel_meta.json", Path("prereg.lock")) == []
    assert main(["prereg", "--record-data", "--config", "configs/default.toml"]) == 1  # only once
    assert main(["fetch", "--refresh", "--config", "configs/default.toml"]) == 1  # vintage locked
    _meta(processed / "panel_meta.json", "prices", "factors, a later vintage")
    assert main(["fit", "--config", "configs/default.toml"]) == 1  # other raw files
