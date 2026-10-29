"""The only module that writes results (SPEC 9.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from regime_beta.config import Config

SCHEMA_VERSION = 7
FLOAT_FORMAT = "%.17g"  # round-trips float64 exactly
CHECKSUMS = "checksums.sha256"
TIMINGS = "timings.json"  # the only artifact allowed to differ between identical runs
INPUTS_DIR = "inputs"  # inputs/<step>.json for fit, bootstrap, evaluate and report


class StaleInputsError(RuntimeError):
    """An upstream artifact was made from a different data_id or config_hash."""


class ContractError(ValueError):
    """An artifact does not satisfy its contract in experiment.schemas."""


def write_json(path: Path, obj: dict[str, Any]) -> None:
    """Validate against the matching contract of experiment.schemas (model directories match
    "{model}", raising ContractError on a violation), then write with schema_version, sorted
    keys, 17-digit floats, ASCII and LF endings. PLAN I5."""
    raise NotImplementedError("experiment.artifacts.write_json (PLAN I5)")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    """Validate against the matching contract (as write_json), then write with FLOAT_FORMAT
    and LF line endings on every platform. PLAN I5."""
    raise NotImplementedError("experiment.artifacts.write_csv (PLAN I5)")


def write_inputs(cfg: Config, step: str, data_id: str) -> Path:
    """inputs/<step>.json: the step, data_id, config_hash and package version it used
    (SPEC 9.5). PLAN I5."""
    raise NotImplementedError("experiment.artifacts.write_inputs (PLAN I5)")


def check_inputs(cfg: Config, upstream: str, data_id: str) -> None:
    """Raise StaleInputsError naming the upstream step to rerun when inputs/<upstream>.json
    records a different data_id, config_hash or package version. PLAN I5."""
    raise NotImplementedError("experiment.artifacts.check_inputs (PLAN I5)")


def update_manifest(cfg: Config, step: str, info: dict[str, Any]) -> None:
    """Record config, hashes, versions, platform and git commit; never times. PLAN I5."""
    raise NotImplementedError("experiment.artifacts.update_manifest (PLAN I5)")


def record_timing(cfg: Config, step: str, seconds: float) -> None:
    """Append start, end and duration of a step to timings.json. PLAN I5."""
    raise NotImplementedError("experiment.artifacts.record_timing (PLAN I5)")


def write_checksums(results_dir: Path) -> Path:
    """SHA-256 of every artifact except TIMINGS and CHECKSUMS itself, sorted by path. PLAN R4."""
    raise NotImplementedError("experiment.artifacts.write_checksums (PLAN R4)")


def verify_checksums(results_dir: Path) -> list[str]:
    """Paths whose current SHA-256 differs from CHECKSUMS (empty list: all match). PLAN R4, T37."""
    raise NotImplementedError("experiment.artifacts.verify_checksums (PLAN R4)")
