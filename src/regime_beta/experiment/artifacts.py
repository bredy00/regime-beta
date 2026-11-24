"""The only module that writes results (SPEC 9.5)."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from regime_beta.config import Config
from regime_beta.experiment.schemas import CSV_COLUMNS, JSON_KEYS, validate_frame, validate_keys

SCHEMA_VERSION = 7
FLOAT_FORMAT = "%.17g"  # round-trips float64 exactly
CHECKSUMS = "checksums.sha256"
TIMINGS = "timings.json"  # step times: allowed to differ between identical runs
HEALTH = "health.csv"  # health checks: this machine's memory, disk, working tree and times
VOLATILE = (TIMINGS, HEALTH)  # never checksummed: a rerun or a health check may change them
INPUTS_DIR = "inputs"  # inputs/<step>.json for fit, bootstrap, evaluate and report
MANIFEST = "manifest.json"
MODEL_DIR = re.compile(r"^k[0-9]+_(independent|shared)$")
VERSIONED = ("regime-beta", "jax", "jaxlib", "numpy", "scipy", "pandas", "pyarrow", "ib_async")


class StaleInputsError(RuntimeError):
    """An upstream artifact was made from a different data_id or config_hash."""


class ContractError(ValueError):
    """An artifact does not satisfy its contract in experiment.schemas."""


def package_version(name: str = "regime-beta") -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "0.0.0"


def contract_key(path: Path) -> str:
    """The contract name of an artifact path: "{model}/estimates.csv" for
    results/<exp>/k3_shared/estimates.csv, "inputs/{step}.json", "oos/tests.csv" or the bare
    file name."""
    path = Path(path)
    parent = path.parent.name
    if MODEL_DIR.match(parent):
        return f"{{model}}/{path.name}"
    if parent == INPUTS_DIR:
        return "inputs/{step}.json"
    if parent == "oos":
        return f"oos/{path.name}"
    return path.name


def _float_text(x: float) -> str:
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    text = FLOAT_FORMAT % x
    return text if any(c in text for c in ".en") else text + ".0"


def _plain(obj: Any) -> Any:
    """NumPy, JAX, dates and paths as plain JSON values."""
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj)
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return obj.as_posix()
    if obj is None or isinstance(obj, str):
        return obj
    if hasattr(obj, "shape"):  # NumPy and JAX arrays
        return _plain(np.asarray(obj).tolist())
    raise TypeError(f"cannot write {type(obj).__name__} to JSON")


def _dump(obj: Any, indent: int = 0) -> str:
    """JSON with sorted keys, one-space indentation, 17-digit floats and ASCII."""
    pad, inner = " " * indent, " " * (indent + 1)
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [f"{inner}{json.dumps(k)}: {_dump(obj[k], indent + 1)}" for k in sorted(obj)]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, list):
        if not obj:
            return "[]"
        if all(not isinstance(v, (dict, list)) for v in obj):
            return "[" + ", ".join(_dump(v) for v in obj) + "]"
        return "[\n" + ",\n".join(inner + _dump(v, indent + 1) for v in obj) + "\n" + pad + "]"
    if isinstance(obj, bool) or obj is None:
        return json.dumps(obj)
    if isinstance(obj, float):
        return _float_text(obj)
    return json.dumps(obj, ensure_ascii=True)


def write_json(path: Path, obj: dict[str, Any]) -> None:
    """Validate against the matching contract of experiment.schemas (model directories match
    "{model}", raising ContractError on a violation), then write with schema_version, sorted
    keys, 17-digit floats, ASCII and LF endings. PLAN I5."""
    path = Path(path)
    out = _plain({"schema_version": SCHEMA_VERSION, **obj})
    keys = JSON_KEYS.get(contract_key(path))
    if keys is not None:
        problems = validate_keys(out, keys)
        if problems:
            raise ContractError(f"{path}: " + "; ".join(problems))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dump(out) + "\n", encoding="ascii", newline="\n")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    """Validate against the matching contract (as write_json), then write with FLOAT_FORMAT
    and LF line endings on every platform. PLAN I5."""
    path = Path(path)
    columns = CSV_COLUMNS.get(contract_key(path))
    if columns is not None:
        problems = validate_frame(frame, columns)
        if problems:
            raise ContractError(f"{path}: " + "; ".join(problems))
    path.parent.mkdir(parents=True, exist_ok=True)
    # FLOAT_FORMAT digits, but integral floats keep ".0", so they read back as floats
    text = frame.to_csv(index=False, float_format=_float_text, lineterminator="\n")
    path.write_text(text, encoding="ascii", newline="\n")


def write_parquet(path: Path, frame: pd.DataFrame) -> None:
    """Write a parquet artifact without the index; pyarrow writes no timestamps, so identical
    frames give identical bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def write_text(path: Path, text: str) -> None:
    """Write a text artifact such as tables.md in ASCII with LF endings."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii", newline=chr(10))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="ascii"))


def read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV artifact back exactly: pandas' default float parser can differ from the
    written 17-digit value in the last bit, the round-trip parser does not. Columns the
    contract lists as text or dates are read as strings, empty meaning "", so a column of
    empty strings does not come back as floats."""
    contract = CSV_COLUMNS.get(contract_key(Path(path)), {})
    text = [c for c, kind in contract.items() if kind in ("str", "date")]
    frame = pd.read_csv(path, float_precision="round_trip", dtype=dict.fromkeys(text, "string"))
    for column in text:
        if column in frame:
            frame[column] = frame[column].fillna("")
    return frame


def write_inputs(cfg: Config, step: str, data_id: str) -> Path:
    """inputs/<step>.json: the step, data_id, config_hash and package version it used
    (SPEC 9.5). PLAN I5."""
    path = cfg.results_dir / INPUTS_DIR / f"{step}.json"
    write_json(
        path,
        {
            "step": step,
            "data_id": data_id,
            "config_hash": cfg.config_hash,
            "version": package_version(),
        },
    )
    return path


def check_inputs(cfg: Config, upstream: str, data_id: str) -> None:
    """Raise StaleInputsError naming the upstream step to rerun when inputs/<upstream>.json
    records a different data_id, config_hash or package version. PLAN I5."""
    path = cfg.results_dir / INPUTS_DIR / f"{upstream}.json"
    if not path.exists():
        raise StaleInputsError(f"no {path}: run `regime-beta {upstream}` first")
    recorded = read_json(path)
    expected = {"data_id": data_id, "config_hash": cfg.config_hash, "version": package_version()}
    stale = [k for k, v in expected.items() if recorded.get(k) != v]
    if stale:
        raise StaleInputsError(
            f"the {upstream} artifacts were made with a different {', '.join(stale)}: "
            f"rerun `regime-beta {upstream} --config {cfg.source}`"
        )


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def update_manifest(cfg: Config, step: str, info: dict[str, Any]) -> None:
    """Record config, hashes, versions, platform and git commit; never times. PLAN I5.

    info may carry "data_id" and "panel_meta"; the rest is kept under steps[step]."""
    path = cfg.results_dir / MANIFEST
    manifest = read_json(path) if path.exists() else {}
    rest = {k: v for k, v in info.items() if k not in ("data_id", "panel_meta")}
    manifest.update(
        {
            "config": cfg.resolved,
            "config_hash": cfg.config_hash,
            "data_id": info.get("data_id", manifest.get("data_id")),
            "panel_meta": info.get("panel_meta", manifest.get("panel_meta")),
            "versions": {name: package_version(name) for name in VERSIONED},
            "platform": {"python": sys.version.split()[0], "system": platform.platform()},
            "git_commit": _git_commit(),
            "steps": {**manifest.get("steps", {}), step: rest},
        }
    )
    manifest.pop("schema_version", None)
    write_json(path, manifest)


def record_timing(cfg: Config, step: str, seconds: float) -> None:
    """Append start, end and duration of a step to timings.json. PLAN I5."""
    path = cfg.results_dir / TIMINGS
    timings = read_json(path) if path.exists() else {}
    end = datetime.now(UTC)
    start = end - timedelta(seconds=seconds)
    steps = timings.get("steps", {})
    steps[step] = {"start": start.isoformat(), "end": end.isoformat(), "seconds": float(seconds)}
    write_json(path, {"steps": steps})


def write_checksums(results_dir: Path) -> Path:
    """SHA-256 of every artifact except the VOLATILE ones and CHECKSUMS itself, sorted by path.
    PLAN R4."""
    results_dir = Path(results_dir)
    lines = [f"{digest}  {rel}" for rel, digest in sorted(_digests(results_dir).items())]
    path = results_dir / CHECKSUMS
    path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    return path


def _digests(results_dir: Path) -> dict[str, str]:
    """SHA-256 of every file under results_dir except VOLATILE and CHECKSUMS, by POSIX path."""
    out = {}
    for path in results_dir.rglob("*"):
        rel = path.relative_to(results_dir).as_posix()
        if path.is_file() and rel not in (*VOLATILE, CHECKSUMS):
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def verify_checksums(results_dir: Path) -> list[str]:
    """Paths whose current SHA-256 differs from CHECKSUMS (empty list: all match). PLAN R4, T37.

    A file missing on either side counts as changed. VOLATILE files are skipped even where an
    older CHECKSUMS lists them (health.csv was checksummed before 2026-11-24)."""
    results_dir = Path(results_dir)
    path = results_dir / CHECKSUMS
    if not path.exists():
        raise FileNotFoundError(f"no {path}: run `regime-beta all` first")
    recorded = {}
    for line in path.read_text(encoding="ascii").splitlines():
        digest, rel = line.split("  ", 1)
        if rel not in VOLATILE:
            recorded[rel] = digest
    current = _digests(results_dir)
    every = set(recorded) | set(current)
    return sorted(rel for rel in every if recorded.get(rel) != current.get(rel))
