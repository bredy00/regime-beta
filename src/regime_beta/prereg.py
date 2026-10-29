"""Pre-registration lock (SPEC 9.9).

`prereg.lock` at the repository root records, at the moment the pre-registration is tagged:

- the SHA-256 of SPEC sections 1 to 8 (questions, conventions, data, model, derived quantities,
  estimation, inference and the pre-registered analysis), with line endings and trailing spaces
  normalised;
- the config_hash of every resolved experiment in `configs/` except the test-only smoke
  experiment, so comments and layout may change but values may not, and an experiment cannot be
  added or removed silently;
- the number of amendments in SPEC section 15.

After the first fetch, `record_data` adds the data vintage: the SHA-256 of every raw file the
panel was built from, as listed under `raw_sha256` in panel_meta.json (SPEC 3.3, 3.5). From then
on `check_data` refuses a panel built from other raw files, so data cannot be fetched again until
the results look different (SPEC 9.9).

`check` reports any difference in the decisions. `update` refuses unless a new amendment has been
added, so a decision cannot change without a written amendment; the same holds for recording a
second data vintage. This module imports only `config`.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from regime_beta.config import config_hash, resolve

SPEC_PATH = Path("docs/SPEC.md")
CONFIGS_DIR = Path("configs")
LOCK_PATH = Path("prereg.lock")
DECISION_START = "## 1. Questions and scope"
DECISION_END = "## 9. Architecture"
AMENDMENTS_START = "## 15. Amendments"
AMENDMENT_RE = re.compile(r"^### A\d+\. ", re.MULTILINE)
UNLOCKED_CONFIGS = ("smoke",)  # the offline end-to-end test only, not an analysis
RAW_SHA256_KEY = "raw_sha256"  # panel_meta.json: raw file role -> SHA-256 (SPEC 3.3)


class PreregError(RuntimeError):
    """The pre-registration lock is missing, broken or out of date."""


@dataclass(frozen=True)
class PreregState:
    decision_sections_sha256: str
    amendments: int
    experiment_config_hashes: dict[str, str] = field(default_factory=dict)
    data_vintage: dict[str, str] = field(default_factory=dict)  # empty until record_data
    data_recorded_at_amendment: int = -1  # amendment count when the vintage was recorded


def _normalise(text: str) -> str:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines).strip() + "\n"


def decision_sections(spec_text: str) -> str:
    """The text from the section 1 heading up to (not including) the section 9 heading."""
    start = spec_text.find(DECISION_START)
    end = spec_text.find(DECISION_END)
    if start < 0 or end < 0 or end <= start:
        raise PreregError("SPEC.md must contain the section 1 and section 9 headings, in order")
    return _normalise(spec_text[start:end])


def count_amendments(spec_text: str) -> int:
    """Number of '### A<n>. ' headings after the section 15 heading."""
    start = spec_text.find(AMENDMENTS_START)
    if start < 0:
        raise PreregError("SPEC.md must contain the section 15 (Amendments) heading")
    rest = spec_text[start + len(AMENDMENTS_START) :]
    nxt = rest.find("\n## ")
    section = rest if nxt < 0 else rest[:nxt]
    return len(AMENDMENT_RE.findall(section))


def experiment_hashes(configs_dir: Path = CONFIGS_DIR) -> dict[str, str]:
    """config_hash of every resolved experiment in configs_dir, by file stem."""
    paths = sorted(p for p in configs_dir.glob("*.toml") if p.stem not in UNLOCKED_CONFIGS)
    if not any(p.stem == "default" for p in paths):
        raise PreregError(f"{configs_dir} must contain default.toml")
    return {p.stem: config_hash(resolve(p)) for p in paths}


def current_state(spec_path: Path = SPEC_PATH, configs_dir: Path = CONFIGS_DIR) -> PreregState:
    spec_text = spec_path.read_text(encoding="utf-8")
    digest = hashlib.sha256(decision_sections(spec_text).encode("utf-8")).hexdigest()
    return PreregState(
        decision_sections_sha256=digest,
        amendments=count_amendments(spec_text),
        experiment_config_hashes=experiment_hashes(configs_dir),
    )


def read_lock(lock_path: Path = LOCK_PATH) -> PreregState:
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        return PreregState(**data)
    except (OSError, ValueError, TypeError) as exc:
        raise PreregError(f"cannot read {lock_path}: {exc}") from exc


def _write(state: PreregState, lock_path: Path) -> None:
    text = json.dumps(asdict(state), indent=2, sort_keys=True) + "\n"
    lock_path.write_text(text, encoding="utf-8", newline="\n")


def init(
    spec_path: Path = SPEC_PATH, configs_dir: Path = CONFIGS_DIR, lock_path: Path = LOCK_PATH
) -> PreregState:
    """Create the lock. Refuses to overwrite an existing one."""
    if lock_path.exists():
        raise PreregError(f"{lock_path} already exists; use update after adding an amendment")
    state = current_state(spec_path, configs_dir)
    _write(state, lock_path)
    return state


def check(
    spec_path: Path = SPEC_PATH, configs_dir: Path = CONFIGS_DIR, lock_path: Path = LOCK_PATH
) -> list[str]:
    """Differences between the lock and the current files (empty list: all match)."""
    locked = read_lock(lock_path)
    now = current_state(spec_path, configs_dir)
    problems = []
    if now.decision_sections_sha256 != locked.decision_sections_sha256:
        problems.append("SPEC sections 1 to 8 changed since the lock")
    old, new = locked.experiment_config_hashes, now.experiment_config_hashes
    for name in sorted(set(old) | set(new)):
        if name not in new:
            problems.append(f"configs/{name}.toml was removed since the lock")
        elif name not in old:
            problems.append(f"configs/{name}.toml was added since the lock")
        elif old[name] != new[name]:
            problems.append(f"configs/{name}.toml values changed since the lock")
    if now.amendments != locked.amendments:
        problems.append(
            f"SPEC section 15 has {now.amendments} amendments, the lock records {locked.amendments}"
        )
    return problems


def update(
    spec_path: Path = SPEC_PATH, configs_dir: Path = CONFIGS_DIR, lock_path: Path = LOCK_PATH
) -> PreregState:
    """Rewrite the lock after an amendment. Refuses unless the amendment count went up. A
    recorded data vintage is kept."""
    locked = read_lock(lock_path)
    now = current_state(spec_path, configs_dir)
    if now.amendments <= locked.amendments:
        raise PreregError(
            "no new amendment in SPEC section 15; add '### A<n>. ...' describing the change first"
        )
    now = replace(
        now,
        data_vintage=dict(locked.data_vintage),
        data_recorded_at_amendment=locked.data_recorded_at_amendment,
    )
    _write(now, lock_path)
    return now


def is_locked_experiment(name: str, lock_path: Path = LOCK_PATH) -> bool:
    """True when a lock exists and lists the experiment (smoke and temporary test configs are
    never locked)."""
    return lock_path.exists() and name in read_lock(lock_path).experiment_config_hashes


def read_raw_sha256(panel_meta_path: Path) -> dict[str, str]:
    """The raw-file digests of a panel: the mapping under RAW_SHA256_KEY in panel_meta.json."""
    try:
        meta = json.loads(panel_meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PreregError(f"cannot read {panel_meta_path}: {exc}; run `regime-beta fetch`") from exc
    digests = meta.get(RAW_SHA256_KEY)
    valid = (
        isinstance(digests, dict)
        and digests
        and all(
            isinstance(k, str) and isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
            for k, v in digests.items()
        )
    )
    if not valid:
        raise PreregError(f"{panel_meta_path} has no valid '{RAW_SHA256_KEY}' mapping")
    return dict(sorted(digests.items()))


def record_data(panel_meta_path: Path, lock_path: Path = LOCK_PATH) -> PreregState:
    """Write the data vintage of a freshly fetched panel into the lock (SPEC 9.9). Refuses when a
    vintage is already recorded, unless an amendment has been added (and `update` run) since."""
    locked = read_lock(lock_path)
    if locked.data_vintage and locked.amendments <= locked.data_recorded_at_amendment:
        raise PreregError(
            "a data vintage is already recorded; using other raw files needs an amendment in "
            "SPEC section 15 and `regime-beta prereg --update` first"
        )
    state = replace(
        locked,
        data_vintage=read_raw_sha256(panel_meta_path),
        data_recorded_at_amendment=locked.amendments,
    )
    _write(state, lock_path)
    return state


def pinned_vintage(lock_path: Path = LOCK_PATH) -> dict[str, str]:
    """The raw-file digests that `fetch` must reuse (SPEC 3.5): the recorded vintage, or {} when
    there is no lock, no vintage yet, or an amendment added since the vintage was recorded
    allows a new one."""
    if not lock_path.exists():
        return {}
    locked = read_lock(lock_path)
    if locked.amendments > locked.data_recorded_at_amendment:
        return {}
    return dict(locked.data_vintage)


def check_data(panel_meta_path: Path, lock_path: Path = LOCK_PATH) -> list[str]:
    """Problems with fitting the panel of panel_meta_path under the lock (empty list: fit may
    run). Without a lock nothing is checked; with one, the data vintage must be recorded and the
    panel's raw files must be exactly the recorded ones."""
    if not lock_path.exists():
        return []
    locked = read_lock(lock_path)
    if not locked.data_vintage:
        return [
            "the data vintage is not recorded: run `regime-beta prereg --record-data` and commit "
            "prereg.lock before the first fit (SPEC 9.9)"
        ]
    now = read_raw_sha256(panel_meta_path)
    if now == locked.data_vintage:
        return []
    recorded = locked.data_vintage
    roles = sorted(set(now) | set(recorded))
    differing = ", ".join(k for k in roles if now.get(k) != recorded.get(k))
    return [
        f"the panel was built from raw files that differ from the recorded vintage ({differing}): "
        "reuse the recorded files, or amend SPEC section 15 and record the new vintage"
    ]
