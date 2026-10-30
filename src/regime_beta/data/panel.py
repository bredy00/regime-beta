"""Build, identify, store and load the analysis panel (SPEC 3.2, 3.3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from regime_beta.config import PANEL_FILE, PANEL_META_FILE, DataConfig
from regime_beta.core.arrays import PanelArrays

__all__ = [
    "PANEL_FILE",
    "PANEL_META_FILE",
    "build_panel",
    "check_contract",
    "data_id",
    "load_panel",
    "save_panel",
    "to_arrays",
]

SPLITS = ("train", "test")


def _iso(ts: pd.Timestamp) -> str:
    return ts.date().isoformat()


def build_panel(
    prices: pd.DataFrame, factors: pd.DataFrame, cfg: DataConfig, raw_sha256: dict[str, str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Excess returns 100 (P_t / P_t-1 - 1) - RF_t, inner join, trim, drop incomplete dates,
    add the split column; return (panel, meta) satisfying the contract of SPEC 3.3. The meta
    holds raw_sha256, the SHA-256 of each raw file by role ("etf_prices", "french_factors"),
    which prereg --record-data locks (SPEC 3.5, 9.9). PLAN D4, test T11."""
    tickers, factor_cols = list(cfg.tickers), [*cfg.factors, "RF"]
    closes = prices.loc[:, tickers].astype(np.float64).sort_index()
    # close-to-close on consecutive price dates; a missing close gives NaN, never a fill
    returns = closes / closes.shift(1) - 1.0
    facs = factors.loc[:, factor_cols].astype(np.float64).sort_index()
    start = pd.Timestamp(cfg.start)
    end = pd.Timestamp(cfg.end) if cfg.end else min(returns.index.max(), facs.index.max())

    def window(df: pd.DataFrame) -> pd.DataFrame:
        return df.loc[(df.index >= start) & (df.index <= end)]

    r_win, f_win = window(returns), window(facs)
    dropped = []
    for day in r_win.index.union(f_win.index):
        if day not in f_win.index:
            reason = "no factors"
        elif day not in r_win.index:
            reason = "no prices"
        else:
            missing = [t for t in tickers if not np.isfinite(r_win.at[day, t])]
            bad = [c for c in factor_cols if not np.isfinite(f_win.at[day, c])]
            if not missing and not bad:
                continue
            reason = (
                "no return for " + ", ".join(missing) if missing else "missing " + ", ".join(bad)
            )
        dropped.append({"date": _iso(day), "reason": reason})
    keep = r_win.index.intersection(f_win.index).difference(
        pd.DatetimeIndex([d["date"] for d in dropped])
    )
    f_keep, r_keep = f_win.loc[keep], r_win.loc[keep]
    excess = 100.0 * r_keep - f_keep["RF"].to_numpy()[:, None]
    panel = pd.concat([f_keep, excess], axis=1)
    panel.insert(0, "split", np.where(panel.index >= pd.Timestamp(cfg.test_start), "test", "train"))
    panel.index = pd.DatetimeIndex(panel.index, name="date")
    check_contract(panel, cfg)
    n_test = int((panel["split"] == "test").sum())
    meta = {
        "raw_sha256": dict(sorted(raw_sha256.items())),
        "data_id": data_id(panel),
        "columns": list(panel.columns),
        "window": {
            "start": cfg.start.isoformat(),
            "end": cfg.end.isoformat() if cfg.end else None,
            "test_start": cfg.test_start.isoformat(),
            "first": _iso(panel.index[0]),
            "last": _iso(panel.index[-1]),
        },
        "sources": {
            "etf_prices": {"first": _iso(prices.index.min()), "last": _iso(prices.index.max())},
            "french_factors": {
                "first": _iso(factors.index.min()),
                "last": _iso(factors.index.max()),
            },
        },
        "T": len(panel),
        "T_train": len(panel) - n_test,
        "T_test": n_test,
        "dropped_dates": dropped,
    }
    return panel, meta


def check_contract(panel: pd.DataFrame, cfg: DataConfig) -> None:
    """Raise ValueError unless the panel meets the contract of SPEC 3.3."""
    expected = ["split", *cfg.factors, "RF", *cfg.tickers]
    if list(panel.columns) != expected:
        raise ValueError(f"panel columns {list(panel.columns)} differ from {expected}")
    index = panel.index
    if not isinstance(index, pd.DatetimeIndex) or index.name != "date" or index.tz is not None:
        raise ValueError("panel index must be a timezone-naive DatetimeIndex named 'date'")
    if not (index.is_unique and index.is_monotonic_increasing):
        raise ValueError("panel dates must be unique and strictly increasing")
    split = panel["split"].astype(str)
    if not split.isin(SPLITS).all():
        raise ValueError("panel split must be 'train' or 'test'")
    is_test = (split == "test").to_numpy()
    if is_test.any() and not is_test[np.argmax(is_test) :].all():
        raise ValueError("every train day must come before every test day")
    numeric = panel.drop(columns="split")
    if any(dtype != np.float64 for dtype in numeric.dtypes):
        raise ValueError("panel numeric columns must be float64")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("panel values must be finite, with no missing value")


def data_id(panel: pd.DataFrame) -> str:
    """First 16 hex characters of the SHA-256 of column names, dates as int64 days and the
    float64 values in C order (SPEC 3.3). PLAN D4."""
    digest = hashlib.sha256()
    digest.update(",".join(map(str, panel.columns)).encode("utf-8"))
    days = panel.index.to_numpy().astype("datetime64[D]").astype("<i8")
    digest.update(days.tobytes())
    values = panel.drop(columns="split").to_numpy(dtype="<f8")
    digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()[:16]


def save_panel(panel: pd.DataFrame, meta: dict[str, Any], processed_dir: Path) -> Path:
    """Write PANEL_FILE and PANEL_META_FILE into processed_dir, which is Config.processed_dir
    (data/processed/<experiment>/), so experiments never overwrite each other (SPEC 3.3)."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    path = processed_dir / PANEL_FILE
    panel.to_parquet(path)
    text = json.dumps(meta, indent=2, sort_keys=True) + "\n"
    (processed_dir / PANEL_META_FILE).write_text(text, encoding="utf-8", newline="\n")
    return path


def to_arrays(panel: pd.DataFrame, cfg: DataConfig) -> PanelArrays:
    """Convert the stored panel to PanelArrays, checking the contract. PLAN D4."""
    check_contract(panel, cfg)
    return PanelArrays(
        dates=panel.index.to_numpy().astype("datetime64[D]"),
        F=panel.loc[:, list(cfg.factors)].to_numpy(dtype=np.float64),
        Y=panel.loc[:, list(cfg.tickers)].to_numpy(dtype=np.float64),
        test_mask=(panel["split"].astype(str) == "test").to_numpy(),
        factor_names=tuple(cfg.factors),
        tickers=tuple(cfg.tickers),
    )


def load_panel(processed_dir: Path) -> pd.DataFrame:
    """Read processed_dir / PANEL_FILE, where processed_dir is Config.processed_dir
    (data/processed/<experiment>/), so experiments never read each other's panels. PLAN D4."""
    return pd.read_parquet(processed_dir / PANEL_FILE)
