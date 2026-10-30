"""Quality gates of SPEC 3.4."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from regime_beta.config import QAConfig


@dataclass
class QAReport:
    fails: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, object] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.fails


def _day(ts: pd.Timestamp) -> str:
    return ts.date().isoformat()


def _zero_runs(closes: pd.Series, min_run: int) -> list[dict[str, object]]:
    """Runs of at least min_run consecutive zero returns (equal consecutive closes)."""
    runs, start, length = [], None, 0
    zero = (closes == closes.shift(1)) & closes.notna()
    for day, is_zero in zero.items():
        if is_zero:
            start, length = (start or day), length + 1
            continue
        if length >= min_run:
            runs.append({"start": _day(start), "days": length})
        start, length = None, 0
    if length >= min_run:
        runs.append({"start": _day(start), "days": length})
    return runs


def run_checks(
    panel: pd.DataFrame,
    prices: pd.DataFrame,
    factors: pd.DataFrame,
    cfg: QAConfig,
    end: date | None,
) -> QAReport:
    """Every FAIL and WARN rule of SPEC 3.4, including the lead-lag alignment gate and the
    window-end gate (the last panel date at most cfg.end_gap_days before end; skipped when end
    is None). Lag k pairs the equal-weighted sector excess return on day t with Mkt-RF on day
    t - k. PLAN D5, test T25."""
    with np.errstate(all="ignore"):  # a non-finite panel fails its own gate; no noise here
        return _checks(panel, prices, factors, cfg, end)


def _checks(
    panel: pd.DataFrame,
    prices: pd.DataFrame,
    factors: pd.DataFrame,
    cfg: QAConfig,
    end: date | None,
) -> QAReport:
    report = QAReport()
    fails, warns, details = report.fails, report.warnings, report.details
    if panel.empty:
        fails.append("panel: no day survived the join")
        return report
    rf_at = panel.columns.get_loc("RF")
    tickers = list(panel.columns[rf_at + 1 :])
    first = panel.index[0]
    last = pd.Timestamp(end) if end is not None else panel.index[-1]

    def in_window(index: pd.Index) -> pd.Index:
        return index[(index >= first) & (index <= last)]

    for name, frame in (("prices", prices), ("factors", factors)):
        if not frame.index.is_unique:
            fails.append(f"dates: the {name} source has duplicate dates")
        elif not frame.index.is_monotonic_increasing:
            fails.append(f"dates: the {name} source is not in increasing date order")

    factor_days = in_window(factors.index.unique())
    coverage = {t: float(prices[t].reindex(factor_days).notna().mean()) for t in tickers}
    low = {t: c for t, c in coverage.items() if c < cfg.min_coverage}
    if low:
        listed = ", ".join(f"{t} {c:.1%}" for t, c in low.items())
        fails.append(f"coverage: below {cfg.min_coverage:.0%} of the factor dates: {listed}")

    numeric = panel.drop(columns="split").to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        fails.append("finite values: the panel holds NaN or infinity")

    rf = panel["RF"]
    lo, hi = cfg.rf_range
    outside = int(((rf < lo) | (rf > hi)).sum())
    if outside:
        fails.append(
            f"risk-free rate: {outside} days outside [{lo}, {hi}] %/day "
            f"(min {rf.min():.4f}, max {rf.max():.4f})"
        )

    ew = panel[tickers].mean(axis=1)
    mkt = panel["Mkt-RF"]
    corr = {k: float(ew.corr(mkt.shift(k))) for k in (-1, 0, 1)}
    side = max(abs(corr[-1]), abs(corr[1]))
    if not corr[0] - side >= cfg.alignment_margin:
        fails.append(
            f"alignment: lag-0 correlation {corr[0]:.3f} beats lags -1 and +1 "
            f"({corr[-1]:.3f}, {corr[1]:.3f}) by {corr[0] - side:.3f}, "
            f"less than {cfg.alignment_margin}"
        )

    n_train = int((panel["split"].astype(str) == "train").sum())
    n_test = len(panel) - n_train
    if n_train < cfg.min_train_days or n_test < cfg.min_test_days:
        fails.append(
            f"split: {n_train} train and {n_test} test days; at least "
            f"{cfg.min_train_days} and {cfg.min_test_days} are needed"
        )

    gap = None
    if end is not None:
        gap = (pd.Timestamp(end) - panel.index[-1]).days
        if gap > cfg.end_gap_days:
            fails.append(
                f"window end: the last panel date {_day(panel.index[-1])} is {gap} days before "
                f"data.end {end.isoformat()}, more than {cfg.end_gap_days}; a source stops early"
            )

    big = panel[tickers].stack()
    big = big[big.abs() > cfg.max_abs_return]
    large = [{"date": _day(d), "ticker": t, "excess": float(v)} for (d, t), v in big.items()]
    if large:
        warns.append(f"large moves: {len(large)} daily excess returns above {cfg.max_abs_return}%")

    window_prices = prices.loc[(prices.index >= first) & (prices.index <= last)]
    stale = [
        {"ticker": t, **run}
        for t in tickers
        for run in _zero_runs(window_prices[t], cfg.max_zero_run)
    ]
    if stale:
        warns.append(f"stale prices: {len(stale)} runs of {cfg.max_zero_run}+ zero returns")

    price_days = in_window(prices.index.unique())
    only_prices = [_day(d) for d in price_days.difference(factor_days)]
    only_factors = [_day(d) for d in factor_days.difference(price_days)]
    if only_prices or only_factors:
        warns.append(
            f"calendar: {len(only_prices)} dates only in prices, "
            f"{len(only_factors)} only in factors"
        )

    details.update(
        {
            "first": _day(first),
            "last": _day(panel.index[-1]),
            "end": end.isoformat() if end is not None else None,
            "end_gap_days": gap,
            "T": len(panel),
            "T_train": n_train,
            "T_test": n_test,
            "lag_corr": {"-1": corr[-1], "0": corr[0], "+1": corr[1]},
            "coverage": coverage,
            "rf": {"mean": float(rf.mean()), "min": float(rf.min()), "max": float(rf.max())},
            "daily_sd": {t: float(panel[t].std()) for t in tickers},
            "large_moves": large,
            "stale_runs": stale,
            "calendar_only_prices": only_prices,
            "calendar_only_factors": only_factors,
        }
    )
    return report


def format_report(report: QAReport) -> str:
    """The QA report as ASCII lines for the console (SPEC 9.8)."""
    d = report.details
    lines = ["QA report (SPEC 3.4)"]
    if d:
        corr = d["lag_corr"]
        lines += [
            f"  window: {d['first']} to {d['last']} "
            f"(data.end {d['end']}, gap {d['end_gap_days']} days)",
            f"  days: {d['T']} ({d['T_train']} train, {d['T_test']} test)",
            f"  alignment corr: lag -1 {corr['-1']:.3f}, lag 0 {corr['0']:.3f}, "
            f"lag +1 {corr['+1']:.3f}",
            f"  RF %/day: mean {d['rf']['mean']:.4f}, min {d['rf']['min']:.4f}, "
            f"max {d['rf']['max']:.4f}",
            "  coverage: " + ", ".join(f"{t} {c:.1%}" for t, c in d["coverage"].items()),
            "  daily sd %: " + ", ".join(f"{t} {s:.2f}" for t, s in d["daily_sd"].items()),
        ]
    lines += [f"  FAIL {f}" for f in report.fails] or ["  FAIL none"]
    lines += [f"  WARN {w}" for w in report.warnings] or ["  WARN none"]
    text = "\n".join(lines)
    return text.encode("ascii", errors="replace").decode("ascii")
