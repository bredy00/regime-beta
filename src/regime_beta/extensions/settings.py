"""Fixed settings of the exploratory extensions (not in the locked configs)."""

from __future__ import annotations

TAIL_LEVELS = (0.01, 0.05)  # backtest tail probabilities
DQ_LAGS = 4  # lagged hits in the dynamic quantile test
HORIZONS = (1, 5, 21)  # trading days, volatility propagator backtest
BENCHMARK_WINDOW = 63  # trading days of the rolling-variance benchmark
TD_GAMMAS = (0.9, 0.98)  # discount factors: about 10 and 50 trading days
TD_LAMBDA = 0.8  # eligibility-trace decay of LSTD(lambda)
TD_BOOT = 499  # stationary-bootstrap resamples of the LSTD(0) weights
W_WINDOW = 63  # trading days in the rolling empirical distribution
W_SIMULATIONS = 200  # panels simulated from the fit for the Wasserstein reversion check
W_HORIZONS = (1, 5, 10, 21, 42, 63, 126, 252)  # model reversion curve
