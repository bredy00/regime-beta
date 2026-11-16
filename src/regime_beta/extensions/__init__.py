"""Exploratory extensions requested by the owner on 2026-11-16: backtests, network
modulators, volatility propagators, temporal-difference methods, Wasserstein mean reversion,
health checks and resource guards.

Nothing here is pre-registered. These modules measure how well the locked methods of SPEC
sections 1 to 8 are calibrated; they never change a locked setting, never feed a
pre-registered decision, and write their artifacts beside results/<experiment>/, not into
it. Making any of them part of the analysis needs an amendment (SPEC 9.9, 15).
"""
