"""The resource guard, the health checks and the `extend` / `health` steps (exploratory,
owner request 2026-11-16)."""

from __future__ import annotations

import sys

import pytest

from regime_beta.config import load_config
from regime_beta.extensions import guards, health
from regime_beta.model.spec import ModelSpec


def test_the_guards_report_resources_and_plan_the_hessian(monkeypatch: pytest.MonkeyPatch) -> None:
    mem = guards.memory_status()
    if sys.platform == "win32":
        assert mem is not None and mem["total"] > mem["available"] > 0
    monkeypatch.setenv("REGIME_BETA_IB_PORT", "1")  # nothing listens on port 1
    assert guards.gateway_open(timeout=0.5) == (False, "127.0.0.1:1")
    plan = guards.hessian_plan(ModelSpec(K=2, N=3, F=2), 300)
    assert 1 <= plan["block"] <= 64 and plan["peak_gb"] > 0
    monkeypatch.setenv("REGIME_BETA_HESSIAN_MB", "0.001")  # a tiny budget forces one direction
    from regime_beta.inference import refine

    refine._BLOCK_SIZES.clear()
    assert guards.hessian_plan(ModelSpec(K=2, N=3, F=2), 301)["block"] == 1
    refine._BLOCK_SIZES.clear()


@pytest.mark.slow
def test_every_procedure_is_healthy() -> None:
    checks = health.numerical_checks(load_config("configs/default.toml").estimation)
    failed = [(c.name, c.value) for c in checks if c.status != "PASS"]
    assert not failed, failed
