"""Scaffold checks: the package imports and the CLI is wired."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

import regime_beta
from regime_beta.cli import COMMANDS, main

PKG = Path(regime_beta.__file__).resolve().parent
MODULES = sorted(
    ".".join(("regime_beta", *p.relative_to(PKG).with_suffix("").parts)).removesuffix(".__init__")
    for p in PKG.rglob("*.py")
)


def test_version_is_set() -> None:
    assert regime_beta.__version__ != "0.0.0"


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)


def test_cli_help_lists_every_command() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "regime_beta.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0
    for command in COMMANDS:
        assert command in out.stdout
    assert out.stdout.isascii()


def test_cli_reports_missing_config(tmp_path: Path) -> None:
    assert main(["fit", "--config", str(tmp_path / "missing.toml")]) == 2


def test_cli_rejects_bad_model_ids() -> None:
    with pytest.raises(SystemExit):
        main(["fit", "--models", "k3_joint"])
    beta_only = str(Path(__file__).resolve().parents[1] / "configs" / "ablation_beta_only.toml")
    assert main(["fit", "--config", beta_only, "--models", "k2_shared"]) == 2
