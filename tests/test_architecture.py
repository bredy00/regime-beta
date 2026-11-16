"""T29: layers import downwards only, with absolute imports (SPEC 9.1)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import regime_beta

PKG = Path(regime_beta.__file__).resolve().parent
ALLOWED: dict[str, set[str]] = {
    "__init__": set(),
    "config": set(),
    "prereg": {"config"},
    "core": set(),
    "data": {"config", "core"},
    "model": {"config", "core"},
    "inference": {"config", "core", "model"},
    "evaluation": {"config", "core", "model", "inference"},
    "extensions": {"config", "core", "model", "inference", "evaluation"},
    "experiment": {"config", "core", "data", "model", "inference", "evaluation", "extensions"},
    "report": {"config", "core", "model", "evaluation", "experiment"},
    "cli": {"config", "experiment", "report", "prereg"},
}
MODULES = sorted(PKG.rglob("*.py"))


def layer_of(path: Path) -> str:
    parts = path.relative_to(PKG).parts
    return parts[0].removesuffix(".py") if len(parts) == 1 else parts[0]


def imports_of(path: Path) -> tuple[set[str], list[int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    layers: set[str] = set()
    relative: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("regime_beta."):
                    layers.add(alias.name.split(".")[1])
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                relative.append(node.lineno)
            elif node.module and node.module.startswith("regime_beta."):
                layers.add(node.module.split(".")[1])
            elif node.module == "regime_beta":
                layers.update(alias.name for alias in node.names)
    return layers, relative


def test_every_layer_is_known() -> None:
    assert {layer_of(p) for p in MODULES} <= set(ALLOWED)


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(PKG)))
def test_imports_respect_layers(path: Path) -> None:
    layer = layer_of(path)
    layers, relative = imports_of(path)
    assert not relative, f"relative imports at lines {relative}; use absolute imports"
    bad = layers - ALLOWED[layer] - {layer}
    assert not bad, f"{layer} must not import {sorted(bad)}"
