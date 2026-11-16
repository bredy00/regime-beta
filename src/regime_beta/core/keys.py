"""Keyed random streams (SPEC 9.6).

key_for(seed, purpose, *ids) folds a purpose id and then each integer id into
jax.random.key(seed). Streams therefore do not depend on the order in which fits
run: adding a new K later leaves every existing result unchanged.
"""

from __future__ import annotations

import jax

INIT = 1
BOOTSTRAP = 2
ROLLING = 3
TEST = 4
SOURCE = 5  # the factor-only HMM of the regime-source diagnostic (SPEC 8.9)
EXTENSION = 6  # the exploratory extensions (not pre-registered; owner request 2026-11-16)
PURPOSES = {
    INIT: "init", BOOTSTRAP: "bootstrap", ROLLING: "rolling", TEST: "test", SOURCE: "source",
    EXTENSION: "extension",
}  # fmt: skip
_UINT32 = 2**32


def key_for(seed: int, purpose: int, *ids: int) -> jax.Array:
    """Return the key for one purpose and a sequence of non-negative integer ids."""
    if purpose not in PURPOSES:
        raise ValueError(f"unknown purpose {purpose!r}; use one of {sorted(PURPOSES)}")
    if not 0 <= seed < 2**63:
        raise ValueError("seed must lie in [0, 2^63)")
    key = jax.random.fold_in(jax.random.key(seed), purpose)
    for i in ids:
        if not 0 <= int(i) < _UINT32:
            raise ValueError(f"key ids must lie in [0, 2^32), got {i!r}")
        key = jax.random.fold_in(key, int(i))
    return key
