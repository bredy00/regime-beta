"""Regime-switching Fama-French five-factor betas for US sector ETFs (Stage 1).

Importing the package configures JAX before any array exists (SPEC 2, 9.1):
the CPU backend unless JAX_PLATFORMS is already set, and 64-bit floats always.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

from importlib.metadata import PackageNotFoundError, version  # noqa: E402

try:
    __version__ = version("regime-beta")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0.0.0"

__all__ = ["__version__"]
