"""Resource and connectivity guards (exploratory health fix): what a long run cannot check by
itself before it starts.

- memory: physical and available RAM (Windows API or /proc/meminfo) and the Hessian plan the
  resource guard of inference.refine picks for a model shape, with its peak memory;
- the IB Gateway: whether its API port accepts a TCP connection (no API session is opened);
- disk space under a path.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import socket
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from regime_beta.inference import refine
from regime_beta.model.params import Params, to_unconstrained
from regime_beta.model.spec import ModelSpec

GB = 2.0**30


def memory_status() -> dict[str, float] | None:
    """Total and available physical memory in GB, or None when unknown."""
    if sys.platform == "win32":

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong)
                for name in ("total", "avail", "page_total", "page_avail", "virt_total",
                             "virt_avail", "ext_avail")
            ]  # fmt: skip

        status = Status()
        status.length = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {"total": status.total / GB, "available": status.avail / GB}
        return None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values = {}
        for line in meminfo.read_text().splitlines():
            name, _, rest = line.partition(":")
            values[name] = float(rest.split()[0]) * 1024 / GB
        return {
            "total": values.get("MemTotal", np.nan),
            "available": values.get("MemAvailable", np.nan),
        }
    return None


def disk_free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / GB


def gateway_open(timeout: float = 2.0) -> tuple[bool, str]:
    """(open, address) of the IB Gateway API port from REGIME_BETA_IB_HOST and _PORT."""
    host = os.environ.get("REGIME_BETA_IB_HOST", "127.0.0.1")
    port = int(os.environ.get("REGIME_BETA_IB_PORT", "4001"))
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, f"{host}:{port}"
    except OSError:
        return False, f"{host}:{port}"


def neutral_params(spec: ModelSpec) -> Params:
    """Valid parameters of a model shape, for planning compilations without data."""
    k, f, n = spec.K, spec.F, spec.N
    nu = jnp.full(k, spec.nu_init)
    empty = jnp.zeros((0,))
    return Params(
        A=jnp.full((k, k), 0.05 / max(k - 1, 1)) + (0.95 - 0.05 / max(k - 1, 1)) * jnp.eye(k)
        if k > 1 else jnp.ones((1, 1)),
        mu=jnp.zeros((k, f)) if spec.factor_block else empty,
        sigma_f=jnp.tile(jnp.eye(f), (k, 1, 1)) if spec.factor_block else empty,
        nu_f=nu if spec.has_nu_f else empty,
        B=jnp.zeros((k, f + 1, n)),
        sigma_e=jnp.tile(jnp.eye(n), (k, 1, 1)),
        nu_e=nu if spec.has_nu_e else empty,
    )  # fmt: skip


def hessian_plan(spec: ModelSpec, days: int) -> dict[str, float]:
    """The Hessian block the resource guard picks for this shape and its peak memory (GB)."""
    params = neutral_params(spec)
    eta = np.asarray(to_unconstrained(params, spec))
    F, Y = jnp.zeros((days, spec.F)), jnp.zeros((days, spec.N))
    mask = jnp.ones(days)
    block = refine.hessian_block(eta, F, Y, mask, None, spec)
    lowered = refine._hessian_columns.lower(
        jnp.asarray(eta), jnp.zeros((block, eta.size)), F, Y, mask, None, spec=spec
    )
    peak = lowered.compile().memory_analysis().temp_size_in_bytes / GB
    return {"directions": float(eta.size), "block": float(block), "peak_gb": float(peak)}
