"""Health check of every procedure (exploratory): the environment, the numerical procedures
on a small simulated panel, the artifacts of a run and the connections.

Each check returns PASS, WARN or FAIL with the measured value, the threshold and the time it
took. FAIL means a procedure does not do what SPEC says; WARN means a condition to look at
before a long run (low memory, a closed gateway port, a dirty working tree).
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from regime_beta.config import Config
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import EXTENSION, INIT, key_for
from regime_beta.extensions import guards
from regime_beta.inference import em, information, refine, robust
from regime_beta.inference.bootstrap import bootstrap
from regime_beta.model import likelihood, simulate
from regime_beta.model.params import Params, from_unconstrained, to_unconstrained
from regime_beta.model.spec import ModelSpec


@dataclass(frozen=True)
class Check:
    area: str
    name: str
    status: str  # PASS, WARN or FAIL
    value: str
    threshold: str
    seconds: float


def _status(ok: bool, warn_only: bool = False) -> str:
    return "PASS" if ok else ("WARN" if warn_only else "FAIL")


def _run(area: str, name: str, threshold: str, body: Callable[[], tuple[bool, str]],
         warn_only: bool = False) -> Check:  # fmt: skip
    start = time.perf_counter()
    try:
        ok, value = body()
        status = _status(ok, warn_only)
    except Exception as exc:  # a crashing procedure is a failed check, not a crashed report
        status, value = "FAIL", f"{type(exc).__name__}: {exc}"[:160]
    return Check(area, name, status, value, threshold, time.perf_counter() - start)


def environment_checks(root: Path) -> list[Check]:
    def memory() -> tuple[bool, str]:
        mem = guards.memory_status()
        if mem is None:
            return False, "unknown"
        return mem["available"] >= 2.0, f"{mem['available']:.1f} of {mem['total']:.1f} GB free"

    def git_clean() -> tuple[bool, str]:
        out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                             cwd=root, check=False).stdout.strip()  # fmt: skip
        return not out, "clean" if not out else f"{len(out.splitlines())} changed paths"

    return [
        _run("environment", "float64 enabled", "float64",
             lambda: (jnp.zeros(1).dtype == jnp.float64, str(jnp.zeros(1).dtype))),
        _run("environment", "backend", "cpu", lambda: (jax.default_backend() == "cpu",
                                                         jax.default_backend())),
        _run("environment", "memory", ">= 2 GB available", memory, warn_only=True),
        _run("environment", "disk", ">= 2 GB free",
             lambda: (guards.disk_free_gb(root) >= 2.0, f"{guards.disk_free_gb(root):.1f} GB"),
             warn_only=True),
        _run("environment", "working tree", "clean", git_clean, warn_only=True),
    ]  # fmt: skip


def numerical_checks(est: object, seed: int = 500) -> list[Check]:
    """Every numerical procedure on a simulated K = 2 panel (N = 3, F = 2, T = 600)."""
    spec = ModelSpec(K=2, N=3, F=2)
    truth = _truth(spec, seed)
    f, y, _ = simulate.simulate(truth, spec, 600, key_for(seed, EXTENSION, 1))
    panel = PanelArrays(np.arange(600).astype("datetime64[D]"), np.asarray(f), np.asarray(y),
                        np.zeros(600, bool), ("f0", "f1"), ("a", "b", "c"))  # fmt: skip
    small = replace(est, n_short=8, n_long=3)
    state: dict[str, object] = {}

    def fit() -> tuple[bool, str]:
        state["fit"] = em.fit(panel, spec, small, key_for(seed, INIT, 2, 0, 0))
        cert = state["fit"].certificate
        return cert.certified, f"certified {cert.certified}, max|grad| {cert.grad_max_abs:.1e}"

    def newton() -> tuple[bool, str]:
        grad = state["fit"].certificate.grad_max_abs
        return grad <= small.newton_gtol, f"{grad:.1e}"

    def info() -> tuple[bool, str]:
        state["info"] = information.observed_information(state["fit"], panel, None)
        i = state["info"]
        cond = i.eig_max / i.eig_min if i.eig_min > 0 else np.inf
        return i.positive_definite and cond <= small.info_max_condition, f"cond {cond:.2e}"

    def scores() -> tuple[bool, str]:
        start = em.fit_result(truth, f, y, jnp.ones(600), spec, None, {"n_days": 600})
        S = robust.scores(start, panel)
        eta = to_unconstrained(truth, spec)

        def loglik(e: jax.Array) -> jax.Array:
            return likelihood.posterior(from_unconstrained(e, spec), f, y, spec).loglik

        grad = np.asarray(jax.grad(loglik)(eta))
        err = float(np.max(np.abs(S.sum(axis=0) - grad)) / np.max(np.abs(grad)))
        return err <= 1e-9, f"{err:.1e}"

    def robust_ratio() -> tuple[bool, str]:
        fit_, i = state["fit"], state["info"]
        params_of = information.params_of(fit_)

        def loadings(e: jax.Array) -> jax.Array:
            return params_of(e).B[:, 1:, :].reshape(-1)

        G = np.asarray(jax.jacrev(loadings)(i.eta))
        psi = robust.influence(robust.scores(fit_, panel), np.asarray(i.info), G)
        se_rob = robust.robust_se(psi, "auto")[0]
        se_obs = np.asarray(information.delta_method(loadings, i)[1])
        ratio = float(np.median(se_rob / se_obs))
        return 0.8 <= ratio <= 1.25, f"median se_rob/se_obs {ratio:.3f}"

    def hessian() -> tuple[bool, str]:
        fit_ = state["fit"]
        eta = np.asarray(to_unconstrained(fit_.params, spec))
        blocked = refine.Objective(fit_, panel, None).information(eta, np.arange(eta.size))

        def objective(e: jax.Array) -> jax.Array:
            return likelihood.objective(from_unconstrained(e, spec), f, y, spec, None)

        dense = -np.asarray(jax.hessian(objective)(jnp.asarray(eta)))
        err = float(np.max(np.abs(blocked - 0.5 * (dense + dense.T))) / np.max(np.abs(dense)))
        return err <= 1e-10, f"{err:.1e}"

    def masked() -> tuple[bool, str]:
        mask = jnp.asarray(np.arange(600) < 450, dtype=jnp.float64)
        a = likelihood.posterior(truth, f, y, spec, mask)
        b = likelihood.posterior(truth, f[:450], y[:450], spec)
        err = float(abs(a.loglik - b.loglik) / abs(b.loglik))
        err = max(err, float(np.max(np.abs(np.asarray(a.gamma)[:450] - np.asarray(b.gamma)))))
        return err <= 1e-12, f"{err:.1e}"

    def determinism() -> tuple[bool, str]:
        again = em.fit(panel, spec, small, key_for(seed, INIT, 2, 0, 0))
        first = state["fit"].params
        same = again.objective == state["fit"].objective and all(
            np.array_equal(np.asarray(getattr(again.params, n)), np.asarray(getattr(first, n)))
            for n in Params._fields
        )
        return bool(same), "bitwise identical" if same else "differs"

    def monotone() -> tuple[bool, str]:
        params, objs = truth, []
        for _ in range(30):
            params, obj = em.em_step(params, f, y, jnp.ones(600), None, spec)
            objs.append(float(obj))
        drops = np.diff(objs) < -1e-9 * np.abs(np.asarray(objs[:-1]))
        return not drops.any(), f"{int(drops.sum())} drops in 30 steps"

    def boot() -> tuple[bool, str]:
        from regime_beta.config import InferenceConfig

        inf = InferenceConfig(True, True, "auto", 19, False, "analysis", 0.05, "posterior")
        result = bootstrap(state["fit"], panel, small, inf)
        share = result.n_excluded / result.n_requested
        why = result.reasons or {}
        return share <= 0.05, (
            f"{result.n_requested - result.n_excluded} of 19 kept "
            f"({why.get('degenerate', 0)} degenerate, {why.get('not converged', 0)} not converged)"
        )

    return [
        _run("procedures", "small-EM, polish, Newton, certificate", "certified", fit),
        _run("procedures", "Newton gradient", f"<= {small.newton_gtol:g}", newton),
        _run("procedures", "observed information", "PD, cond <= 1e10", info),
        _run("procedures", "per-day scores sum to the gradient", "<= 1e-9 relative", scores),
        _run("procedures", "robust against observed errors", "median in [0.8, 1.25]", robust_ratio),
        _run("procedures", "blocked Hessian equals jax.hessian", "<= 1e-10", hessian),
        _run("procedures", "masked prefix equals truncated arrays", "<= 1e-12", masked),
        _run("procedures", "determinism of the fit", "bitwise identical", determinism),
        _run("procedures", "EM never lowers the objective", "no drop > 1e-9", monotone),
        _run("procedures", "parametric bootstrap", "<= 5% excluded", boot),
    ]


def _truth(spec: ModelSpec, seed: int) -> Params:
    """Well-separated K = 2 parameters for the procedure checks."""
    k = jax.random.split(key_for(seed, EXTENSION, 0), 3)
    B = jnp.concatenate(
        [0.02 * jnp.ones((2, 1, 3)), 1.0 + 0.3 * jax.random.normal(k[0], (2, 2, 3))], axis=1
    )
    return Params(
        A=jnp.array([[0.97, 0.03], [0.05, 0.95]]),
        mu=jnp.array([[0.05, 0.0], [-0.1, 0.02]]),
        sigma_f=jnp.stack([0.5 * jnp.eye(2), 2.0 * jnp.eye(2)]),
        nu_f=jnp.array([8.0, 6.0]),
        B=B,
        sigma_e=jnp.stack([0.4 * jnp.eye(3) + 0.1, 0.8 * jnp.eye(3) + 0.2]),
        nu_e=jnp.array([10.0, 7.0]),
    )


def connectivity_checks() -> list[Check]:
    def gateway() -> tuple[bool, str]:
        ok, address = guards.gateway_open()
        return ok, f"{address} {'accepts connections' if ok else 'closed'}"

    return [_run("connections", "IB Gateway API port", "open", gateway, warn_only=True)]


def as_frame(checks: list[Check]) -> pd.DataFrame:
    frame = pd.DataFrame([c.__dict__ for c in checks])
    for column in ("area", "name", "status", "value", "threshold"):
        frame[column] = frame[column].astype("string")
    return frame


def run_health(cfg: Config, root: Path) -> pd.DataFrame:
    """Every check; artifact checks are added by experiment.extend, which may read results."""
    checks = environment_checks(root) + numerical_checks(cfg.estimation) + connectivity_checks()
    return as_frame(checks)
