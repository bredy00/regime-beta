"""Temporal-difference methods (exploratory): learn the discounted future market variance from
the data, model-free, and compare it with what the fitted chain implies.

Features x_t are the filtered regime probabilities and the reward of the step t -> t+1 is
r_{t+1}, the squared market return. The value V(x_t) = sum_{j>=1} gamma^(j-1) E[r_{t+j} | I_t]
is linear in x_t, V = x_t' w. Under the model E[r_{t+j} | I_t] = x_t A^j v with
v_k = E[r^2 | k], so
    w_model = A (I - gamma A)^-1 v.
TD learns w from the transitions (x_t, r_{t+1}, x_{t+1}) alone: LSTD(lambda) (Bradtke and Barto
1996; Boyan 2002) solves the TD fixed point in closed form, and online TD(lambda) (Sutton 1988)
approaches it with eligibility traces. When the regime dynamics and variances are right,
w_TD is close to w_model. The gap, with a stationary-bootstrap Wald test on LSTD(0), measures
how well the model's dynamics are calibrated to the realised volatility.
"""

from __future__ import annotations

import jax
import numpy as np
from scipy import stats

from regime_beta.core.stats import stationary_bootstrap_indices

RIDGE = 1e-10  # keeps the LSTD system solvable when a regime is never visited


def model_weights(A: np.ndarray, v: np.ndarray, gamma: float) -> np.ndarray:
    """w_model = (I - gamma A)^-1 A v (A commutes with its resolvent)."""
    A = np.asarray(A, dtype=np.float64)
    return np.linalg.solve(np.eye(A.shape[0]) - gamma * A, A @ np.asarray(v, dtype=np.float64))


def _system(
    x: np.ndarray, r: np.ndarray, gamma: float, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    x, r = np.asarray(x, dtype=np.float64), np.asarray(r, dtype=np.float64)
    if lam == 0.0:
        z = x[:-1]
    else:
        z = np.empty_like(x[:-1])
        trace = np.zeros(x.shape[1])
        for t in range(x.shape[0] - 1):
            trace = gamma * lam * trace + x[t]
            z[t] = trace
    M = z.T @ (x[:-1] - gamma * x[1:])
    b = z.T @ r[1:]
    return M, b


def lstd(x: np.ndarray, r: np.ndarray, gamma: float, lam: float = 0.0) -> np.ndarray:
    """LSTD(lambda): the TD fixed point sum_t z_t (x_t - gamma x_{t+1})' w = sum_t z_t r_{t+1}."""
    M, b = _system(x, r, gamma, lam)
    return np.linalg.solve(M + RIDGE * np.eye(M.shape[0]), b)


def td_lambda(
    x: np.ndarray, r: np.ndarray, gamma: float, lam: float, step: float = 0.05, sweeps: int = 30
) -> np.ndarray:
    """Online TD(lambda) with accumulating traces and a step size decaying over the sweeps."""
    x, r = np.asarray(x, dtype=np.float64), np.asarray(r, dtype=np.float64)
    scale = float(np.mean(r))
    w = np.zeros(x.shape[1])
    for sweep in range(sweeps):
        alpha = step / (1.0 + sweep)
        trace = np.zeros_like(w)
        for t in range(x.shape[0] - 1):
            trace = gamma * lam * trace + x[t]
            delta = r[t + 1] / scale + gamma * x[t + 1] @ w - x[t] @ w
            w = w + alpha * delta * trace
    return w * scale


def td_check(
    x: np.ndarray,
    r: np.ndarray,
    A: np.ndarray,
    v: np.ndarray,
    gamma: float,
    key: jax.Array,
    n_boot: int,
    lam: float = 0.8,
) -> dict[str, object]:
    """LSTD(0) and LSTD(lambda) against w_model; stationary-bootstrap covariance of LSTD(0)
    over transitions (mean block ceil(n^(1/3))) and the Wald p-value of w_LSTD = w_model."""
    w_model = model_weights(A, v, gamma)
    w0 = lstd(x, r, gamma, 0.0)
    n = np.asarray(x).shape[0] - 1
    block = int(np.ceil(n ** (1 / 3)))
    idx = stationary_bootstrap_indices(key, n, n_boot, block)
    xs, xn, rn = np.asarray(x)[:-1], np.asarray(x)[1:], np.asarray(r)[1:]
    draws = []
    for row in idx:
        M = xs[row].T @ (xs[row] - gamma * xn[row])
        draws.append(np.linalg.solve(M + RIDGE * np.eye(M.shape[0]), xs[row].T @ rn[row]))
    cov = np.cov(np.array(draws).T)
    d = w0 - w_model
    wald = float(d @ np.linalg.pinv(cov) @ d)
    return {
        "gamma": gamma, "w_model": w_model.tolist(), "w_lstd0": w0.tolist(),
        "w_lstd_lambda": lstd(x, r, gamma, lam).tolist(), "lambda": lam,
        "se_lstd0": np.sqrt(np.diag(cov)).tolist(), "ratio": (w0 / w_model).tolist(),
        "wald": wald, "p_value": float(stats.chi2.sf(wald, w0.size)), "n": n,
    }  # fmt: skip
