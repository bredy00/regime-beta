"""Network modulators (exploratory): how the market regime modulates the cross-sector network.

For each regime k, two networks of the N sectors:
- total: the correlations of Cov(y | k) = Bl' V_f Bl + V_e (SPEC 5.3), factors included;
- idiosyncratic: the partial correlations of the residual scale Sigma_e[k], what the factors
  leave over.
Every metric is a smooth function of the parameters, so the delta method gives se_obs and
se_rob as for the quantities of SPEC 5:
- absorption ratio (Kritzman, Li, Page and Rigobon 2011): the share of the standardised
  sectors' total variance in the first principal component;
- total connectedness (Diebold and Yilmaz 2012) of the static covariance: the generalised
  variance decomposition at horizon 0 gives theta_ij = R_ij^2, rows normalised; 100 times the
  mean off-diagonal row sum;
- average correlation (off-diagonal mean of R, or of |partial correlation|);
- eigenvector centrality of |R| with a zero diagonal, normalised to sum 1.
The regime is the modulator: contrasts are top minus bottom regime by market variance, as in
SPEC 5.5. These are second-moment quantities, so they carry the scale flag of SPEC 7.2.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from regime_beta.core.arrays import PanelArrays
from regime_beta.inference import information, robust
from regime_beta.inference.em import FitResult
from regime_beta.model.likelihood import PooledScale
from regime_beta.model.moments import regime_cov_y
from regime_beta.model.params import Params
from regime_beta.model.spec import ModelSpec

SCALARS = ("absorption", "connectedness", "average")


def correlation(cov: jax.Array) -> jax.Array:
    d = jnp.sqrt(jnp.diagonal(cov))
    return cov / jnp.outer(d, d)


def partial_correlation(cov: jax.Array) -> jax.Array:
    """-P_ij / sqrt(P_ii P_jj) with P the precision, by Cholesky solve; unit diagonal."""
    n = cov.shape[0]
    low = jnp.linalg.cholesky(cov)
    precision = jax.scipy.linalg.cho_solve((low, True), jnp.eye(n))
    d = jnp.sqrt(jnp.diagonal(precision))
    return (-precision / jnp.outer(d, d)).at[jnp.diag_indices(n)].set(1.0)


def absorption_ratio(cov: jax.Array, components: int = 1) -> jax.Array:
    eig = jnp.linalg.eigvalsh(correlation(cov))
    return jnp.sum(eig[-components:]) / cov.shape[0]


def total_connectedness(cov: jax.Array) -> jax.Array:
    r2 = correlation(cov) ** 2
    theta = r2 / jnp.sum(r2, axis=1, keepdims=True)
    return 100.0 * (jnp.sum(theta) - jnp.trace(theta)) / cov.shape[0]


def average_correlation(cov: jax.Array) -> jax.Array:
    n = cov.shape[0]
    return (jnp.sum(correlation(cov)) - n) / (n * (n - 1))


def average_partial(cov: jax.Array) -> jax.Array:
    n = cov.shape[0]
    return (jnp.sum(jnp.abs(partial_correlation(cov))) - n) / (n * (n - 1))


def eigen_centrality(cov: jax.Array) -> jax.Array:
    m = jnp.abs(correlation(cov)) - jnp.eye(cov.shape[0])
    vec = jnp.abs(jnp.linalg.eigh(m)[1][:, -1])
    return vec / jnp.sum(vec)


def network_quantities(
    params: Params, spec: ModelSpec, tickers: tuple[str, ...], V_f: jax.Array | None = None
) -> tuple[list[tuple[str, int, str]], jax.Array]:
    """Labels (quantity, regime, ticker) and values of every network metric, regime by regime,
    then the top-minus-bottom contrasts of the scalar metrics. Differentiable in params."""
    total = regime_cov_y(params, spec, V_f)
    labels: list[tuple[str, int, str]] = []
    values: list[jax.Array] = []
    scalars: dict[str, list[jax.Array]] = {}
    for k in range(spec.K):
        metrics = {
            "absorption_total": absorption_ratio(total[k]),
            "connectedness_total": total_connectedness(total[k]),
            "average_total": average_correlation(total[k]),
            "absorption_idio": absorption_ratio(params.sigma_e[k]),
            "connectedness_idio": total_connectedness(params.sigma_e[k]),
            "average_idio": average_partial(params.sigma_e[k]),
        }
        for name, value in metrics.items():
            labels.append((name, k, ""))
            values.append(value[None])
            scalars.setdefault(name, []).append(value)
        labels += [("centrality_total", k, t) for t in tickers]
        values.append(eigen_centrality(total[k]))
    if spec.K > 1:
        for name, per_regime in scalars.items():
            labels.append((f"{name}_contrast", -1, ""))
            values.append((per_regime[-1] - per_regime[0])[None])
    return labels, jnp.concatenate(values)


def network_table(
    fit: FitResult, panel: PanelArrays, sigma0: PooledScale | None, terms: int | str = "auto"
) -> pd.DataFrame:
    """Every network metric of the fit with se_obs (observed information) and se_rob (EWC on
    influence series), as for the estimates of SPEC 7.1 to 7.3. NaN errors when the
    information is not positive definite."""
    spec, tickers = fit.spec, panel.tickers
    V_f = fit.diagnostics.get("V_f")
    labels, values = network_quantities(fit.params, spec, tickers, V_f)
    q = len(labels)
    se_obs, se_rob = np.full(q, np.nan), np.full(q, np.nan)
    info = information.observed_information(fit, panel, sigma0)
    if info.cov_obs is not None:
        params_of = information.params_of(fit)

        def metrics(e: jax.Array) -> jax.Array:
            return network_quantities(params_of(e), spec, tickers, V_f)[1]

        G = np.asarray(jax.jacrev(metrics)(info.eta))
        se_obs = np.sqrt(np.maximum(np.einsum("qi,ij,qj->q", G, np.asarray(info.cov_obs), G), 0))
        psi = robust.influence(robust.scores(fit, panel), np.asarray(info.info), G)
        se_rob = robust.robust_se(psi, terms)[0]
    frame = pd.DataFrame({
        "quantity": [lab[0] for lab in labels], "regime": [lab[1] for lab in labels],
        "ticker": [lab[2] for lab in labels], "estimate": np.asarray(values),
        "se_obs": se_obs, "se_rob": se_rob, "scale_flag": True,
    })  # fmt: skip
    for column in ("quantity", "ticker"):
        frame[column] = frame[column].astype("string")
    return frame
