"""Model selection, analysis models, answer stability and fallbacks (T38, T45, T49, T31)."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from helpers import panel_of, random_params, realistic_design

from regime_beta.config import load_config
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.hmm import Posterior
from regime_beta.core.keys import INIT, TEST, key_for
from regime_beta.evaluation import selection
from regime_beta.inference import em
from regime_beta.inference.em import Certificate, FitResult
from regime_beta.model import simulate
from regime_beta.model.params import n_params
from regime_beta.model.spec import ModelSpec

DEFAULT = load_config("configs/default.toml")


def fake_fit(
    K: int,
    link: str,
    loglik: float,
    certified: bool = True,
    reliable: bool = True,
    competitive: list | None = None,
    entropy: float = 10.0,
) -> FitResult:
    spec = ModelSpec(K=K, N=3, F=2, scale_link=link)
    days = 5
    post = Posterior(
        loglik=jnp.asarray(loglik), gamma=jnp.full((days, K), 1.0 / K),
        xi=jnp.full((days - 1, K, K), 1.0 / K**2), filtered=jnp.full((days, K), 1.0 / K),
        predicted=jnp.full((days, K), 1.0 / K), joint_score=jnp.zeros(days),
        cond_score=jnp.zeros(days), entropy=jnp.asarray(entropy),
    )  # fmt: skip
    cert = Certificate(
        grad_max_abs=1e-11, eig_min=0.5, eig_max=50.0, condition=100.0, newton_steps=1,
        ridge_influence=1e-6, fixed={}, certified=certified,
        reason="" if certified else "gradient 1e-3 above 1e-06",
    )  # fmt: skip
    diagnostics = {
        "best_hits": 8 if reliable else 1, "reliable": reliable or K == 1, "n_degenerate": 0,
        "all_degenerate": False, "competitive": competitive or [],
    }  # fmt: skip
    return FitResult(spec, random_params(spec, seed=K), loglik, loglik - 0.5, post, None, cert,
                     diagnostics)  # fmt: skip


def table_of(rows: list[tuple[str, int, str, str, float, bool]]) -> pd.DataFrame:
    """Minimal selection tables: (model, K, link, sample, bic, eligible)."""
    return pd.DataFrame(rows, columns=["model", "K", "scale_link", "sample", "bic", "eligible"])


def grid(sample: str, bics: dict[str, float], eligible: set[str]) -> list[tuple]:
    out = []
    for model, bic in bics.items():
        k, link = int(model[1]), model.split("_", 1)[1]
        out.append((model, k, link, sample, bic, model in eligible))
    return out


# --- T38: M_star, the skipped ineligible minimum and the analysis model ---------------------


def test_the_selection_table_and_the_eligible_minimum() -> None:  # T38
    T = {"full": 2000, "train": 1500}
    fits = {
        ("k1_independent", "full"): fake_fit(1, "independent", -9000.0),
        ("k2_independent", "full"): fake_fit(2, "independent", -8500.0),
        ("k2_shared", "full"): fake_fit(2, "shared", -8400.0, reliable=False),
        ("k3_independent", "full"): fake_fit(3, "independent", -8300.0, certified=False),
    }
    table = selection.selection_table(fits, T, tolerance=0.05, min_regimes=3)
    assert tuple(table.columns) == selection.SELECTION_COLUMNS
    row = table.set_index("model").loc["k2_independent"]
    p = n_params(ModelSpec(K=2, N=3, F=2))
    assert row["n_params"] == p and row["aic"] == pytest.approx(17000.0 + 2 * p)
    assert row["bic"] == pytest.approx(17000.0 + p * np.log(2000))
    assert row["icl"] == pytest.approx(row["bic"] + 20.0)
    eligible = table.set_index("model")["eligible"].to_dict()
    assert eligible == {"k1_independent": True, "k2_independent": True, "k2_shared": False,
                        "k3_independent": False}  # fmt: skip
    reasons = table.set_index("model")["reason"]
    assert "unreliable" in reasons["k2_shared"] and "uncertified" in reasons["k3_independent"]
    assert table.loc[table["eligible"], "bic_weight"].sum() == pytest.approx(1.0)
    assert (table.loc[~table["eligible"], "bic_weight"] == 0).all()
    winner = selection.select(table, "full")
    assert winner == table.loc[table["eligible"]].sort_values("bic")["model"].iloc[0]
    assert selection.ineligible_minimum(table, "full") == "k2_shared"  # skipped and listed
    assert table.set_index("model").loc[winner, "selected"]


@pytest.mark.parametrize(
    ("bics", "eligible", "min_regimes", "sample", "expected"),
    [
        (
            {"k1_shared": 9.0, "k2_shared": 8.0, "k3_shared": 7.0},
            {"k1_shared", "k2_shared", "k3_shared"},
            3,
            "full",
            ("k3_shared", "selected"),
        ),
        (
            {"k2_shared": 7.0, "k3_shared": 8.0, "k3_independent": 7.5},
            {"k2_shared", "k3_shared", "k3_independent"},
            3,
            "full",
            ("k3_independent", "raised"),
        ),
        (
            {"k2_shared": 7.0, "k3_shared": 8.0, "k3_independent": 7.5},
            {"k2_shared"},
            3,
            "full",
            ("k2_shared", "fallback"),
        ),
        (
            {"k2_shared": 8.0, "k4_independent": 7.0, "k3_shared": 9.0},
            {"k2_shared", "k4_independent", "k3_shared"},
            3,
            "full",
            ("k4_independent", "selected"),
        ),
        (
            {"k1_shared": 7.0, "k3_shared": 8.0},
            {"k1_shared", "k3_shared"},
            3,
            "full",
            (None, "none"),
        ),
        (
            {"k1_shared": 7.0, "k3_shared": 8.0},
            {"k1_shared", "k3_shared"},
            3,
            "train",
            ("k3_shared", "raised"),
        ),
        (
            {"k1_shared": 7.0, "k3_shared": 8.0},
            {"k1_shared", "k3_shared"},
            1,
            "train",
            (None, "none"),
        ),
        (
            {"k1_shared": 7.0, "k2_shared": 8.0},
            {"k1_shared", "k2_shared"},
            3,
            "train",
            ("k2_shared", "fallback"),
        ),
        ({"k2_shared": 7.0}, set(), 3, "full", (None, "none")),
        (
            {"k2_shared": 7.0, "k2_independent": 6.0},
            {"k2_shared"},
            2,
            "full",
            ("k2_shared", "selected"),
        ),
    ],
)
def test_the_analysis_model_follows_section_8_1(
    bics: dict, eligible: set, min_regimes: int, sample: str, expected: tuple
) -> None:  # T38
    table = table_of(grid(sample, bics, eligible))
    assert selection.analysis_model(table, sample, min_regimes) == expected


def test_select_raises_without_an_eligible_fit() -> None:  # T38
    with pytest.raises(ValueError, match="eligible"):
        selection.select(table_of(grid("full", {"k2_shared": 1.0}, set())), "full")


# --- T45: answer stability -------------------------------------------------------------------


def test_answer_stability_flags_a_diverging_competitive_optimum() -> None:  # T45
    spec = ModelSpec(K=2, N=3, F=2)
    best = random_params(spec, seed=2)
    far = best._replace(B=best.B.at[1, 1, 0].add(0.08))  # moves both contrasts of sector 0
    near = best._replace(B=best.B.at[1, 1, 0].add(0.03))
    unstable = fake_fit(
        2, "independent", -100.0, competitive=[{"objective": -101.0, "params": far}]
    )
    n, spread, stable = selection.answer_spread(unstable, 0.05)
    assert n == 1 and spread == pytest.approx(0.08, rel=1e-9) and not stable
    calm = fake_fit(2, "independent", -100.0, competitive=[{"objective": -101.0, "params": near}])
    assert selection.answer_spread(calm, 0.05)[2]
    assert selection.answer_spread(fake_fit(2, "independent", -100.0), 0.05) == (0, 0.0, True)
    assert selection.answer_spread(fake_fit(1, "independent", -100.0), 0.05) == (0, 0.0, True)


# --- T49: exploratory fallbacks --------------------------------------------------------------


def test_exploratory_fallbacks() -> None:  # T49
    table = table_of(
        grid("full", {"k1_shared": 5.0, "k2_shared": 6.0, "k3_shared": 7.0, "k3_independent": 6.5},
             {"k1_shared", "k3_shared", "k3_independent"})
        + grid("train", {"k1_shared": 5.0, "k2_shared": 6.0, "k2_independent": 6.2},
               {"k1_shared", "k2_independent"})
    )  # fmt: skip
    assert selection.analysis_model(table, "full", 3) == (None, "none")  # no regimes selected
    assert selection.exploratory_fallback(table, "full", max(2, 3)) == "k3_independent"
    assert selection.exploratory_fallback(table, "train", 2) == "k2_independent"
    assert selection.exploratory_fallback(table, "full", 2) is None  # k2_shared not eligible


def test_kass_raftery_labels() -> None:
    assert selection.evidence_label(1.5) == "not worth more than a bare mention"
    assert selection.evidence_label(2.0) == "not worth more than a bare mention"
    assert selection.evidence_label(4.0) == "positive"
    assert selection.evidence_label(8.0) == "strong"
    assert selection.evidence_label(12.0) == "very strong"


# --- T31: BIC picks the generating scale link (slow) -----------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("link", ["independent", "shared"])
def test_bic_picks_the_generating_link(link: str) -> None:  # T31
    truth = random_params(ModelSpec(K=2, N=3, F=2, scale_link=link), seed=160)
    gen = ModelSpec(K=2, N=3, F=2, scale_link=link)
    f, y, _ = simulate.simulate(truth, gen, 3000, key_for(160, TEST, int(link == "shared")))
    panel = panel_of(f, y)
    bic = {}
    for fit_link in ("independent", "shared"):
        previous = None
        for k in (1, 2):
            spec = ModelSpec(K=k, N=3, F=2, scale_link=fit_link)
            key = key_for(DEFAULT.estimation.seed, INIT, k, int(fit_link == "shared"), 0)
            previous = em.fit(panel, spec, DEFAULT.estimation, key, previous=previous)
        bic[fit_link] = -2 * previous.loglik + n_params(previous.spec) * np.log(3000)
    other = "shared" if link == "independent" else "independent"
    print(f"T31 {link}: BIC margin {bic[other] - bic[link]:.1f}")
    assert bic[link] < bic[other]


# --- T45 (slow): answer stability on the realistic K = 4 design ------------------------------


@pytest.mark.slow
def test_the_default_procedure_flags_the_realistic_k4_design() -> None:  # T45 (slow)
    spec4, params4, record = realistic_design(4)
    cfg = load_config("configs/default.toml")
    T = record["days"]
    f, y, _ = simulate.simulate(params4, spec4, T, key_for(45, TEST, 1))
    panel = PanelArrays(
        np.datetime64("2010-01-01") + np.arange(T), np.asarray(f), np.asarray(y),
        np.zeros(T, bool), tuple(record["factors"]), tuple(record["tickers"]),
    )  # fmt: skip
    link_id = int(spec4.scale_link == "shared")
    fit = None
    for k in range(1, 5):
        key = key_for(cfg.estimation.seed, INIT, k, link_id, 0)
        fit = em.fit(panel, replace(spec4, K=k), cfg.estimation, key, previous=fit)
    n, spread, stable = selection.answer_spread(fit, cfg.evaluation.sesoi / 2)
    print(f"T45: {n} competitive optima, answer spread {spread:.3f}, "
          f"best_hits {fit.diagnostics['best_hits']}")  # fmt: skip
    assert not stable
