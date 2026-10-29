"""Boundary rules, L-BFGS polish, flat-direction rule, Newton refinement and the certificate
(SPEC 6.5 to 6.8)."""

from __future__ import annotations

from regime_beta.config import EstimationConfig
from regime_beta.core.arrays import PanelArrays
from regime_beta.inference.em import Certificate, FitResult
from regime_beta.model.likelihood import PooledScale
from regime_beta.model.params import FreeMask


def apply_boundary_rules(fit: FitResult, est: EstimationConfig) -> FreeMask:
    """Count rule for transitions and bound rule for nu (SPEC 6.5). PLAN E3, test T32."""
    raise NotImplementedError("inference.refine.apply_boundary_rules (PLAN E3)")


def polish(
    fit: FitResult, panel: PanelArrays, est: EstimationConfig, sigma0: PooledScale | None
) -> FitResult:
    """Minimise -O(eta) over the free coordinates with SciPy L-BFGS-B on a jitted JAX
    value_and_grad; reject a result that lowers the objective (SPEC 6.6). PLAN E3."""
    raise NotImplementedError("inference.refine.polish (PLAN E3)")


def fix_flat_directions(
    fit: FitResult, panel: PanelArrays, est: EstimationConfig, sigma0: PooledScale | None
) -> FreeMask:
    """Fix single coordinates that dominate the weakest eigenvector until the information is
    positive definite with condition number <= info_max_condition (SPEC 6.7). PLAN E3, T32."""
    raise NotImplementedError("inference.refine.fix_flat_directions (PLAN E3)")


def newton_refine(
    fit: FitResult, panel: PanelArrays, est: EstimationConfig, sigma0: PooledScale | None
) -> FitResult:
    """Newton steps on the exact Hessian with backtracking until max|grad| <= newton_gtol
    (SPEC 6.7). PLAN E3, test T18."""
    raise NotImplementedError("inference.refine.newton_refine (PLAN E3)")


def certify(
    fit: FitResult, panel: PanelArrays, est: EstimationConfig, sigma0: PooledScale | None
) -> Certificate:
    """Gradient, information and degeneracy checks of SPEC 6.8. PLAN E3."""
    raise NotImplementedError("inference.refine.certify (PLAN E3)")
