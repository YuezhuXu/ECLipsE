"""Hidden-stage closed-form and SDP certificate solvers."""

from __future__ import annotations

from typing import Any, Dict

import cvxpy as cp
import numpy as np

from .multipliers import _closed_form_multiplier
from .numerics import (
    _TOL_PD_SHIFT,
    _min_eigenvalue,
    _pinv_matlab,
    _solve_sdp,
    _solve_spd,
    _symmetric,
)


__all__ = ["_choose_hidden"]


def _hidden_closed_form(
    metric: np.ndarray,
    weight: np.ndarray,
    next_weight: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> Dict[str, Any]:
    multiplier, alpha_used, beta_used, transformed = _closed_form_multiplier(
        metric, weight, alpha, beta
    )
    eigenvalues = np.linalg.eigvalsh(
        multiplier @ (np.eye(weight.shape[0]) - 0.25 * multiplier @ transformed)
    )
    next_metric = _symmetric(
        multiplier @ (np.eye(weight.shape[0]) - 0.25 * multiplier @ transformed)
    )
    if not np.all(np.isfinite(eigenvalues)) or np.min(eigenvalues) <= 0.0:
        raise ValueError("The reconstructed hidden CF metric is not positive definite.")

    geometry = next_weight.T @ next_weight
    if np.linalg.norm(geometry, 2) == 0.0:
        score = np.inf
    else:
        inverse_metric = _pinv_matlab(next_metric)
        score_matrix = _symmetric(next_weight @ inverse_metric @ next_weight.T)
        largest = float(np.max(np.linalg.eigvalsh(score_matrix)))
        if not np.isfinite(largest) or largest <= 0.0:
            raise ValueError("The hidden CF certificate could not be reconstructed.")
        score = 1.0 / largest
    return {
        "valid": True,
        "variant": "CF",
        "score": score,
        "metric": next_metric,
        "multiplier": multiplier,
        "alpha": alpha_used,
        "beta": beta_used,
    }


def _hidden_optimized(
    metric: np.ndarray,
    weight: np.ndarray,
    next_weight: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    variant: str,
) -> Dict[str, Any]:
    dim = weight.shape[0]
    stage_scale = float(np.linalg.norm(metric, 2))
    if not np.isfinite(stage_scale) or stage_scale <= 0.0:
        raise ValueError("The hidden-stage metric has invalid scale.")

    if variant == "Acc":
        diagonal_variable = cp.Variable(dim, nonneg=True)
        multiplier_expr = cp.diag(diagonal_variable)
        pd_scale = cp.trace(multiplier_expr) / dim
    else:
        scalar_variable = cp.Variable(nonneg=True)
        multiplier_expr = scalar_variable * np.eye(dim)
        pd_scale = scalar_variable
    score_variable = cp.Variable(nonneg=True)

    da = np.diag(alpha)
    db = np.diag(beta)
    ds = np.diag(alpha + beta)
    x_expr = _symmetric(metric / stage_scale) + weight.T @ da @ multiplier_expr @ db @ weight
    r_expr = 0.5 * weight.T @ ds @ multiplier_expr
    g_next = next_weight.T @ next_weight
    pd_shift = _TOL_PD_SHIFT * pd_scale * np.eye(dim)
    certificate = cp.bmat(
        [
            [multiplier_expr - score_variable * g_next - pd_shift, r_expr.T],
            [r_expr, x_expr],
        ]
    )
    problem = cp.Problem(cp.Maximize(score_variable), [certificate >> 0])
    _solve_sdp(problem)

    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise ValueError(f"{variant} hidden SDP did not solve: {problem.status}.")
    if score_variable.value is None:
        raise ValueError(f"{variant} hidden SDP returned no score.")
    if variant == "Acc":
        diagonal = np.asarray(diagonal_variable.value, dtype=np.float64).reshape(-1)
    else:
        diagonal = np.full(dim, float(scalar_variable.value), dtype=np.float64)
    diagonal *= stage_scale
    if np.any(~np.isfinite(diagonal)) or np.any(diagonal < 0.0):
        raise ValueError(f"{variant} hidden SDP returned an invalid multiplier.")

    multiplier = np.diag(diagonal)
    x = _symmetric(metric + weight.T @ da @ multiplier @ db @ weight)
    r = 0.5 * weight.T @ ds @ multiplier
    if _min_eigenvalue(x) <= 0.0:
        raise ValueError(f"{variant} hidden SDP produced a non-positive metric.")
    next_metric = _symmetric(multiplier - r.T @ _solve_spd(x, r))
    if _min_eigenvalue(next_metric) <= 0.0:
        raise ValueError(f"{variant} hidden SDP produced an invalid next metric.")
    geometry = next_weight.T @ next_weight
    if np.linalg.norm(geometry, 2) == 0.0:
        score = np.inf
    else:
        eigenvalues = np.linalg.eigvalsh(
            _symmetric(next_weight @ _pinv_matlab(next_metric) @ next_weight.T)
        )
        largest = float(np.max(eigenvalues))
        score = 1.0 / largest if largest > 0.0 else float(score_variable.value) * stage_scale
    return {
        "valid": True,
        "variant": variant,
        "score": score,
        "metric": next_metric,
        "multiplier": multiplier,
        "alpha": alpha,
        "beta": beta,
    }


def _choose_hidden(
    metric: np.ndarray,
    weight: np.ndarray,
    next_weight: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    requested: str,
) -> Dict[str, Any]:
    if requested == "CF":
        return _hidden_closed_form(metric, weight, next_weight, alpha, beta)

    try:
        return _hidden_optimized(metric, weight, next_weight, alpha, beta, requested)
    except (cp.error.SolverError, ValueError, np.linalg.LinAlgError) as primary_error:
        if requested == "Fast":
            try:
                return _hidden_closed_form(metric, weight, next_weight, alpha, beta)
            except (ValueError, np.linalg.LinAlgError) as fallback_error:
                raise ValueError(
                    f"Fast and CF hidden-stage certificates failed: "
                    f"{primary_error}; {fallback_error}"
                ) from fallback_error

        candidates = []
        errors = [f"Acc: {primary_error}"]
        for variant in ("Fast", "CF"):
            try:
                candidates.append(
                    _hidden_optimized(metric, weight, next_weight, alpha, beta, variant)
                    if variant == "Fast"
                    else _hidden_closed_form(metric, weight, next_weight, alpha, beta)
                )
            except (cp.error.SolverError, ValueError, np.linalg.LinAlgError) as error:
                errors.append(f"{variant}: {error}")
        if candidates:
            return max(candidates, key=lambda candidate: candidate["score"])
        raise ValueError("All hidden-stage certificates failed: " + " | ".join(errors))
