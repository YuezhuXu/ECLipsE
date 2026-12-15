"""Terminal-stage residual-aware certificate solvers."""

from __future__ import annotations

from typing import Any, Dict

import cvxpy as cp
import numpy as np

from .multipliers import _closed_form_multiplier
from .numerics import (
    _TOL_FIXED,
    _TOL_PD_SHIFT,
    _TOL_PSD,
    _min_eigenvalue,
    _solve_sdp,
    _solve_spd,
    _symmetric,
)


__all__ = ["_choose_terminal"]


def _terminal_certificate(
    gamma: np.ndarray,
    omega: np.ndarray,
    metric: np.ndarray,
    has_prefix: bool,
    weight: np.ndarray,
    final_weight: np.ndarray,
    skip: np.ndarray,
    branch: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    lambda_scaled: Any,
    gain: Any,
    tau: Any,
    active: np.ndarray,
    fixed: np.ndarray,
) -> Any:
    previous_dim = weight.shape[1]
    output_dim, input_dim = skip.shape
    weight_active = weight[active, :]
    alpha_active = alpha[active]
    beta_active = beta[active]
    lambda_active = lambda_scaled[active][:, active]
    da = np.diag(alpha_active)
    db = np.diag(beta_active)
    ds = np.diag(alpha_active + beta_active)
    u = weight_active.T @ da @ lambda_active @ db @ weight_active
    u = 0.5 * (u + u.T)
    r = 0.5 * weight_active.T @ ds @ lambda_active
    branch_output = branch @ final_weight
    branch_active = branch_output[:, active]
    if fixed.size:
        branch_fixed = (
            branch_output[:, fixed]
            @ np.diag(alpha[fixed])
            @ weight[fixed, :]
        )
    else:
        branch_fixed = np.zeros((output_dim, previous_dim))

    if has_prefix:
        omega_symmetric = _symmetric(omega)
        inverse_omega = _solve_spd(omega_symmetric, np.eye(input_dim))
        z = _solve_spd(omega_symmetric, gamma.T)
        h00 = _symmetric(inverse_omega)
        h0h = -z
        hhh = _symmetric(metric + gamma @ z)
        p00 = (gain - tau) * np.eye(input_dim) + tau * h00
        p0h = tau * h0h
        phh = tau * hhh
        zeros_input_active = np.zeros((input_dim, active.size))
        if active.size:
            return cp.bmat(
                [
                    [np.eye(output_dim), gain * skip, gain * branch_fixed, gain * branch_active],
                    [gain * skip.T, p00, p0h, zeros_input_active],
                    [gain * branch_fixed.T, p0h.T, phh + u, -r],
                    [gain * branch_active.T, zeros_input_active.T, -r.T, lambda_active],
                ]
            )
        return cp.bmat(
            [
                [np.eye(output_dim), gain * skip, gain * branch_fixed],
                [gain * skip.T, p00, p0h],
                [gain * branch_fixed.T, p0h.T, phh],
            ]
        )

    effective_skip = skip + branch_fixed
    if active.size:
        return cp.bmat(
            [
                [np.eye(output_dim), gain * effective_skip, gain * branch_active],
                [gain * effective_skip.T, gain * np.eye(input_dim) + u, -r],
                [gain * branch_active.T, -r.T, lambda_active],
            ]
        )
    return cp.bmat(
        [
            [np.eye(output_dim), gain * effective_skip],
            [gain * effective_skip.T, gain * np.eye(input_dim)],
        ]
    )


def _terminal_closed_form(
    gamma: np.ndarray,
    omega: np.ndarray,
    metric: np.ndarray,
    weight: np.ndarray,
    final_weight: np.ndarray,
    skip: np.ndarray,
    branch: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> Dict[str, Any]:
    multiplier, alpha_used, beta_used, transformed = _closed_form_multiplier(
        metric, weight, alpha, beta
    )
    da = np.diag(alpha_used)
    db = np.diag(beta_used)
    ds = np.diag(alpha_used + beta_used)
    u = _symmetric(weight.T @ da @ multiplier @ db @ weight)
    r = 0.5 * weight.T @ ds @ multiplier
    xi = _symmetric(metric + u)
    if _min_eigenvalue(xi) <= 0.0:
        raise ValueError("The terminal CF Xi matrix is not positive definite.")
    xi_inverse_gamma = _solve_spd(xi, gamma)
    lambda_value = float(multiplier[0, 0])
    next_metric = _symmetric(
        lambda_value
        * (np.eye(weight.shape[0]) - 0.25 * lambda_value * transformed)
    )
    if _min_eigenvalue(next_metric) <= 0.0:
        raise ValueError("The terminal CF metric is not positive definite.")

    gamma_next = r.T @ xi_inverse_gamma
    omega_next = _symmetric(omega + gamma.T @ xi_inverse_gamma)
    effective_branch = branch @ final_weight + skip @ gamma_next.T
    solved_branch = _solve_spd(next_metric, effective_branch.T)
    gain_matrix = _symmetric(
        skip @ omega_next @ skip.T + effective_branch @ solved_branch
    )
    largest_gain = float(np.max(np.linalg.eigvalsh(gain_matrix)))
    if not np.isfinite(largest_gain) or largest_gain < -_TOL_PSD:
        raise ValueError("The terminal CF generalized gain is invalid.")
    largest_gain = max(largest_gain, 0.0)
    lip = float(np.sqrt(largest_gain))
    return {
        "valid": True,
        "variant": "CF",
        "lip": lip,
        "gamma": gamma_next,
        "omega": omega_next,
        "alpha": alpha_used,
        "beta": beta_used,
    }


def _terminal_optimized(
    gamma: np.ndarray,
    omega: np.ndarray,
    metric: np.ndarray,
    has_prefix: bool,
    weight: np.ndarray,
    final_weight: np.ndarray,
    skip: np.ndarray,
    branch: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    variant: str,
) -> Dict[str, Any]:
    dim = weight.shape[0]
    stage_scale = float(np.linalg.norm(metric, 2))
    if not np.isfinite(stage_scale) or stage_scale <= 0.0:
        raise ValueError("The terminal-stage metric has invalid scale.")
    fixed = np.flatnonzero(np.abs(beta - alpha) < _TOL_FIXED)
    active = np.flatnonzero(np.abs(beta - alpha) >= _TOL_FIXED)
    if variant == "Acc":
        neuron_gain = np.maximum(np.abs(alpha[active]), np.abs(beta[active]))
        neuron_gain *= np.linalg.norm(weight[active, :], axis=1)
        neuron_scale = np.ones(active.size)
        positive = neuron_gain > 0.0
        if np.any(positive):
            reference = float(np.exp(np.mean(np.log(neuron_gain[positive]))))
            neuron_scale[positive] = (reference / neuron_gain[positive]) ** 2
        multiplier_variable = cp.Variable(active.size, nonneg=True)
    elif active.size:
        multiplier_variable = cp.Variable(nonneg=True)
    else:
        multiplier_variable = None

    gain_variable = cp.Variable(nonneg=True)
    tau_variable = cp.Variable(nonneg=True) if has_prefix else None
    tau_expr = tau_variable if has_prefix else 0.0
    if active.size:
        lambda_diagonal = [0.0] * dim
        if variant == "Acc":
            for position, neuron in enumerate(active):
                lambda_diagonal[neuron] = (
                    stage_scale * neuron_scale[position] * multiplier_variable[position]
                )
        else:
            for neuron in active:
                lambda_diagonal[neuron] = stage_scale * multiplier_variable
        lambda_scaled = cp.diag(cp.hstack(lambda_diagonal))
    else:
        lambda_scaled = np.zeros((dim, dim))

    certificate = _terminal_certificate(
        gamma,
        omega,
        metric,
        has_prefix,
        weight,
        final_weight,
        skip,
        branch,
        alpha,
        beta,
        lambda_scaled,
        gain_variable,
        tau_expr,
        active,
        fixed,
    )
    shift = _TOL_PD_SHIFT * (cp.trace(certificate) / certificate.shape[0])
    problem = cp.Problem(
        cp.Maximize(gain_variable),
        [certificate - shift * np.eye(certificate.shape[0]) >> 0],
    )
    _solve_sdp(problem)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise ValueError(f"{variant} terminal SDP did not solve: {problem.status}.")
    if gain_variable.value is None or float(gain_variable.value) <= 0.0:
        raise ValueError(f"{variant} terminal SDP returned an invalid gain.")

    gain = float(gain_variable.value)
    tau = float(tau_variable.value) if has_prefix else 0.0
    lambda_scaled_value = np.asarray(
        lambda_scaled.value if hasattr(lambda_scaled, "value") else lambda_scaled,
        dtype=np.float64,
    )
    if lambda_scaled_value.shape != (dim, dim):
        raise ValueError(f"{variant} terminal SDP returned an invalid multiplier.")
    lambda_actual = _symmetric(lambda_scaled_value / gain)
    if np.any(np.diag(lambda_actual) < -1e-10):
        raise ValueError(f"{variant} terminal SDP returned a negative multiplier.")
    lambda_actual = np.diag(np.maximum(np.diag(lambda_actual), 0.0))
    psi = _terminal_certificate(
        gamma,
        omega,
        metric,
        has_prefix,
        weight,
        final_weight,
        skip,
        branch,
        alpha,
        beta,
        gain * lambda_actual,
        gain,
        tau,
        active,
        fixed,
    )
    psi_value = np.asarray(psi.value, dtype=np.float64) if hasattr(psi, "value") else psi
    min_eig = _min_eigenvalue(psi_value)
    tolerance = _TOL_PSD * max(float(np.linalg.norm(psi_value, 2)), 1.0)
    if min_eig < -tolerance:
        raise ValueError(f"{variant} terminal certificate failed its PSD check.")
    return {
        "valid": True,
        "variant": variant,
        "lip": 1.0 / np.sqrt(gain),
        "alpha": alpha,
        "beta": beta,
    }


def _choose_terminal(
    gamma: np.ndarray,
    omega: np.ndarray,
    metric: np.ndarray,
    has_prefix: bool,
    weight: np.ndarray,
    final_weight: np.ndarray,
    skip: np.ndarray,
    branch: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    requested: str,
) -> Dict[str, Any]:
    if requested == "CF":
        return _terminal_closed_form(
            gamma, omega, metric, weight, final_weight, skip, branch, alpha, beta
        )

    try:
        return _terminal_optimized(
            gamma,
            omega,
            metric,
            has_prefix,
            weight,
            final_weight,
            skip,
            branch,
            alpha,
            beta,
            requested,
        )
    except (cp.error.SolverError, ValueError, np.linalg.LinAlgError) as primary_error:
        if requested == "Fast":
            try:
                return _terminal_closed_form(
                    gamma, omega, metric, weight, final_weight, skip, branch, alpha, beta
                )
            except (ValueError, np.linalg.LinAlgError) as fallback_error:
                raise ValueError(
                    f"Fast and CF terminal certificates failed: "
                    f"{primary_error}; {fallback_error}"
                ) from fallback_error

        candidates = []
        errors = [f"Acc: {primary_error}"]
        for variant in ("Fast", "CF"):
            try:
                candidates.append(
                    _terminal_optimized(
                        gamma,
                        omega,
                        metric,
                        has_prefix,
                        weight,
                        final_weight,
                        skip,
                        branch,
                        alpha,
                        beta,
                        variant,
                    )
                    if variant == "Fast"
                    else _terminal_closed_form(
                        gamma,
                        omega,
                        metric,
                        weight,
                        final_weight,
                        skip,
                        branch,
                        alpha,
                        beta,
                    )
                )
            except (cp.error.SolverError, ValueError, np.linalg.LinAlgError) as error:
                errors.append(f"{variant}: {error}")
        if candidates:
            return min(candidates, key=lambda candidate: candidate["lip"])
        raise ValueError("All terminal certificates failed: " + " | ".join(errors))
