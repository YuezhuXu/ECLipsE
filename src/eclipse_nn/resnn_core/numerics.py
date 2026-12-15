"""Shared numerical helpers and solver policy for ResNN certificates."""

from __future__ import annotations

from typing import Any

import cvxpy as cp
import numpy as np
from scipy.linalg import solve_triangular


__all__ = [
    "_LAMBDA_CAP",
    "_TOL_FIXED",
    "_TOL_PD_SHIFT",
    "_TOL_PSD",
    "_array",
    "_min_eigenvalue",
    "_pinv_matlab",
    "_solve_sdp",
    "_solve_spd",
    "_symmetric",
]

_TOL_FIXED = 1e-20
_TOL_PSD = 1e-10
_TOL_PD_SHIFT = 1e-8
_LAMBDA_CAP = np.inf


def _array(value: Any, name: str) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    raw = np.asarray(value)
    if not np.isrealobj(raw):
        raise ValueError(f"{name} must contain only finite real values.")
    result = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite real values.")
    return result


def _symmetric(value: np.ndarray) -> np.ndarray:
    return 0.5 * (value + value.T)


def _min_eigenvalue(value: np.ndarray) -> float:
    return float(np.min(np.linalg.eigvalsh(_symmetric(value))))


def _pinv_matlab(value: np.ndarray) -> np.ndarray:
    relative_tolerance = max(value.shape) * np.finfo(np.float64).eps
    return np.linalg.pinv(value, rcond=relative_tolerance)


def _solve_spd(matrix: np.ndarray, right_hand_side: np.ndarray) -> np.ndarray:
    factor = np.linalg.cholesky(_symmetric(matrix))
    intermediate = solve_triangular(factor, right_hand_side, lower=True)
    return solve_triangular(factor.T, intermediate, lower=False)


def _solve_sdp(problem: cp.Problem) -> None:
    if "CLARABEL" in cp.installed_solvers():
        problem.solve(solver=cp.CLARABEL, verbose=False)
    else:
        problem.solve(solver=cp.SCS, verbose=False, max_iters=50000, eps=1e-6)
