"""Closed-form diagonal multipliers shared by hidden and terminal stages."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .numerics import _LAMBDA_CAP, _solve_spd, _symmetric


__all__ = ["_closed_form_multiplier"]


def _closed_form_multiplier(
    metric: np.ndarray, weight: np.ndarray, alpha: np.ndarray, beta: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if np.any(alpha * beta < 0.0):
        raise ValueError(
            "The CF variant requires alpha * beta >= 0 for every neuron; "
            "use Fast or Acc for slope ranges that cross zero."
        )

    alpha_used = alpha.copy()
    beta_used = beta.copy()
    alpha_used[alpha_used >= 0.0] = 0.0
    beta_used[beta_used <= 0.0] = 0.0
    slope_sum = alpha_used + beta_used
    solved = _solve_spd(metric, weight.T)
    transformed = slope_sum[:, None] * weight @ solved
    transformed = transformed * slope_sum[None, :]
    transformed = _symmetric(transformed)
    largest = float(np.max(np.linalg.eigvalsh(transformed)))
    multiplier = min(_LAMBDA_CAP, 2.0 / largest) if largest > 0.0 else 1.0
    if not np.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError("The CF multiplier is nonfinite or nonpositive.")
    return (
        multiplier * np.eye(weight.shape[0]),
        alpha_used,
        beta_used,
        transformed,
    )
