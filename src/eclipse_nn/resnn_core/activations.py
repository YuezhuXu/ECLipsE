"""Activation evaluation and certified global/local slope ranges."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.special import expit


__all__ = [
    "_activation",
    "_activation_name",
    "_global_slopes",
    "_silu_derivative",
    "_silu_slope_bounds",
    "_slope_ranges",
]

_SUPPORTED_ACTIVATIONS = {
    "relu",
    "leakyrelu",
    "elu",
    "sigmoid",
    "tanh",
    "softplus",
    "silu",
    "swish",
}


def _activation_name(activation: str) -> str:
    if not isinstance(activation, str):
        raise TypeError("activation must be a string.")
    name = activation.lower().replace("_", "").replace("-", "")
    if name not in _SUPPORTED_ACTIVATIONS:
        raise ValueError(
            "activation must be one of: " + ", ".join(sorted(_SUPPORTED_ACTIVATIONS))
        )
    return name


def _global_slopes(activation: str) -> Tuple[float, float]:
    name = _activation_name(activation)
    if name in ("silu", "swish"):
        return _silu_slope_bounds(-np.inf, np.inf)
    return {
        "relu": (0.0, 1.0),
        "leakyrelu": (0.01, 1.0),
        "elu": (0.0, 1.0),
        "sigmoid": (0.0, 0.25),
        "tanh": (0.0, 1.0),
        "softplus": (0.0, 1.0),
    }[name]


def _activation(value: np.ndarray, name: str) -> np.ndarray:
    if name == "relu":
        return np.maximum(value, 0.0)
    if name == "leakyrelu":
        return np.where(value > 0.0, value, 0.01 * value)
    if name == "elu":
        return np.where(value > 0.0, value, np.expm1(np.minimum(value, 0.0)))
    if name == "sigmoid":
        return expit(value)
    if name == "tanh":
        return np.tanh(value)
    if name == "softplus":
        return np.logaddexp(0.0, value)
    return value * expit(value)


def _silu_derivative(value: float) -> float:
    if value == -np.inf:
        return 0.0
    if value == np.inf:
        return 1.0
    sigmoid = float(expit(value))
    return sigmoid * (1.0 + value * (1.0 - sigmoid))


def _silu_slope_bounds(lower: float, upper: float) -> Tuple[float, float]:
    critical = 2.399357280515468
    values = [_silu_derivative(lower), _silu_derivative(upper)]
    if lower <= -critical <= upper:
        values.append(_silu_derivative(-critical) - 1e-12)
    if lower <= critical <= upper:
        values.append(_silu_derivative(critical) + 1e-12)
    return min(values), max(values)


def _slope_ranges(
    activation: str, lower: np.ndarray, upper: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    name = _activation_name(activation)
    alpha = np.zeros_like(lower, dtype=np.float64)
    beta = np.zeros_like(upper, dtype=np.float64)

    for index, (lo, hi) in enumerate(zip(lower, upper)):
        if name == "relu":
            alpha[index], beta[index] = (
                (0.0, 0.0) if hi < 0 else (1.0, 1.0) if lo > 0 else (0.0, 1.0)
            )
        elif name == "leakyrelu":
            alpha[index], beta[index] = (
                (0.01, 0.01) if hi < 0 else (1.0, 1.0) if lo > 0 else (0.01, 1.0)
            )
        elif name == "elu":
            alpha[index] = np.exp(lo) if lo < 0 else 1.0
            beta[index] = np.exp(hi) if hi < 0 else 1.0
        elif name == "sigmoid":
            derivatives = expit(np.array([lo, hi]))
            derivatives = derivatives * (1.0 - derivatives)
            alpha[index] = np.min(derivatives)
            beta[index] = 0.25 if lo <= 0.0 <= hi else np.max(derivatives)
        elif name == "tanh":
            derivatives = 1.0 - np.tanh(np.array([lo, hi])) ** 2
            alpha[index] = np.min(derivatives)
            beta[index] = 1.0 if lo <= 0.0 <= hi else np.max(derivatives)
        elif name == "softplus":
            alpha[index], beta[index] = expit(lo), expit(hi)
        else:
            alpha[index], beta[index] = _silu_slope_bounds(lo, hi)

    if np.any(~np.isfinite(alpha)) or np.any(~np.isfinite(beta)) or np.any(alpha > beta):
        raise ValueError("Activation slope bounds are invalid.")
    return alpha, beta
