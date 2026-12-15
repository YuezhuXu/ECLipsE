"""Public estimator for global and local residual-network Lipschitz bounds."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .activations import _activation, _activation_name, _global_slopes, _slope_ranges
from .hidden import _choose_hidden
from .numerics import _TOL_FIXED, _TOL_PSD, _array, _min_eigenvalue, _pinv_matlab, _solve_spd, _symmetric
from .terminal import _choose_terminal


class ResNNLipschitzEstimator:
    """Estimate global or local Lipschitz bounds for ``A z + B f(z)``.

    ``weights`` and ``biases`` describe the feedforward branch ``f``. Its
    final layer is affine; the selected activation is applied between layers.
    """

    def __init__(
        self,
        weights: Sequence[Any],
        biases: Optional[Sequence[Any]],
        A: Any,
        B: Any,
        activation: str = "relu",
    ) -> None:
        self.weights = [_array(weight, f"weights[{i}]") for i, weight in enumerate(weights)]
        if not self.weights:
            raise ValueError("weights must contain at least one matrix.")
        if self.weights[0].ndim != 2 or self.weights[0].shape[0] == 0:
            raise ValueError("weights[0] must be a nonempty matrix.")
        if biases is None:
            self.biases = [np.zeros(weight.shape[0]) for weight in self.weights]
        else:
            if len(biases) != len(self.weights):
                raise ValueError("biases must contain one entry per weight matrix.")
            self.biases = [
                _array(bias, f"biases[{i}]").reshape(-1)
                if bias is not None
                else np.zeros(weight.shape[0])
                for i, (weight, bias) in enumerate(zip(self.weights, biases))
            ]

        input_dim = self.weights[0].shape[1]
        previous_dim = input_dim
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            if (
                weight.ndim != 2
                or weight.shape[0] == 0
                or weight.shape[1] != previous_dim
            ):
                raise ValueError(f"weights[{index}] has an incompatible shape.")
            if bias.shape != (weight.shape[0],):
                raise ValueError(f"biases[{index}] must match weights[{index}] rows.")
            previous_dim = weight.shape[0]

        self.A = _array(A, "A")
        self.B = _array(B, "B")
        output_dim = self.weights[-1].shape[0]
        if self.A.shape != (output_dim, input_dim):
            raise ValueError("A must have shape (branch output dimension, input dimension).")
        if self.B.shape != (output_dim, output_dim):
            raise ValueError("B must be square with the branch output dimension.")
        self.activation = _activation_name(activation)

    def estimate(
        self,
        scope: str = "global",
        center: Optional[Any] = None,
        epsilon: float = 0.0,
        algo: str = "Fast",
    ) -> Tuple[float, float, Dict[str, Any]]:
        """Return ``(bound, elapsed_seconds, info)`` for ``global`` or ``local``."""
        selected_scope = scope.lower()
        if selected_scope not in ("global", "local"):
            raise ValueError("scope must be either 'global' or 'local'.")
        selected_algo = algo.capitalize()
        if selected_algo not in ("Acc", "Fast", "Cf"):
            raise ValueError("algo must be 'Acc', 'Fast', or 'CF'.")
        selected_algo = "CF" if selected_algo == "Cf" else selected_algo
        if selected_scope == "local":
            if center is None:
                raise ValueError("center is required for local estimation.")
            if not np.isscalar(epsilon) or not np.isfinite(epsilon) or epsilon < 0:
                raise ValueError("epsilon must be a finite nonnegative scalar.")
            center_array = _array(center, "center").reshape(-1)
            if center_array.size != self.weights[0].shape[1]:
                raise ValueError("center must match the network input dimension.")
        else:
            center_array = np.zeros(self.weights[0].shape[1])

        start = perf_counter()
        bound, info = self._estimate(selected_scope, center_array, float(epsilon), selected_algo)
        info["elapsed_seconds"] = perf_counter() - start
        info["scope"] = selected_scope
        info["requested_variant"] = selected_algo
        return float(bound), info["elapsed_seconds"], info

    def _estimate(
        self,
        scope: str,
        center: np.ndarray,
        epsilon: float,
        algo: str,
        tighten_cf: bool = True,
    ) -> Tuple[float, Dict[str, Any]]:
        weights = self.weights
        biases = self.biases
        layer_count = len(weights)
        input_dim = weights[0].shape[1]
        hidden_count = layer_count - 1
        alpha_global, beta_global = _global_slopes(self.activation)

        if layer_count == 1:
            jacobian = self.A + self.B @ weights[0]
            exact = float(np.linalg.norm(jacobian, 2))
            return exact, {
                "status": "success_affine_network",
                "valid": True,
                "variant": "ExactAffine",
                "lip": exact,
                "stage_history": [],
            }

        metric = np.eye(input_dim)
        gamma = np.eye(input_dim)
        omega = np.zeros((input_dim, input_dim))
        center_current = center.copy()
        pending_linear = None
        all_affine = True
        has_prefix = False
        stage_history: List[Dict[str, Any]] = []
        terminal = None

        for index in range(hidden_count):
            original_weight = weights[index]
            effective_weight = (
                original_weight
                if pending_linear is None
                else original_weight @ pending_linear
            )

            if scope == "global":
                preactivation_center = np.zeros(original_weight.shape[0])
                alpha = np.full(original_weight.shape[0], alpha_global)
                beta = np.full(original_weight.shape[0], beta_global)
            else:
                preactivation_center = original_weight @ center_current + biases[index]
                metric_inverse_weight = _pinv_matlab(metric) @ effective_weight.T
                q = np.sum(effective_weight * metric_inverse_weight.T, axis=1)
                q_tolerance = _TOL_PSD * max(
                    float(np.linalg.norm(effective_weight @ metric_inverse_weight, 2)), 1.0
                )
                if np.any(q < -q_tolerance) or np.any(~np.isfinite(q)):
                    raise ValueError("The neuronwise metric is invalid.")
                radius = epsilon * np.sqrt(np.maximum(q, 0.0))
                alpha, beta = _slope_ranges(
                    self.activation, preactivation_center - radius, preactivation_center + radius
                )

            center_next = _activation(preactivation_center, self.activation)
            layer_affine = bool(np.all(np.abs(beta - alpha) < _TOL_FIXED))
            all_affine = all_affine and layer_affine

            if index < hidden_count - 1 and layer_affine:
                pending_linear = np.diag(alpha) @ effective_weight
                stage_history.append(
                    {"stage": index, "variant": "AffineComposition", "alpha": alpha, "beta": beta}
                )
                center_current = center_next
                continue

            if index == hidden_count - 1 and all_affine:
                jacobian = (
                    self.A
                    + self.B @ weights[-1] @ np.diag(alpha) @ effective_weight
                )
                bound = float(np.linalg.norm(jacobian, 2))
                stage_history.append(
                    {"stage": index, "variant": "ExactAffine", "alpha": alpha, "beta": beta}
                )
                info: Dict[str, Any] = {
                    "status": "success_affine_network",
                    "valid": True,
                    "variant": "ExactAffine",
                    "lip": bound,
                    "stage_history": stage_history,
                }
                return (
                    self._tightest_cf_bound(bound, info, center, epsilon, scope, algo)
                    if tighten_cf
                    else (bound, info)
                )

            pending_linear = None
            metric_before = metric
            if index < hidden_count - 1:
                candidate = _choose_hidden(
                    metric, effective_weight, weights[index + 1], alpha, beta, algo
                )
                alpha = candidate["alpha"]
                beta = candidate["beta"]
                next_metric = candidate["metric"]
                multiplier = candidate["multiplier"]
                da = np.diag(alpha)
                db = np.diag(beta)
                ds = np.diag(alpha + beta)
                if candidate["variant"] == "CF":
                    x = metric_before
                else:
                    x = _symmetric(
                        metric_before
                        + effective_weight.T @ da @ multiplier @ db @ effective_weight
                    )
                r = 0.5 * effective_weight.T @ ds @ multiplier
                solved_gamma = _solve_spd(x, gamma)
                gamma_next = r.T @ solved_gamma
                omega_next = _symmetric(omega + gamma.T @ solved_gamma)
                if (
                    not np.all(np.isfinite(gamma_next))
                    or not np.all(np.isfinite(omega_next))
                    or _min_eigenvalue(x) <= 0.0
                ):
                    raise ValueError("The prefix certificate propagation failed.")
                gamma, omega = gamma_next, omega_next
                metric = next_metric
                has_prefix = True
                stage_history.append(
                    {
                        "stage": index,
                        "variant": candidate["variant"],
                        "score": candidate["score"],
                        "alpha": alpha,
                        "beta": beta,
                    }
                )
            else:
                terminal = _choose_terminal(
                    gamma,
                    omega,
                    metric,
                    has_prefix,
                    effective_weight,
                    weights[-1],
                    self.A,
                    self.B,
                    alpha,
                    beta,
                    algo,
                )
                alpha = terminal["alpha"]
                beta = terminal["beta"]
                stage_history.append(
                    {
                        "stage": index,
                        "variant": terminal["variant"],
                        "alpha": alpha,
                        "beta": beta,
                    }
                )
                break

            center_current = center_next

        if terminal is None:
            raise RuntimeError("The terminal residual certificate was not computed.")
        bound = terminal["lip"]
        info = {
            "status": "success",
            "valid": True,
            "variant": terminal["variant"],
            "lip": bound,
            "stage_history": stage_history,
        }
        return (
            self._tightest_cf_bound(bound, info, center, epsilon, scope, algo)
            if tighten_cf
            else (bound, info)
        )

    def _tightest_cf_bound(
        self,
        residual_bound: float,
        info: Dict[str, Any],
        center: np.ndarray,
        epsilon: float,
        scope: str,
        algo: str,
    ) -> Tuple[float, Dict[str, Any]]:
        if algo != "CF":
            return residual_bound, info

        branch_estimator = ResNNLipschitzEstimator(
            self.weights,
            self.biases,
            np.zeros_like(self.A),
            self.B,
            self.activation,
        )
        branch_bound, _ = branch_estimator._estimate(
            scope, center, epsilon, "CF", tighten_cf=False
        )
        separable_bound = float(np.linalg.norm(self.A, 2)) + branch_bound
        alpha_global, beta_global = _global_slopes(self.activation)
        slope = max(abs(alpha_global), abs(beta_global))
        trivial_bound = (
            float(np.linalg.norm(self.A, 2))
            + float(np.linalg.norm(self.B, 2))
            * float(np.linalg.norm(self.weights[-1], 2))
            * float(np.prod([np.linalg.norm(weight, 2) for weight in self.weights[:-1]]))
            * slope ** (len(self.weights) - 1)
        )
        bounds = {
            "residual": residual_bound,
            "branch_separable": separable_bound,
            "trivial": trivial_bound,
        }
        selected = min(bounds, key=bounds.get)
        info["cf_bounds"] = bounds
        info["cf_selected_bound"] = selected
        info["lip"] = bounds[selected]
        return bounds[selected], info
