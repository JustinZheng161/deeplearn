"""Framework-agnostic regularization helpers for model parameters."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any


def _flatten(values: Iterable[Any]) -> list[float]:
    result: list[float] = []
    def visit(value: Any) -> None:
        if isinstance(value, (str, bytes)):
            raise TypeError("parameters must contain only numeric values")
        if isinstance(value, Iterable) and not isinstance(value, (int, float, complex)):
            for child in value:
                visit(child)
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("parameters must contain only numeric values")
        if not math.isfinite(value):
            raise ValueError("parameters must contain finite values")
        result.append(float(value))
    visit(values)
    if not result:
        raise ValueError("parameters must not be empty")
    return result


def l1_penalty(parameters: Iterable[Any], *, coefficient: float = 1.0) -> float:
    """Return coefficient times the sum of absolute parameter values."""
    _validate_coefficient(coefficient)
    return float(coefficient) * sum(abs(value) for value in _flatten(parameters))


def l2_penalty(parameters: Iterable[Any], *, coefficient: float = 1.0) -> float:
    """Return coefficient times the sum of squared parameter values."""
    _validate_coefficient(coefficient)
    return float(coefficient) * sum(value * value for value in _flatten(parameters))


def group_lasso_penalty(
    parameter_groups: Iterable[Iterable[float]], *, coefficient: float = 1.0
) -> float:
    """Return coefficient times the sum of L2 norms across parameter groups."""
    _validate_coefficient(coefficient)
    if isinstance(parameter_groups, (str, bytes)):
        raise TypeError("parameter_groups must be a sequence of groups")
    groups = list(parameter_groups)
    if not groups:
        raise ValueError("parameter_groups must not be empty")
    norms = [math.sqrt(sum(value * value for value in _flatten(group))) for group in groups]
    return float(coefficient) * sum(norms)


def elastic_net_penalty(
    parameters: Iterable[Any], *, l1_coefficient: float = 0.5, l2_coefficient: float = 0.5
) -> float:
    """Combine L1 sparsity and L2 shrinkage penalties."""
    _validate_coefficient(l1_coefficient, "l1_coefficient")
    _validate_coefficient(l2_coefficient, "l2_coefficient")
    values = _flatten(parameters)
    return float(l1_coefficient) * sum(abs(value) for value in values) + float(l2_coefficient) * sum(value * value for value in values)


def weight_decay_update(
    parameters: Sequence[float], gradients: Sequence[float], *, learning_rate: float, decay: float
) -> list[float]:
    """Apply a decoupled weight-decay update and return new parameters."""
    values = _vector(parameters, "parameters")
    updates = _vector(gradients, "gradients")
    if len(values) != len(updates):
        raise ValueError("parameters and gradients must have the same length")
    _validate_positive(learning_rate, "learning_rate")
    _validate_coefficient(decay, "decay")
    step = float(learning_rate)
    return [(1.0 - step * float(decay)) * value - step * gradient for value, gradient in zip(values, updates)]


def clip_vector_norm(values: Sequence[float], *, max_norm: float) -> list[float]:
    """Scale a vector down to ``max_norm`` while preserving its direction."""
    vector = _vector(values, "values")
    _validate_positive(max_norm, "max_norm")
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= max_norm or norm == 0:
        return vector.copy()
    scale = float(max_norm) / norm
    return [value * scale for value in vector]


def spectral_normalize_matrix(
    weights: Sequence[Sequence[float]],
    *,
    target_norm: float = 1.0,
    n_power_iterations: int = 10,
) -> list[list[float]]:
    """Scale a matrix by a power-iteration estimate of its spectral norm.

    Spectral normalization constrains the largest singular value of a weight
    matrix, a useful stability control for discriminators and Lipschitz-aware
    networks. Zero matrices are returned unchanged.
    """
    if isinstance(weights, (str, bytes)):
        raise TypeError("weights must be a sequence of rows")
    rows = [list(row) for row in weights]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("weights must be a non-empty rectangular matrix")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for row in rows for value in row):
        raise TypeError("weights must contain numbers")
    if any(not math.isfinite(value) for row in rows for value in row):
        raise ValueError("weights must contain finite values")
    _validate_positive(target_norm, "target_norm")
    if isinstance(n_power_iterations, bool) or not isinstance(n_power_iterations, int):
        raise TypeError("n_power_iterations must be an integer")
    if n_power_iterations < 1:
        raise ValueError("n_power_iterations must be positive")
    matrix = [[float(value) for value in row] for row in rows]
    column_count = len(matrix[0])
    vector = [1.0 / math.sqrt(column_count)] * column_count
    sigma = 0.0
    for _ in range(n_power_iterations):
        left = [sum(row[index] * vector[index] for index in range(column_count)) for row in matrix]
        left_norm = math.sqrt(sum(value * value for value in left))
        if left_norm == 0:
            return matrix
        left = [value / left_norm for value in left]
        right = [sum(matrix[row][index] * left[row] for row in range(len(matrix))) for index in range(column_count)]
        right_norm = math.sqrt(sum(value * value for value in right))
        if right_norm == 0:
            return matrix
        vector = [value / right_norm for value in right]
        sigma = sum(left[row] * matrix[row][index] * vector[index]
                    for row in range(len(matrix)) for index in range(column_count))
    if sigma <= 0:
        return matrix
    scale = float(target_norm) / sigma
    return [[value * scale for value in row] for row in matrix]


def orthogonal_penalty(
    weights: Sequence[Sequence[float]], *, coefficient: float = 1.0
) -> float:
    """Penalize deviation of row Gram products from the identity matrix.

    The penalty ``||W W^T - I||_F^2`` discourages correlated output filters
    while remaining framework-independent. It is useful for linear layers,
    convolution filters flattened by output channel, and attention heads.
    """
    if isinstance(weights, (str, bytes)):
        raise TypeError("weights must be a sequence of rows")
    rows = [list(row) for row in weights]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("weights must be a non-empty rectangular matrix")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for row in rows for value in row):
        raise TypeError("weights must contain numbers")
    if any(not math.isfinite(value) for row in rows for value in row):
        raise ValueError("weights must contain finite values")
    _validate_coefficient(coefficient)
    matrix = [[float(value) for value in row] for row in rows]
    penalty = 0.0
    for left in range(len(matrix)):
        for right in range(len(matrix)):
            gram = sum(matrix[left][column] * matrix[right][column] for column in range(len(matrix[0])))
            difference = gram - (1.0 if left == right else 0.0)
            penalty += difference * difference
    return float(coefficient) * penalty


def gradient_penalty(
    gradients: Sequence[Sequence[float]],
    *,
    target_norm: float = 1.0,
    coefficient: float = 1.0,
) -> float:
    """Return mean squared deviation of gradient norms from ``target_norm``.

    This framework-agnostic form accepts one gradient vector per sampled input
    and is useful for WGAN-GP, R1-style penalties, and Lipschitz diagnostics.
    """
    if isinstance(gradients, (str, bytes)):
        raise TypeError("gradients must be a sequence of vectors")
    rows = [list(row) for row in gradients]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("gradients must be a non-empty rectangular matrix")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for row in rows for value in row):
        raise TypeError("gradients must contain numbers")
    if any(not math.isfinite(value) for row in rows for value in row):
        raise ValueError("gradients must contain finite values")
    _validate_positive(target_norm, "target_norm")
    _validate_coefficient(coefficient)
    target = float(target_norm)
    return float(coefficient) * sum(
        (math.sqrt(sum(float(value) ** 2 for value in row)) - target) ** 2
        for row in rows
    ) / len(rows)


def _vector(values: Sequence[float], name: str) -> list[float]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a numeric sequence")
    result = list(values)
    if not result:
        raise ValueError(f"{name} must not be empty")
    for value in result:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must contain numbers")
        if not math.isfinite(value):
            raise ValueError(f"{name} must contain finite values")
    return [float(value) for value in result]


def _validate_coefficient(value: float, name: str = "coefficient") -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


def _validate_positive(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


__all__ = ["clip_vector_norm", "elastic_net_penalty", "gradient_penalty", "group_lasso_penalty", "l1_penalty", "l2_penalty", "orthogonal_penalty", "spectral_normalize_matrix", "weight_decay_update"]
