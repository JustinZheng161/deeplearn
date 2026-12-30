"""Small optimal-transport helpers for differentiable matching experiments."""

from __future__ import annotations

import math
from collections.abc import Sequence


def sinkhorn_normalize(
    scores: Sequence[Sequence[float]],
    *,
    temperature: float = 1.0,
    iterations: int = 50,
) -> list[list[float]]:
    """Return an approximately doubly stochastic matrix from similarity scores.

    Exponentiated scores form a positive transport kernel. Alternating row and
    column scaling makes every row sum to ``1 / rows`` and every column sum to
    ``1 / columns``; rectangular matrices therefore remain balanced. This is
    useful for soft matching, optimal-transport losses, and self-supervised
    alignment without requiring a numerical framework.
    """
    if isinstance(scores, (str, bytes)):
        raise TypeError("scores must be a sequence of rows")
    rows = [list(row) for row in scores]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("scores must be a non-empty rectangular matrix")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for row in rows for value in row):
        raise TypeError("scores must contain numbers")
    if any(not math.isfinite(value) for row in rows for value in row):
        raise ValueError("scores must contain finite values")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature must be a positive number")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a positive number")
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise TypeError("iterations must be a positive integer")
    if iterations < 1:
        raise ValueError("iterations must be a positive integer")
    row_count, column_count = len(rows), len(rows[0])
    maximum = max(value for row in rows for value in row)
    kernel = [[math.exp((float(value) - maximum) / float(temperature)) for value in row] for row in rows]
    row_target, column_target = 1.0 / row_count, 1.0 / column_count
    for _ in range(iterations):
        for row in kernel:
            scale = row_target / sum(row)
            for index in range(column_count):
                row[index] *= scale
        column_sums = [sum(kernel[row][column] for row in range(row_count)) for column in range(column_count)]
        for column, total in enumerate(column_sums):
            scale = column_target / total
            for row in range(row_count):
                kernel[row][column] *= scale
    return kernel


__all__ = ["sinkhorn_normalize"]
