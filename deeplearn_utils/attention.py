"""Small, dependency-free scaled dot-product attention helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _matrix(values: Sequence[Sequence[float]], name: str) -> list[list[float]]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of rows")
    rows = [list(row) for row in values]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"{name} must be a non-empty rectangular matrix")
    for row in rows:
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must contain numbers")
            if not math.isfinite(value):
                raise ValueError(f"{name} must contain finite values")
    return [[float(value) for value in row] for row in rows]


def _softmax(values: Sequence[float]) -> list[float]:
    maximum = max(values)
    exponentials = [math.exp(value - maximum) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def scaled_dot_product_attention(
    queries: Sequence[Sequence[float]],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    *,
    mask: Sequence[Sequence[bool]] | None = None,
    scale: float | None = None,
) -> tuple[list[list[float]], list[list[float]]]:
    """Return ``(output, weights)`` for scaled dot-product attention.

    ``mask[row][column]`` is ``True`` when a key may be attended to. Fully
    masked rows are returned as zero weights and zero output instead of NaNs.
    """
    query_rows = _matrix(queries, "queries")
    key_rows = _matrix(keys, "keys")
    value_rows = _matrix(values, "values")
    query_width = len(query_rows[0])
    if len(key_rows[0]) != query_width:
        raise ValueError("queries and keys must have the same feature dimension")
    if len(key_rows) != len(value_rows):
        raise ValueError("keys and values must have the same sequence length")
    value_width = len(value_rows[0])
    if mask is not None:
        mask_rows = [list(row) for row in mask]
        if len(mask_rows) != len(query_rows) or any(len(row) != len(key_rows) for row in mask_rows):
            raise ValueError("mask must match query and key sequence lengths")
        if any(not isinstance(item, bool) for row in mask_rows for item in row):
            raise TypeError("mask must contain booleans")
    else:
        mask_rows = [[True] * len(key_rows) for _ in query_rows]
    divisor = math.sqrt(query_width) if scale is None else scale
    if isinstance(divisor, bool) or not isinstance(divisor, (int, float)) or not math.isfinite(divisor) or divisor <= 0:
        raise ValueError("scale must be positive and finite")
    outputs, weights = [], []
    for query, allowed in zip(query_rows, mask_rows):
        scores = [sum(left * right for left, right in zip(query, key)) / divisor for key in key_rows]
        permitted = [score for score, is_allowed in zip(scores, allowed) if is_allowed]
        row_weights = [0.0] * len(key_rows)
        if permitted:
            normalized = _softmax(permitted)
            position = 0
            for index, is_allowed in enumerate(allowed):
                if is_allowed:
                    row_weights[index] = normalized[position]
                    position += 1
        weights.append(row_weights)
        outputs.append([sum(weight * value[index] for weight, value in zip(row_weights, value_rows)) for index in range(value_width)])
    return outputs, weights


def multi_head_attention(
    queries: Sequence[Sequence[float]],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    *,
    heads: int = 1,
    mask: Sequence[Sequence[bool]] | None = None,
) -> tuple[list[list[float]], list[list[list[float]]]]:
    """Return concatenated outputs and attention weights for multiple heads.

    Feature dimensions are split evenly across heads; each head attends in its
    subspace, and the per-head outputs are concatenated in the original order.
    """
    query_rows = _matrix(queries, "queries")
    key_rows = _matrix(keys, "keys")
    value_rows = _matrix(values, "values")
    if isinstance(heads, bool) or not isinstance(heads, int) or heads < 1:
        raise ValueError("heads must be a positive integer")
    query_width = len(query_rows[0])
    if len(key_rows[0]) != query_width:
        raise ValueError("queries and keys must have the same feature dimension")
    if len(value_rows[0]) % heads or query_width % heads:
        raise ValueError("query and value dimensions must be divisible by heads")
    query_head_width = query_width // heads
    value_head_width = len(value_rows[0]) // heads
    outputs = [[] for _ in query_rows]
    weights = []
    for head in range(heads):
        query_start = head * query_head_width
        value_start = head * value_head_width
        head_queries = [row[query_start : query_start + query_head_width] for row in query_rows]
        head_keys = [row[query_start : query_start + query_head_width] for row in key_rows]
        head_values = [row[value_start : value_start + value_head_width] for row in value_rows]
        head_output, head_weights = scaled_dot_product_attention(
            head_queries, head_keys, head_values, mask=mask
        )
        weights.append(head_weights)
        for index, row in enumerate(head_output):
            outputs[index].extend(row)
    return outputs, weights


def causal_attention_mask(
query_length: int, key_length: int | None = None) -> list[list[bool]]:
    """Return a left-to-right causal mask for autoregressive attention."""
    if isinstance(query_length, bool) or not isinstance(query_length, int) or query_length < 1:
        raise ValueError("query_length must be a positive integer")
    if key_length is None:
        key_length = query_length
    if isinstance(key_length, bool) or not isinstance(key_length, int) or key_length < 1:
        raise ValueError("key_length must be a positive integer")
    offset = key_length - query_length
    return [[column <= row + offset for column in range(key_length)] for row in range(query_length)]


def alibi_slopes(heads: int) -> list[float]:
    """Return deterministic ALiBi slopes for ``heads`` attention heads."""
    if isinstance(heads, bool) or not isinstance(heads, int) or heads < 1:
        raise ValueError("heads must be a positive integer")
    exponent = 2.0 ** (-8.0 / heads)
    return [exponent ** (index + 1) for index in range(heads)]


def alibi_bias(
    heads: int,
    query_length: int,
    key_length: int | None = None,
    *,
    slopes: Sequence[float] | None = None,
) -> list[list[list[float]]]:
    """Return ALiBi-style linear relative-position biases per attention head.

    Keys farther behind a query receive a larger negative bias. The returned
    tensor is shaped ``[heads][query_length][key_length]`` and can be added to
    attention logits before softmax.
    """
    if isinstance(heads, bool) or not isinstance(heads, int) or heads < 1:
        raise ValueError("heads must be a positive integer")
    for name, value in (("query_length", query_length), ("key_length", key_length)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    if key_length is None:
        key_length = query_length
    if slopes is None:
        head_slopes = alibi_slopes(heads)
    else:
        if isinstance(slopes, (str, bytes)):
            raise TypeError("slopes must be a numeric sequence")
        head_slopes = list(slopes)
        if len(head_slopes) != heads:
            raise ValueError("slopes must match heads")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in head_slopes):
            raise TypeError("slopes must contain numbers")
        if any(not math.isfinite(value) or value <= 0 for value in head_slopes):
            raise ValueError("slopes must be positive and finite")
        head_slopes = [float(value) for value in head_slopes]
    offset = key_length - query_length
    return [
        [[-slope * max(0, query + offset - key) for key in range(key_length)]
         for query in range(query_length)]
        for slope in head_slopes
    ]


def attention_pool(
    queries: Sequence[Sequence[float]], keys: Sequence[Sequence[float]], values: Sequence[Sequence[float]]
) -> list[float]:
    """Pool values using the attention distribution for the first query."""
    output, _ = scaled_dot_product_attention(queries, keys, values)
    return output[0]


__all__ = ["alibi_bias", "alibi_slopes", "attention_pool", "causal_attention_mask", "multi_head_attention", "scaled_dot_product_attention"]
