"""Dataset utilities for repeatable deep-learning experiments."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any


def stratified_split(
    labels: Sequence[Any],
    validation_fraction: float = 0.2,
    *,
    seed: int | None = None,
) -> tuple[list[int], list[int]]:
    """Return train and validation indices while preserving class membership.

    Each class is shuffled independently, so the result is reproducible when
    ``seed`` is supplied. Classes with at least two samples receive at least
    one validation item and retain at least one training item; singleton
    classes remain in training because they cannot be split safely.
    """
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        raise TypeError("labels must be a non-string sequence")
    if not labels:
        raise ValueError("labels must not be empty")
    if isinstance(validation_fraction, bool) or not isinstance(
        validation_fraction, (int, float)
    ):
        raise TypeError("validation_fraction must be a number")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")

    by_class: dict[Any, list[int]] = {}
    for index, label in enumerate(labels):
        try:
            by_class.setdefault(label, []).append(index)
        except TypeError as exc:
            raise TypeError("labels must contain hashable values") from exc

    rng = random.Random(seed)
    train: list[int] = []
    validation: list[int] = []
    for indices in by_class.values():
        shuffled = indices.copy()
        rng.shuffle(shuffled)
        if len(shuffled) < 2:
            train.extend(shuffled)
            continue
        validation_size = max(1, round(len(shuffled) * validation_fraction))
        validation_size = min(validation_size, len(shuffled) - 1)
        validation.extend(shuffled[:validation_size])
        train.extend(shuffled[validation_size:])

    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def class_balanced_weights(labels: Sequence[Any], *, power: float = 1.0) -> list[float]:
    """Return per-sample inverse-frequency weights normalized to mean one.

    ``power`` controls the correction strength: zero gives uniform weights,
    while one applies full inverse-frequency weighting. Labels must be
    hashable so the result can be used with common weighted samplers.
    """
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        raise TypeError("labels must be a non-string sequence")
    if not labels:
        raise ValueError("labels must not be empty")
    if isinstance(power, bool) or not isinstance(power, (int, float)):
        raise TypeError("power must be a number")
    if power < 0:
        raise ValueError("power must be non-negative")
    counts: dict[Any, int] = {}
    for label in labels:
        try:
            counts[label] = counts.get(label, 0) + 1
        except TypeError as exc:
            raise TypeError("labels must contain hashable values") from exc
    raw = []
    for label in labels:
        raw.append(counts[label] ** (-float(power)))
    mean = sum(raw) / len(raw)
    return [weight / mean for weight in raw]


def weighted_sample_indices(
    weights: Sequence[float], sample_count: int, *, seed: int | None = None,
    replacement: bool = True
) -> list[int]:
    """Sample dataset indices according to non-negative per-item weights.

    Sampling uses a local RNG for reproducibility. With replacement, repeated
    indices are allowed and ``sample_count`` may exceed the dataset size. In
    without-replacement mode each item appears at most once and the requested
    count cannot exceed the number of weights.
    """
    if isinstance(weights, (str, bytes)):
        raise TypeError("weights must be a numeric sequence")
    values = list(weights)
    if not values:
        raise ValueError("weights must not be empty")
    for weight in values:
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError("weights must contain numbers")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("weights must be finite and non-negative")
    if not any(values):
        raise ValueError("at least one weight must be positive")
    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise TypeError("sample_count must be an integer")
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if not isinstance(replacement, bool):
        raise TypeError("replacement must be a boolean")
    if not replacement and sample_count > len(values):
        raise ValueError("sample_count cannot exceed the number of weights without replacement")
    if not replacement and sample_count > sum(weight > 0 for weight in values):
        raise ValueError("without-replacement sampling needs enough positive weights")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")
    rng = random.Random(seed)
    indices = list(range(len(values)))
    if replacement:
        return rng.choices(indices, weights=[float(value) for value in values], k=sample_count)
    selected: list[int] = []
    remaining = [float(value) for value in values]
    for _ in range(sample_count):
        choice = rng.choices(indices, weights=remaining, k=1)[0]
        selected.append(choice)
        position = indices.index(choice)
        indices.pop(position)
        remaining.pop(position)
    return selected


def mixup_batch(
    features: Sequence[Sequence[float]],
    labels: Sequence[Sequence[float]],
    *,
    alpha: float = 1.0,
    seed: int | None = None,
) -> tuple[list[list[float]], list[list[float]], list[int], float]:
    """Mix a numeric batch with a reproducible random permutation.

    A coefficient is sampled from ``Beta(alpha, alpha)`` and each row is
    interpolated with its permuted partner. Labels may be one-hot or soft
    numeric targets; integer class labels should be converted beforehand.
    """
    if isinstance(features, (str, bytes)) or isinstance(labels, (str, bytes)):
        raise TypeError("features and labels must be sequences of rows")
    feature_rows, label_rows = [list(row) for row in features], [list(row) for row in labels]
    if not feature_rows or len(feature_rows) != len(label_rows):
        raise ValueError("features and labels must have the same non-zero batch size")
    feature_width, label_width = len(feature_rows[0]), len(label_rows[0])
    if feature_width == 0 or label_width == 0:
        raise ValueError("feature and label rows must not be empty")
    if any(len(row) != feature_width for row in feature_rows):
        raise ValueError("feature rows must have the same width")
    if any(len(row) != label_width for row in label_rows):
        raise ValueError("label rows must have the same width")
    for name, rows in (("features", feature_rows), ("labels", label_rows)):
        for row in rows:
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in row):
                raise TypeError(f"{name} must contain numeric rows")
            if any(not math.isfinite(value) for value in row):
                raise ValueError(f"{name} must contain finite values")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError("alpha must be a positive number")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a positive number")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")
    rng = random.Random(seed)
    coefficient = rng.betavariate(float(alpha), float(alpha))
    permutation = list(range(len(feature_rows)))
    rng.shuffle(permutation)
    mixed_features = [
        [coefficient * float(left) + (1.0 - coefficient) * float(feature_rows[right][column])
         for column, left in enumerate(row)]
        for row, right in zip(feature_rows, permutation)
    ]
    mixed_labels = [
        [coefficient * float(left) + (1.0 - coefficient) * float(label_rows[right][column])
         for column, left in enumerate(row)]
        for row, right in zip(label_rows, permutation)
    ]
    return mixed_features, mixed_labels, permutation, coefficient


def stratified_kfold(
    labels: Sequence[Any], folds: int, *, seed: int | None = None
) -> list[tuple[list[int], list[int]]]:
    """Return stratified train/validation indices for ``folds`` rounds.

    Each class is shuffled independently and distributed round-robin, so every
    sample appears in exactly one validation fold while class counts differ by
    at most one across folds. A local random generator makes seeded results
    reproducible without changing the caller's global RNG state.
    """
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        raise TypeError("labels must be a non-string sequence")
    if not labels:
        raise ValueError("labels must not be empty")
    if isinstance(folds, bool) or not isinstance(folds, int):
        raise TypeError("folds must be an integer")
    if folds < 2:
        raise ValueError("folds must be at least two")
    if folds > len(labels):
        raise ValueError("folds cannot exceed the number of labels")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")

    by_class: dict[Any, list[int]] = {}
    for index, label in enumerate(labels):
        try:
            by_class.setdefault(label, []).append(index)
        except TypeError as exc:
            raise TypeError("labels must contain hashable values") from exc
    rng = random.Random(seed)
    validation_folds = [[] for _ in range(folds)]
    for indices in by_class.values():
        shuffled = indices.copy()
        rng.shuffle(shuffled)
        for position, index in enumerate(shuffled):
            validation_folds[position % folds].append(index)

    all_indices = set(range(len(labels)))
    result = []
    for validation in validation_folds:
        validation.sort()
        validation_set = set(validation)
        train = sorted(all_indices - validation_set)
        result.append((train, validation))
    return result
