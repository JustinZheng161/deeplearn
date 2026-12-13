"""Dependency-free ranking metrics for binary classifiers."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _paired(scores: Sequence[float], labels: Sequence[int]) -> tuple[list[float], list[int]]:
    values, targets = list(scores), list(labels)
    if not values or len(values) != len(targets):
        raise ValueError("scores and labels must be non-empty and have the same length")
    for score in values:
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("scores must contain finite numbers")
    for label in targets:
        if isinstance(label, bool) or label not in (0, 1):
            raise ValueError("labels must contain only zero and one")
    if not any(targets) or all(targets):
        raise ValueError("labels must contain both positive and negative examples")
    return [float(score) for score in values], [int(label) for label in targets]


def pairwise_hinge_ranking_loss(
    scores: Sequence[float], labels: Sequence[int], *, margin: float = 1.0
) -> float:
    """Return mean pairwise hinge loss for binary ranking scores.

    Every positive-negative pair contributes ``max(0, margin - positive +
    negative)``. The objective is useful when a model should learn ordering
    quality directly rather than a fixed classification threshold.

    Runs in O(n log n) time and O(n) memory without constructing pairs.
    """
    values, targets = _paired(scores, labels)
    if isinstance(margin, bool) or not isinstance(margin, (int, float)):
        raise TypeError("margin must be a number")
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be positive and finite")
    positives = [score for score, label in zip(values, targets) if label == 1]
    negatives = sorted(score for score, label in zip(values, targets) if label == 0)
    negative_count = len(negatives)
    pair_count = len(positives) * negative_count

    def scaled_difference(upper: float, lower: float, weight: float) -> float:
        gap = upper - lower
        if math.isfinite(gap):
            return gap * weight
        # A finite pair difference can overflow before averaging. Apply the
        # factor to each side first only when direct subtraction overflowed.
        return upper * weight - lower * weight

    # Translated suffix sums avoid subtracting two large absolute score sums.
    # suffix[i] = sum_{j >= i}(negative[j] - negative[i]) / pair_count.
    suffix = [0.0] * negative_count
    for i in range(negative_count - 2, -1, -1):
        weight = (negative_count - i - 1) / pair_count
        suffix[i] = suffix[i + 1] + scaled_difference(negatives[i + 1], negatives[i], weight)

    def contribution(positive: float) -> float:
        lo, hi = 0, negative_count
        while lo < hi:
            mid = (lo + hi) // 2
            # Search by comparing the gap to the margin. Computing the
            # threshold as positive - margin rounds away small margins
            # if the scores have a large common offset.
            if negatives[mid] - positive <= -margin:
                lo = mid + 1
            else:
                hi = mid
        if lo == negative_count:
            return 0.0
        weight = (negative_count - lo) / pair_count
        difference = negatives[lo] - positive
        first = difference + margin
        if math.isfinite(first):
            offset = first * weight
        else:
            offset = scaled_difference(negatives[lo], positive, weight) + margin * weight
        return suffix[lo] + max(0.0, offset)

    try:
        return math.fsum(contribution(positive) for positive in positives)
    except OverflowError:
        # All contributions are nonnegative.
        return math.inf


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Return the probability that a random positive ranks above a negative."""
    values, targets = _paired(scores, labels)
    order = sorted(range(len(values)), key=values.__getitem__)
    rank_sum = 0.0
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        rank_sum += average_rank * sum(targets[order[item]] for item in range(index, end))
        index = end
    positives = sum(targets)
    negatives = len(targets) - positives
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def precision_recall_curve(scores: Sequence[float], labels: Sequence[int]) -> tuple[list[float], list[float], list[float]]:
    """Return precision, recall, and descending score thresholds."""
    values, targets = _paired(scores, labels)
    order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
    positives = sum(targets)
    true_positive = false_positive = 0
    precision, recall, thresholds = [], [], []
    for position, index in enumerate(order):
        true_positive += targets[index]
        false_positive += 1 - targets[index]
        if position == len(order) - 1 or values[index] != values[order[position + 1]]:
            precision.append(true_positive / (true_positive + false_positive))
            recall.append(true_positive / positives)
            thresholds.append(values[index])
    return precision, recall, thresholds


def average_precision(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Return the area under the precision-recall staircase."""
    precision, recall, _ = precision_recall_curve(scores, labels)
    previous_recall = 0.0
    area = 0.0
    for current_precision, current_recall in zip(precision, recall):
        area += current_precision * (current_recall - previous_recall)
        previous_recall = current_recall
    return area


def best_f1_threshold(scores: Sequence[float], labels: Sequence[int]) -> tuple[float, float]:
    """Return the maximum F1 threshold for predictions with score >= threshold.

    For equal maxima, return the highest score threshold. Tied scores are
    considered as a group; the sweep takes O(n log n) time.
    """
    values, targets = _paired(scores, labels)
    order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
    total_positive = sum(targets)
    best_threshold = values[order[0]]
    best_numerator, best_denominator = 0, 1
    true_positive = 0
    for position, index in enumerate(order):
        true_positive += targets[index]
        score = values[index]
        if position + 1 < len(order) and score == values[order[position + 1]]:
            continue
        # F1 = 2 TP / (number predicted positive + number actually positive).
        numerator, denominator = 2 * true_positive, position + 1 + total_positive
        if numerator * best_denominator > best_numerator * denominator:
            best_threshold = score
            best_numerator, best_denominator = numerator, denominator
    return best_threshold, best_numerator / best_denominator


__all__ = ["average_precision", "best_f1_threshold", "pairwise_hinge_ranking_loss", "precision_recall_curve", "roc_auc"]
