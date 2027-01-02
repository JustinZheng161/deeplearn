"""Dependency-light metric-learning losses for embedding models."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _vectors(embeddings: Sequence[Sequence[float]]) -> list[list[float]]:
    if isinstance(embeddings, (str, bytes)):
        raise TypeError("embeddings must be a sequence of vectors")
    rows = [list(row) for row in embeddings]
    if not rows:
        raise ValueError("embeddings must not be empty")
    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise ValueError("embeddings must be a non-empty rectangular matrix")
    for row in rows:
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("embeddings must contain numbers")
            if not math.isfinite(value):
                raise ValueError("embeddings must contain finite values")
    return [[float(value) for value in row] for row in rows]


def _distance(left: Sequence[float], right: Sequence[float], squared: bool = False) -> float:
    value = sum((a - b) ** 2 for a, b in zip(left, right))
    return value if squared else math.sqrt(value)


def contrastive_loss(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    margin: float = 1.0,
    squared: bool = False,
) -> float:
    """Return pairwise contrastive loss for similar (1) and dissimilar (0) pairs."""
    first = _vectors(left)
    second = _vectors(right)
    targets = list(labels)
    if len(first) != len(second) or len(first) != len(targets):
        raise ValueError("left, right, and labels must have the same length")
    if len(first[0]) != len(second[0]):
        raise ValueError("embedding vectors must have the same dimension")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be positive and finite")
    losses = []
    for one, two, label in zip(first, second, targets):
        if isinstance(label, bool) or label not in {0, 1}:
            raise ValueError("labels must contain only zero or one")
        distance = _distance(one, two, squared=squared)
        negative = max(0.0, float(margin) - distance) ** 2
        losses.append(distance if label and squared else distance ** 2 if label else negative)
    return sum(losses) / len(losses)


def cosine_embedding_loss(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    margin: float = 0.0,
) -> float:
    """Return pairwise cosine embedding loss for similar and dissimilar pairs.

    Similar pairs minimize ``1 - cosine_similarity``; dissimilar pairs are
    penalized only when their similarity exceeds ``margin``.
    """
    first = _vectors(left)
    second = _vectors(right)
    targets = list(labels)
    if len(first) != len(second) or len(first) != len(targets):
        raise ValueError("left, right, and labels must have the same length")
    if len(first[0]) != len(second[0]):
        raise ValueError("embedding vectors must have the same dimension")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin):
        raise ValueError("margin must be finite")
    if not -1 <= margin <= 1:
        raise ValueError("margin must be between -1 and one")
    losses = []
    for one, two, label in zip(first, second, targets):
        if isinstance(label, bool) or label not in {-1, 1}:
            raise ValueError("labels must contain only negative one or one")
        left_norm = math.sqrt(sum(value * value for value in one))
        right_norm = math.sqrt(sum(value * value for value in two))
        if left_norm == 0 or right_norm == 0:
            raise ValueError("embedding vectors must not be zero vectors")
        similarity = sum(a * b for a, b in zip(one, two)) / (left_norm * right_norm)
        losses.append(1.0 - similarity if label == 1 else max(0.0, similarity - float(margin)))
    return sum(losses) / len(losses)


def triplet_margin_loss(
    anchors: Sequence[Sequence[float]],
    positives: Sequence[Sequence[float]],
    negatives: Sequence[Sequence[float]],
    *,
    margin: float = 1.0,
    squared: bool = False,
) -> float:
    """Return mean hinge loss enforcing positives closer than negatives."""
    first = _vectors(anchors)
    positive = _vectors(positives)
    negative = _vectors(negatives)
    if not len(first) == len(positive) == len(negative):
        raise ValueError("anchors, positives, and negatives must have the same length")
    dimensions = len(first[0])
    if any(len(row) != dimensions for row in positive + negative):
        raise ValueError("embedding vectors must have the same dimension")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be positive and finite")
    losses = []
    for anchor, close, far in zip(first, positive, negative):
        positive_distance = _distance(anchor, close, squared=squared)
        negative_distance = _distance(anchor, far, squared=squared)
        losses.append(max(0.0, positive_distance - negative_distance + float(margin)))
    return sum(losses) / len(losses)


def supervised_contrastive_loss(
    embeddings: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    temperature: float = 0.1,
) -> float:
    """Return supervised contrastive loss over a labeled embedding batch."""
    rows = _vectors(embeddings)
    targets = list(labels)
    if len(rows) != len(targets):
        raise ValueError("embeddings and labels must have the same length")
    if any(isinstance(label, bool) or not isinstance(label, int) for label in targets):
        raise TypeError("labels must contain integer class indices")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature must be a number")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    norms = [math.sqrt(sum(value * value for value in row)) for row in rows]
    if any(norm == 0 for norm in norms):
        raise ValueError("embeddings must not contain zero vectors")
    normalized = [[value / norm for value in row] for row, norm in zip(rows, norms)]
    losses = []
    for anchor, label in enumerate(targets):
        positive_indices = [index for index, value in enumerate(targets) if index != anchor and value == label]
        if not positive_indices:
            continue
        logits = [sum(left * right for left, right in zip(normalized[anchor], row)) / temperature
                  for index, row in enumerate(normalized) if index != anchor]
        maximum = max(logits)
        log_denominator = maximum + math.log(sum(math.exp(logit - maximum) for logit in logits))
        positive_logits = [logits[index - (index > anchor)] for index in positive_indices]
        losses.append(sum(log_denominator - logit for logit in positive_logits) / len(positive_logits))
    if not losses:
        raise ValueError("batch must contain at least one class with two samples")
    return sum(losses) / len(losses)


def info_nce_loss(
    queries: Sequence[Sequence[float]],
    keys: Sequence[Sequence[float]],
    *,
    temperature: float = 0.1,
    symmetric: bool = True,
) -> float:
    """Return an in-batch InfoNCE loss for aligned query/key embeddings.

    Row ``i`` in ``queries`` is treated as the positive pair for row ``i``
    in ``keys``; all other rows provide negatives. Cosine similarities are
    used after normalization. ``symmetric=True`` also predicts queries from
    keys, as in the common CLIP-style objective.
    """
    left = _vectors(queries)
    right = _vectors(keys)
    if len(left) != len(right):
        raise ValueError("queries and keys must have the same batch size")
    if len(left) < 2:
        raise ValueError("InfoNCE requires at least two pairs")
    if len(left[0]) != len(right[0]):
        raise ValueError("queries and keys must have the same embedding dimension")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature must be a number")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if not isinstance(symmetric, bool):
        raise TypeError("symmetric must be a boolean")

    def normalize(rows: list[list[float]]) -> list[list[float]]:
        normalized = []
        for row in rows:
            norm = math.sqrt(sum(value * value for value in row))
            if norm == 0:
                raise ValueError("embeddings must not contain zero vectors")
            normalized.append([value / norm for value in row])
        return normalized

    normalized_left = normalize(left)
    normalized_right = normalize(right)
    scale = float(temperature)
    similarities = [
        [sum(a * b for a, b in zip(query, key)) / scale for key in normalized_right]
        for query in normalized_left
    ]

    def directional_loss(scores: list[list[float]]) -> float:
        losses = []
        for index, row in enumerate(scores):
            maximum = max(row)
            log_denominator = maximum + math.log(sum(math.exp(value - maximum) for value in row))
            losses.append(log_denominator - row[index])
        return sum(losses) / len(losses)

    loss = directional_loss(similarities)
    if symmetric:
        loss = (loss + directional_loss([list(column) for column in zip(*similarities)])) / 2.0
    return loss


def barlow_twins_loss(
    first_view: Sequence[Sequence[float]],
    second_view: Sequence[Sequence[float]],
    *,
    redundancy_weight: float = 0.005,
    epsilon: float = 1e-12,
) -> float:
    """Return the Barlow Twins invariance and redundancy-reduction loss.

    Each view is standardized feature-wise across the batch, then their cross
    correlation matrix is formed. Diagonal entries target one while
    off-diagonal entries are penalized by ``redundancy_weight``.
    """
    first = _vectors(first_view)
    second = _vectors(second_view)
    if len(first) != len(second) or len(first) < 2:
        raise ValueError("views must have the same batch size of at least two")
    width = len(first[0])
    if len(second[0]) != width:
        raise ValueError("views must have the same embedding dimension")
    if isinstance(redundancy_weight, bool) or not isinstance(redundancy_weight, (int, float)):
        raise TypeError("redundancy_weight must be a non-negative number")
    if not math.isfinite(redundancy_weight) or redundancy_weight < 0:
        raise ValueError("redundancy_weight must be a non-negative number")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError("epsilon must be a positive number")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive number")
    means_first = [sum(row[index] for row in first) / len(first) for index in range(width)]
    means_second = [sum(row[index] for row in second) / len(second) for index in range(width)]
    scales_first = [math.sqrt(sum((row[index] - means_first[index]) ** 2 for row in first) / len(first) + epsilon) for index in range(width)]
    scales_second = [math.sqrt(sum((row[index] - means_second[index]) ** 2 for row in second) / len(second) + epsilon) for index in range(width)]
    normalized_first = [[(row[index] - means_first[index]) / scales_first[index] for index in range(width)] for row in first]
    normalized_second = [[(row[index] - means_second[index]) / scales_second[index] for index in range(width)] for row in second]
    correlation = [[sum(left[index] * right[jndex] for left, right in zip(normalized_first, normalized_second)) / len(first) for jndex in range(width)] for index in range(width)]
    diagonal = sum((correlation[index][index] - 1.0) ** 2 for index in range(width))
    off_diagonal = sum(correlation[index][jndex] ** 2 for index in range(width) for jndex in range(width) if index != jndex)
    return diagonal + float(redundancy_weight) * off_diagonal


def vicreg_loss(
    first_view: Sequence[Sequence[float]],
    second_view: Sequence[Sequence[float]],
    *,
    invariance_weight: float = 25.0,
    variance_weight: float = 25.0,
    covariance_weight: float = 1.0,
    variance_target: float = 1.0,
    epsilon: float = 1e-4,
) -> float:
    """Return VICReg's invariance, variance, and covariance objective.

    The invariance term aligns paired views, the variance hinge prevents
    collapsed feature dimensions, and the covariance term discourages
    redundant dimensions without requiring negative samples.
    """
    first = _vectors(first_view)
    second = _vectors(second_view)
    if len(first) != len(second) or len(first) < 2:
        raise ValueError("views must have the same batch size of at least two")
    width = len(first[0])
    if len(second[0]) != width:
        raise ValueError("views must have the same embedding dimension")
    for name, value in (
        ("invariance_weight", invariance_weight),
        ("variance_weight", variance_weight),
        ("covariance_weight", covariance_weight),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a non-negative number")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a non-negative number")
    if isinstance(variance_target, bool) or not isinstance(variance_target, (int, float)):
        raise TypeError("variance_target must be positive")
    if not math.isfinite(variance_target) or variance_target <= 0:
        raise ValueError("variance_target must be positive and finite")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError("epsilon must be positive")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    means = [
        [sum(row[index] for row in view) / len(view) for index in range(width)]
        for view in (first, second)
    ]
    centered = [
        [[row[index] - means[view_index][index] for index in range(width)] for row in view]
        for view_index, view in enumerate((first, second))
    ]
    invariance = sum((left - right) ** 2 for row_a, row_b in zip(first, second) for left, right in zip(row_a, row_b)) / (len(first) * width)
    variance = 0.0
    covariance = 0.0
    for view in centered:
        standard_deviations = [math.sqrt(sum(row[index] ** 2 for row in view) / len(view) + epsilon) for index in range(width)]
        variance += sum(max(0.0, float(variance_target) - deviation) for deviation in standard_deviations) / width
        covariance_matrix = [[sum(row[left] * row[right] for row in view) / len(view) for right in range(width)] for left in range(width)]
        covariance += sum(covariance_matrix[left][right] ** 2 for left in range(width) for right in range(width) if left != right) / width
    variance /= 2.0
    covariance /= 2.0
    return (float(invariance_weight) * invariance
            + float(variance_weight) * variance
            + float(covariance_weight) * covariance)


def prototypical_loss(
    support_embeddings: Sequence[Sequence[float]],
    support_labels: Sequence[object],
    query_embeddings: Sequence[Sequence[float]],
    query_labels: Sequence[object],
    *,
    squared: bool = True,
) -> float:
    """Return episodic classification loss from support-set class prototypes.

    Each prototype is the mean support embedding for a class. Query logits are
    negative distances to those prototypes, so the loss can train few-shot
    embedding models without requiring a classifier head.
    """
    support = _vectors(support_embeddings)
    query = _vectors(query_embeddings)
    support_targets = list(support_labels)
    query_targets = list(query_labels)
    if len(support) != len(support_targets) or not support_targets:
        raise ValueError("support embeddings and labels must have the same non-empty length")
    if len(query) != len(query_targets) or not query_targets:
        raise ValueError("query embeddings and labels must have the same non-empty length")
    if len(support[0]) != len(query[0]):
        raise ValueError("support and query embeddings must have the same dimension")
    classes = list(dict.fromkeys(support_targets))
    if len(classes) < 2:
        raise ValueError("support set must contain at least two classes")
    if any(label not in classes for label in query_targets):
        raise ValueError("query labels must appear in the support set")
    prototypes = {
        label: [
            sum(row[index] for row, target in zip(support, support_targets) if target == label)
            / support_targets.count(label)
            for index in range(len(support[0]))
        ]
        for label in classes
    }
    losses = []
    for embedding, target in zip(query, query_targets):
        logits = [-_distance(embedding, prototypes[label], squared=squared) for label in classes]
        maximum = max(logits)
        normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in logits))
        losses.append(normalizer - logits[classes.index(target)])
    return sum(losses) / len(losses)


def pairwise_distance_matrix(
    embeddings: Sequence[Sequence[float]], *, squared: bool = False
) -> list[list[float]]:
    """Return a symmetric pairwise Euclidean distance matrix."""
    rows = _vectors(embeddings)
    return [[_distance(left, right, squared=squared) for right in rows] for left in rows]


def batch_hard_triplet_loss(
    embeddings: Sequence[Sequence[float]], labels: Sequence[int], *, margin: float = 1.0, squared: bool = False
) -> float:
    """Use hardest positive and hardest negative for each valid batch anchor."""
    rows = _vectors(embeddings)
    targets = list(labels)
    if len(rows) != len(targets):
        raise ValueError("embeddings and labels must have the same length")
    if any(isinstance(label, bool) or not isinstance(label, int) for label in targets):
        raise TypeError("labels must contain integer class indices")
    distances = pairwise_distance_matrix(rows, squared=squared)
    losses = []
    for index, label in enumerate(targets):
        positives = [distances[index][other] for other, value in enumerate(targets) if other != index and value == label]
        negatives = [distances[index][other] for other, value in enumerate(targets) if value != label]
        if positives and negatives:
            losses.append(max(0.0, max(positives) - min(negatives) + margin))
    if not losses:
        raise ValueError("batch must contain an anchor with both positive and negative examples")
    return sum(losses) / len(losses)


__all__ = [
    "barlow_twins_loss",
    "batch_hard_triplet_loss",
    "contrastive_loss",
    "cosine_embedding_loss",
    "info_nce_loss",
    "pairwise_distance_matrix",
    "prototypical_loss",
    "supervised_contrastive_loss",
    "triplet_margin_loss",
    "vicreg_loss",
]
