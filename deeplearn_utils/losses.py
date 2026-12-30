"""Dependency-light losses for classification and segmentation experiments."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _probability(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between zero and one")
    return float(value)


def binary_focal_loss(
    targets: Sequence[int], probabilities: Sequence[float], *, gamma: float = 2.0, alpha: float = 0.25, epsilon: float = 1e-15
) -> float:
    """Return mean binary focal loss from labels and positive probabilities."""
    if isinstance(targets, (str, bytes)) or isinstance(probabilities, (str, bytes)):
        raise TypeError("targets and probabilities must be sequences")
    labels = list(targets)
    scores = list(probabilities)
    if not labels or len(labels) != len(scores):
        raise ValueError("targets and probabilities must have the same non-zero length")
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be a finite non-negative number")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be between zero and one")
    if not 0 < epsilon < 0.5:
        raise ValueError("epsilon must be between zero and one half")
    losses = []
    for target, probability in zip(labels, scores):
        if isinstance(target, bool) or target not in {0, 1}:
            raise ValueError("targets must contain only zero or one")
        probability = _probability(probability, "probabilities")
        clipped = min(max(probability, epsilon), 1.0 - epsilon)
        true_probability = clipped if target else 1.0 - clipped
        weight = alpha if target else 1.0 - alpha
        losses.append(-weight * (1.0 - true_probability) ** float(gamma) * math.log(true_probability))
    return sum(losses) / len(losses)


def binary_focal_loss_with_logits(
    targets: Sequence[int], logits: Sequence[float], *, gamma: float = 2.0, alpha: float = 0.25
) -> float:
    """Return mean binary focal loss directly from raw logits."""
    if isinstance(targets, (str, bytes)) or isinstance(logits, (str, bytes)):
        raise TypeError("targets and logits must be sequences")
    labels, values = list(targets), list(logits)
    if not labels or len(labels) != len(values):
        raise ValueError("targets and logits must have the same non-zero length")
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be a finite non-negative number")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be between zero and one")
    losses = []
    for target, logit in zip(labels, values):
        if isinstance(target, bool) or target not in {0, 1}:
            raise ValueError("targets must contain only zero or one")
        if isinstance(logit, bool) or not isinstance(logit, (int, float)) or not math.isfinite(logit):
            raise ValueError("logits must contain finite numbers")
        value = float(logit)
        log_probability = -max(-value, 0.0) - math.log1p(math.exp(-abs(value))) if target else -max(value, 0.0) - math.log1p(math.exp(-abs(value)))
        true_probability = math.exp(log_probability)
        weight = float(alpha) if target else 1.0 - float(alpha)
        losses.append(-weight * (1.0 - true_probability) ** float(gamma) * log_probability)
    return sum(losses) / len(losses)


def binary_focal_loss_with_logits_batch(
    targets: Sequence[int], logits: Sequence[float], *, gamma: float = 2.0, alpha: float = 0.25
) -> float:
    """Return mean binary focal loss across a raw-logit batch."""
    return binary_focal_loss_with_logits(targets, logits, gamma=gamma, alpha=alpha)


def multiclass_focal_loss(
    targets: Sequence[int], probabilities: Sequence[Sequence[float]], *, gamma: float = 2.0, alpha: float = 1.0, epsilon: float = 1e-15
) -> float:
    """Return mean focal loss for normalized multiclass probabilities."""
    labels = list(targets)
    rows = [list(row) for row in probabilities]
    if not labels or len(labels) != len(rows):
        raise ValueError("targets and probabilities must have the same non-zero length")
    if gamma < 0 or not math.isfinite(gamma) or alpha <= 0 or not math.isfinite(alpha):
        raise ValueError("gamma must be non-negative and alpha must be positive")
    losses = []
    class_count = None
    for target, row in zip(labels, rows):
        if isinstance(target, bool) or not isinstance(target, int):
            raise TypeError("targets must contain integer class indices")
        if not row:
            raise ValueError("probability rows must not be empty")
        class_count = class_count or len(row)
        if len(row) != class_count or target < 0 or target >= len(row):
            raise ValueError("invalid class index or inconsistent class count")
        values = [_probability(value, "probabilities") for value in row]
        if not math.isclose(sum(values), 1.0, abs_tol=1e-8):
            raise ValueError("each probability row must sum to one")
        true_probability = min(max(values[target], epsilon), 1.0 - epsilon)
        losses.append(-float(alpha) * (1.0 - true_probability) ** float(gamma) * math.log(true_probability))
    return sum(losses) / len(losses)


def multiclass_focal_loss_with_logits(
    targets: Sequence[int], logits: Sequence[Sequence[float]], *, gamma: float = 2.0, alpha: float = 1.0
) -> float:
    """Return mean multiclass focal loss directly from unnormalized logits."""
    labels = list(targets)
    rows = [list(row) for row in logits]
    if not labels or len(labels) != len(rows):
        raise ValueError("targets and logits must have the same non-zero length")
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be a finite non-negative number")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a positive finite number")
    losses = []
    class_count = None
    for target, row in zip(labels, rows):
        if isinstance(target, bool) or not isinstance(target, int):
            raise TypeError("targets must contain integer class indices")
        if not row or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in row):
            raise ValueError("logit rows must contain finite numbers")
        class_count = class_count or len(row)
        if len(row) != class_count or target < 0 or target >= len(row):
            raise ValueError("invalid class index or inconsistent class count")
        maximum = max(row)
        log_normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in row))
        log_probability = row[target] - log_normalizer
        probability = math.exp(log_probability)
        losses.append(-float(alpha) * (1.0 - probability) ** float(gamma) * log_probability)
    return sum(losses) / len(losses)


def balanced_softmax_loss(
    target: int,
    logits: Sequence[float],
    class_counts: Sequence[int],
) -> float:
    """Return Balanced Softmax loss for one long-tailed classification item.

    Class frequencies adjust the normalizer in logit space, letting the
    training objective account for the empirical class prior without first
    materializing probabilities.
    """
    if isinstance(target, bool) or not isinstance(target, int):
        raise TypeError("target must be an integer class index")
    values = list(logits)
    counts = list(class_counts)
    if len(values) < 2 or len(values) != len(counts):
        raise ValueError("logits and class_counts must have the same at least-two length")
    if target < 0 or target >= len(values):
        raise ValueError("target must be a valid class index")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
        raise ValueError("logits must contain finite numbers")
    if any(isinstance(count, bool) or not isinstance(count, int) or count <= 0 for count in counts):
        raise ValueError("class_counts must contain positive integers")
    adjusted = [float(value) + math.log(count) for value, count in zip(values, counts)]
    maximum = max(adjusted)
    log_normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in adjusted))
    return log_normalizer - adjusted[target]


def balanced_softmax_loss_batch(
    targets: Sequence[int],
    logits: Sequence[Sequence[float]],
    class_counts: Sequence[int],
) -> float:
    """Return mean Balanced Softmax loss across a classification batch."""
    if isinstance(targets, (str, bytes)) or isinstance(logits, (str, bytes)):
        raise TypeError("targets and logits must be sequences")
    labels, rows = list(targets), list(logits)
    if not labels or len(labels) != len(rows):
        raise ValueError("targets and logits must have the same non-zero length")
    losses = [balanced_softmax_loss(target, row, class_counts) for target, row in zip(labels, rows)]
    return sum(losses) / len(losses)


def class_balanced_focal_loss(
    target: int,
    logits: Sequence[float],
    class_counts: Sequence[int],
    *,
    beta: float = 0.9999,
    gamma: float = 2.0,
) -> float:
    """Return class-balanced focal loss for one long-tailed item.

    The effective-number weight gives rarer classes more influence while the
    focal factor down-weights examples that are already easy to classify.
    Weights are normalized to have mean one, preserving the usual loss scale.
    """
    if isinstance(target, bool) or not isinstance(target, int):
        raise TypeError("target must be an integer class index")
    values = list(logits)
    counts = list(class_counts)
    if len(values) < 2 or len(values) != len(counts):
        raise ValueError("logits and class_counts must have the same at least-two length")
    if target < 0 or target >= len(values):
        raise ValueError("target must be a valid class index")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
        raise ValueError("logits must contain finite numbers")
    if any(isinstance(count, bool) or not isinstance(count, int) or count <= 0 for count in counts):
        raise ValueError("class_counts must contain positive integers")
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or not 0 <= beta < 1:
        raise ValueError("beta must be in the interval [0, 1)")
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be a finite non-negative number")
    beta = float(beta)
    effective_weights = [
        1.0 if beta == 0 else (1.0 - beta) / (1.0 - beta ** count)
        for count in counts
    ]
    mean_weight = sum(effective_weights) / len(effective_weights)
    weight = effective_weights[target] / mean_weight
    maximum = max(values)
    log_normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in values))
    log_probability = float(values[target]) - log_normalizer
    probability = math.exp(log_probability)
    return -weight * (1.0 - probability) ** float(gamma) * log_probability


def class_balanced_focal_loss_batch(
    targets: Sequence[int],
    logits: Sequence[Sequence[float]],
    class_counts: Sequence[int],
    *,
    beta: float = 0.9999,
    gamma: float = 2.0,
) -> float:
    """Return the mean class-balanced focal loss across a batch."""
    if isinstance(targets, (str, bytes)) or isinstance(logits, (str, bytes)):
        raise TypeError("targets and logits must be sequences")
    labels, rows = list(targets), list(logits)
    if not labels or len(labels) != len(rows):
        raise ValueError("targets and logits must have the same non-zero length")
    losses = [
        class_balanced_focal_loss(target, row, class_counts, beta=beta, gamma=gamma)
        for target, row in zip(labels, rows)
    ]
    return sum(losses) / len(losses)


def multiclass_dice_loss(
    targets: Sequence[int],
    probabilities: Sequence[Sequence[float]],
    *,
    include_background: bool = True,
    smooth: float = 1.0,
    class_weights: Sequence[float] | None = None,
) -> float:
    """Return mean soft Dice loss for integer-labeled multiclass masks.

    ``probabilities`` contains one class-probability row per flattened mask
    element. Class scores are averaged equally by default; ``class_weights``
    can emphasize rare foreground classes without requiring one-hot targets.
    """
    if isinstance(targets, (str, bytes)) or isinstance(probabilities, (str, bytes)):
        raise TypeError("targets and probabilities must be sequences")
    labels, rows = list(targets), [list(row) for row in probabilities]
    if not labels or len(labels) != len(rows):
        raise ValueError("targets and probabilities must have the same non-zero length")
    if isinstance(include_background, bool) is False:
        raise TypeError("include_background must be a boolean")
    if isinstance(smooth, bool) or not isinstance(smooth, (int, float)):
        raise TypeError("smooth must be a number")
    if not math.isfinite(smooth) or smooth < 0:
        raise ValueError("smooth must be finite and non-negative")
    class_count = len(rows[0])
    if class_count < 2 or any(len(row) != class_count for row in rows):
        raise ValueError("probability rows must share at least two classes")
    if class_weights is not None:
        if isinstance(class_weights, (str, bytes)):
            raise TypeError("class_weights must be a numeric sequence")
        weights = list(class_weights)
        if len(weights) != class_count:
            raise ValueError("class_weights must match the class count")
        if any(isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("class_weights must be finite and non-negative")
        if sum(weights) == 0:
            raise ValueError("class_weights must contain a positive value")
        weights = [float(weight) for weight in weights]
    else:
        weights = [1.0] * class_count
    labels = [] if not labels else labels
    for target, row in zip(labels, rows):
        if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < class_count:
            raise ValueError("targets must be valid class indices")
        values = [_probability(value, "probabilities") for value in row]
        if not math.isclose(sum(values), 1.0, abs_tol=1e-8):
            raise ValueError("each probability row must sum to one")
    start = 0 if include_background else 1
    active = list(range(start, class_count))
    scores = []
    for class_index in active:
        intersection = sum(row[class_index] for target, row in zip(labels, rows) if target == class_index)
        target_mass = sum(target == class_index for target in labels)
        predicted_mass = sum(row[class_index] * row[class_index] for row in rows)
        dice = (2.0 * intersection + smooth) / (target_mass + predicted_mass + smooth)
        scores.append((1.0 - dice, weights[class_index]))
    total_weight = sum(weight for _, weight in scores)
    return sum(loss * weight for loss, weight in scores) / total_weight


def multiclass_dice_loss_batch(
    targets: Sequence[Sequence[int]],
    probabilities: Sequence[Sequence[Sequence[float]]],
    *,
    include_background: bool = True,
    smooth: float = 1.0,
    class_weights: Sequence[float] | None = None,
) -> float:
    """Return the mean multiclass Dice loss across a batch of flattened masks.

    Each mask is scored independently before averaging, so a large image
    cannot dominate the result merely because it contains more pixels.
    ``class_weights`` and background handling match :func:`multiclass_dice_loss`.
    """
    if isinstance(targets, (str, bytes)) or isinstance(probabilities, (str, bytes)):
        raise TypeError("targets and probabilities must be sequences of masks")
    target_rows, probability_rows = list(targets), list(probabilities)
    if not target_rows or not probability_rows:
        raise ValueError("targets and probabilities must not be empty")
    if len(target_rows) != len(probability_rows):
        raise ValueError("targets and probabilities must have the same batch size")
    losses = [
        multiclass_dice_loss(
            target, prediction, include_background=include_background,
            smooth=smooth, class_weights=class_weights,
        )
        for target, prediction in zip(target_rows, probability_rows)
    ]
    return sum(losses) / len(losses)


def dice_coefficient(
    targets: Sequence[float], probabilities: Sequence[float], *, smooth: float = 1.0
) -> float:
    """Return soft Dice overlap for binary masks or flattened probabilities."""
    labels = list(targets)
    scores = list(probabilities)
    if not labels or len(labels) != len(scores):
        raise ValueError("targets and probabilities must have the same non-zero length")
    if not math.isfinite(smooth) or smooth < 0:
        raise ValueError("smooth must be finite and non-negative")
    target_values = [_probability(value, "targets") for value in labels]
    probability_values = [_probability(value, "probabilities") for value in scores]
    intersection = sum(target * probability for target, probability in zip(target_values, probability_values))
    denominator = sum(target * target for target in target_values) + sum(value * value for value in probability_values)
    return (2.0 * intersection + smooth) / (denominator + smooth)


def tversky_index(
    targets: Sequence[float],
    probabilities: Sequence[float],
    *,
    alpha: float = 0.5,
    beta: float = 0.5,
    smooth: float = 1.0,
) -> float:
    """Return the soft Tversky index for binary segmentation masks.

    ``alpha`` weights false positives and ``beta`` weights false negatives,
    allowing minority-object segmentation to penalize missed foreground more.
    """
    labels = list(targets)
    scores = list(probabilities)
    if not labels or len(labels) != len(scores):
        raise ValueError("targets and probabilities must have the same non-zero length")
    for name, value in (("alpha", alpha), ("beta", beta), ("smooth", smooth)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if alpha + beta == 0:
        raise ValueError("alpha and beta cannot both be zero")
    target_values = [_probability(value, "targets") for value in labels]
    probability_values = [_probability(value, "probabilities") for value in scores]
    true_positive = sum(target * probability for target, probability in zip(target_values, probability_values))
    false_positive = sum((1.0 - target) * probability for target, probability in zip(target_values, probability_values))
    false_negative = sum(target * (1.0 - probability) for target, probability in zip(target_values, probability_values))
    return (true_positive + smooth) / (true_positive + alpha * false_positive + beta * false_negative + smooth)


def tversky_loss(
    targets: Sequence[float],
    probabilities: Sequence[float],
    *,
    alpha: float = 0.5,
    beta: float = 0.5,
    smooth: float = 1.0,
) -> float:
    """Return one minus :func:`tversky_index`."""
    return 1.0 - tversky_index(targets, probabilities, alpha=alpha, beta=beta, smooth=smooth)


def focal_tversky_loss(
    targets: Sequence[float],
    probabilities: Sequence[float],
    *,
    alpha: float = 0.5,
    beta: float = 0.5,
    gamma: float = 1.33,
    smooth: float = 1.0,
) -> float:
    """Return focal Tversky loss for imbalanced binary segmentation.

    Raising ``1 - Tversky`` to ``gamma`` focuses optimization on poorly
    predicted masks while ``alpha`` and ``beta`` control false-positive and
    false-negative penalties.
    """
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        raise TypeError("gamma must be a number")
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be positive and finite")
    return (1.0 - tversky_index(
        targets, probabilities, alpha=alpha, beta=beta, smooth=smooth
    )) ** float(gamma)


def focal_tversky_loss_batch(
    targets: Sequence[Sequence[float]],
    probabilities: Sequence[Sequence[float]],
    *,
    alpha: float = 0.5,
    beta: float = 0.5,
    gamma: float = 1.33,
    smooth: float = 1.0,
) -> float:
    """Return mean focal Tversky loss across a batch of flattened masks."""
    if isinstance(targets, (str, bytes)) or isinstance(probabilities, (str, bytes)):
        raise TypeError("targets and probabilities must be sequences of masks")
    target_rows, probability_rows = list(targets), list(probabilities)
    if not target_rows or not probability_rows:
        raise ValueError("targets and probabilities must not be empty")
    if len(target_rows) != len(probability_rows):
        raise ValueError("targets and probabilities must have the same batch size")
    losses = [focal_tversky_loss(
        target, prediction, alpha=alpha, beta=beta, gamma=gamma, smooth=smooth
    ) for target, prediction in zip(target_rows, probability_rows)]
    return sum(losses) / len(losses)


def lovasz_hinge_loss(targets: Sequence[int], logits: Sequence[float]) -> float:
    """Return the binary Lovasz Hinge surrogate for Jaccard/IoU.

    The piecewise-linear Lovasz extension sorts per-pixel hinge errors and
    weights them by the discrete Jaccard gradient. It accepts unconstrained
    logits, making it suitable for binary segmentation without a sigmoid.
    """
    labels = list(targets)
    scores = list(logits)
    if not labels or len(labels) != len(scores):
        raise ValueError("targets and logits must have the same non-zero length")
    if any(isinstance(label, bool) or label not in {0, 1} for label in labels):
        raise ValueError("targets must contain only zero or one")
    if any(isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) for score in scores):
        raise ValueError("logits must contain finite numbers")
    signed_errors = [1.0 - float(score) * (2.0 * label - 1.0) for label, score in zip(labels, scores)]
    ordered = sorted(range(len(labels)), key=lambda index: signed_errors[index], reverse=True)
    sorted_errors = [max(signed_errors[index], 0.0) for index in ordered]
    sorted_labels = [labels[index] for index in ordered]
    positives = sum(sorted_labels)
    intersection = positives
    union = positives
    previous = 0.0
    loss = 0.0
    for error, label in zip(sorted_errors, sorted_labels):
        intersection -= label
        union += 1 - label
        jaccard = 1.0 - intersection / union if union else 0.0
        loss += error * (jaccard - previous)
        previous = jaccard
    return loss


def multiclass_lovasz_softmax_loss(
    targets: Sequence[int],
    probabilities: Sequence[Sequence[float]],
    *,
    classes: Sequence[int] | None = None,
) -> float:
    """Return the multiclass Lovasz-Softmax surrogate for mean IoU.

    Each class's absolute probability error is sorted and weighted by the
    discrete Jaccard gradient. Classes absent from the target are skipped by
    default, while ``classes`` can provide an explicit class set for reports.
    """
    if isinstance(targets, (str, bytes)) or isinstance(probabilities, (str, bytes)):
        raise TypeError("targets and probabilities must be sequences")
    labels, rows = list(targets), [list(row) for row in probabilities]
    if not labels or len(labels) != len(rows):
        raise ValueError("targets and probabilities must have the same non-zero length")
    class_count = len(rows[0])
    if class_count < 2 or any(len(row) != class_count for row in rows):
        raise ValueError("probability rows must share at least two classes")
    for target, row in zip(labels, rows):
        if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < class_count:
            raise ValueError("targets must be valid class indices")
        values = [_probability(value, "probabilities") for value in row]
        if not math.isclose(sum(values), 1.0, abs_tol=1e-8):
            raise ValueError("each probability row must sum to one")
    if classes is None:
        active_classes = list(dict.fromkeys(labels))
    else:
        if isinstance(classes, (str, bytes)):
            raise TypeError("classes must be a sequence of class indices")
        active_classes = list(classes)
        if not active_classes:
            raise ValueError("classes must not be empty")
        if any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < class_count for value in active_classes):
            raise ValueError("classes must contain valid class indices")
        if len(set(active_classes)) != len(active_classes):
            raise ValueError("classes must not contain duplicates")
    losses = []
    for class_index in active_classes:
        truth = [1.0 if target == class_index else 0.0 for target in labels]
        errors = [abs(expected - row[class_index]) for expected, row in zip(truth, rows)]
        order = sorted(range(len(errors)), key=lambda index: errors[index], reverse=True)
        sorted_truth = [truth[index] for index in order]
        positives = sum(sorted_truth)
        intersection = positives
        union = positives
        previous = 0.0
        loss = 0.0
        for error, label in zip((errors[index] for index in order), sorted_truth):
            intersection -= label
            union += 1.0 - label
            gradient = 1.0 - intersection / union if union else 0.0
            loss += error * (gradient - previous)
            previous = gradient
        losses.append(loss)
    return sum(losses) / len(losses)


def soft_f1_loss(
    targets: Sequence[float],
    probabilities: Sequence[float],
    *,
    beta: float = 1.0,
    smooth: float = 1.0,
) -> float:
    """Return a differentiable loss based on the soft F-beta score."""
    labels, scores = list(targets), list(probabilities)
    if not labels or len(labels) != len(scores):
        raise ValueError("targets and probabilities must have the same non-zero length")
    if isinstance(beta, bool) or not isinstance(beta, (int, float)):
        raise TypeError("beta must be a number")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    if isinstance(smooth, bool) or not isinstance(smooth, (int, float)):
        raise TypeError("smooth must be a number")
    if not math.isfinite(smooth) or smooth < 0:
        raise ValueError("smooth must be finite and non-negative")
    target_values = [_probability(value, "targets") for value in labels]
    probability_values = [_probability(value, "probabilities") for value in scores]
    true_positive = sum(target * probability for target, probability in zip(target_values, probability_values))
    false_positive = sum((1.0 - target) * probability for target, probability in zip(target_values, probability_values))
    false_negative = sum(target * (1.0 - probability) for target, probability in zip(target_values, probability_values))
    beta_squared = float(beta) ** 2
    numerator = (1.0 + beta_squared) * true_positive + smooth
    denominator = numerator + beta_squared * false_negative + false_positive + smooth
    return 1.0 - numerator / denominator


def soft_f1_loss_batch(
    targets: Sequence[Sequence[float]],
    probabilities: Sequence[Sequence[float]],
    *,
    beta: float = 1.0,
    smooth: float = 1.0,
) -> float:
    """Return the mean soft F-beta loss across flattened binary masks."""
    if isinstance(targets, (str, bytes)) or isinstance(probabilities, (str, bytes)):
        raise TypeError("targets and probabilities must be sequences of masks")
    target_rows, probability_rows = list(targets), list(probabilities)
    if not target_rows or len(target_rows) != len(probability_rows):
        raise ValueError("targets and probabilities must be non-empty and have the same batch size")
    losses = [soft_f1_loss(target, prediction, beta=beta, smooth=smooth)
              for target, prediction in zip(target_rows, probability_rows)]
    return sum(losses) / len(losses)


def binary_dice_bce_loss(
    targets: Sequence[float],
    probabilities: Sequence[float],
    *,
    bce_weight: float = 0.5,
    smooth: float = 1.0,
    epsilon: float = 1e-15,
) -> float:
    """Return a weighted binary cross-entropy plus Dice segmentation loss."""
    labels, scores = list(targets), list(probabilities)
    if not labels or len(labels) != len(scores):
        raise ValueError("targets and probabilities must have the same non-zero length")
    if isinstance(bce_weight, bool) or not isinstance(bce_weight, (int, float)):
        raise TypeError("bce_weight must be a number")
    if not math.isfinite(bce_weight) or not 0 <= bce_weight <= 1:
        raise ValueError("bce_weight must be between zero and one")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError("epsilon must be a number")
    if not math.isfinite(epsilon) or not 0 < epsilon < 0.5:
        raise ValueError("epsilon must be between zero and one half")
    target_values = [_probability(value, "targets") for value in labels]
    probability_values = [_probability(value, "probabilities") for value in scores]
    clipped = [min(max(value, epsilon), 1.0 - epsilon) for value in probability_values]
    bce = -sum(target * math.log(probability) + (1.0 - target) * math.log(1.0 - probability)
               for target, probability in zip(target_values, clipped)) / len(labels)
    dice = dice_loss(target_values, probability_values, smooth=smooth)
    return float(bce_weight) * bce + (1.0 - float(bce_weight)) * dice


def binary_dice_bce_loss_batch(
    targets: Sequence[Sequence[float]],
    probabilities: Sequence[Sequence[float]],
    *,
    bce_weight: float = 0.5,
    smooth: float = 1.0,
    epsilon: float = 1e-15,
) -> float:
    """Return the mean binary Dice+BCE loss over flattened masks."""
    if isinstance(targets, (str, bytes)) or isinstance(probabilities, (str, bytes)):
        raise TypeError("targets and probabilities must be sequences of masks")
    target_rows, probability_rows = list(targets), list(probabilities)
    if not target_rows or len(target_rows) != len(probability_rows):
        raise ValueError("targets and probabilities must be non-empty and have the same batch size")
    losses = [binary_dice_bce_loss(target, prediction, bce_weight=bce_weight, smooth=smooth, epsilon=epsilon)
              for target, prediction in zip(target_rows, probability_rows)]
    return sum(losses) / len(losses)


def dice_loss(
    targets: Sequence[float], probabilities: Sequence[float], *, smooth: float = 1.0
) -> float:
    """Return one minus :func:`dice_coefficient`."""
    return 1.0 - dice_coefficient(targets, probabilities, smooth=smooth)


def dice_loss_batch(
    targets: Sequence[Sequence[float]],
    probabilities: Sequence[Sequence[float]],
    *,
    smooth: float = 1.0,
) -> float:
    """Return the mean binary Dice loss across a batch of flattened masks."""
    if isinstance(targets, (str, bytes)) or isinstance(probabilities, (str, bytes)):
        raise TypeError("targets and probabilities must be sequences of masks")
    target_rows, probability_rows = list(targets), list(probabilities)
    if not target_rows or not probability_rows:
        raise ValueError("targets and probabilities must not be empty")
    if len(target_rows) != len(probability_rows):
        raise ValueError("targets and probabilities must have the same batch size")
    losses = [
        dice_loss(target, prediction, smooth=smooth)
        for target, prediction in zip(target_rows, probability_rows)
    ]
    return sum(losses) / len(losses)


__all__ = [
    "binary_dice_bce_loss",
    "soft_f1_loss",
    "soft_f1_loss_batch",
    "binary_dice_bce_loss_batch",
    "binary_focal_loss",
    "balanced_softmax_loss",
    "balanced_softmax_loss_batch",
    "class_balanced_focal_loss",
    "class_balanced_focal_loss_batch",
    "binary_focal_loss_with_logits",
    "binary_focal_loss_with_logits_batch",
    "dice_coefficient",
    "multiclass_dice_loss",
    "multiclass_dice_loss_batch",
    "multiclass_lovasz_softmax_loss",
    "dice_loss",
    "dice_loss_batch",
    "focal_tversky_loss",
    "focal_tversky_loss_batch",
    "lovasz_hinge_loss",
    "multiclass_focal_loss",
    "multiclass_focal_loss_with_logits",
    "tversky_index",
    "tversky_loss",
]
