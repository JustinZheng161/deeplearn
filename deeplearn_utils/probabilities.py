"""Numerically stable probability transforms for model outputs."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def _values(values: Sequence[float], name: str = "values") -> list[float]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a numeric sequence")
    try:
        result = list(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be a numeric sequence") from exc
    if not result:
        raise ValueError(f"{name} must not be empty")
    for value in result:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must contain numbers")
        if not math.isfinite(value):
            raise ValueError(f"{name} must contain finite values")
    return [float(value) for value in result]


def sigmoid(value: float) -> float:
    """Return a numerically stable logistic sigmoid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("value must be a number")
    if not math.isfinite(value):
        raise ValueError("value must be finite")
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def sparsemax(logits: Sequence[float]) -> list[float]:
    """Map logits to a sparse probability distribution.

    Sparsemax is the Euclidean projection of logits onto the probability
    simplex, so low-scoring classes receive exact zero probability.
    """
    values = _values(logits, "logits")
    ordered = sorted(values, reverse=True)
    cumulative = 0.0
    support = 0
    for index, value in enumerate(ordered, start=1):
        cumulative += value
        if 1.0 + index * value > cumulative:
            support = index
    if support == 0:
        raise ValueError("logits do not define a sparsemax support")
    threshold = (sum(ordered[:support]) - 1.0) / support
    return [max(value - threshold, 0.0) for value in values]


def gumbel_softmax(
    logits: Sequence[float],
    *,
    temperature: float = 1.0,
    hard: bool = False,
    seed: int | None = None,
) -> list[float]:
    """Sample a differentiable Gumbel-Softmax-style distribution.

    Gumbel noise makes categorical choices sampleable while temperature
    controls softness. ``hard=True`` returns a one-hot sample, and a local
    seeded RNG makes experiments reproducible without changing global state.
    """
    values = _values(logits, "logits")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature must be a positive number")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a positive number")
    if not isinstance(hard, bool):
        raise TypeError("hard must be a boolean")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")
    rng = random.Random(seed)
    noisy = []
    for value in values:
        uniform = max(min(rng.random(), 1.0 - 1e-15), 1e-15)
        noisy.append((value - math.log(-math.log(uniform))) / float(temperature))
    probabilities = softmax(noisy)
    if not hard:
        return probabilities
    winner = max(range(len(probabilities)), key=probabilities.__getitem__)
    return [1.0 if index == winner else 0.0 for index in range(len(probabilities))]


def gumbel_softmax_batch(
    logits: Sequence[Sequence[float]],
    *,
    temperature: float = 1.0,
    hard: bool = False,
    seed: int | None = None,
) -> list[list[float]]:
    """Apply :func:`gumbel_softmax` independently to each logits row."""
    if isinstance(logits, (str, bytes)):
        raise TypeError("logits must be a sequence of rows")
    rows = list(logits)
    if not rows:
        raise ValueError("logits must not be empty")
    if seed is None:
        seeds = [None] * len(rows)
    else:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer or None")
        rng = random.Random(seed)
        seeds = [rng.randrange(2**63) for _ in rows]
    return [gumbel_softmax(row, temperature=temperature, hard=hard, seed=row_seed)
            for row, row_seed in zip(rows, seeds)]


def softmax(logits: Sequence[float]) -> list[float]:
    """Convert logits to a probability vector using max-shift stabilization."""
    values = _values(logits, "logits")
    maximum = max(values)
    exponentials = [math.exp(value - maximum) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def log_softmax(logits: Sequence[float]) -> list[float]:
    """Return log probabilities using the log-sum-exp trick."""
    values = _values(logits, "logits")
    maximum = max(values)
    log_total = maximum + math.log(sum(math.exp(value - maximum) for value in values))
    return [value - log_total for value in values]


def softmax_batch(logits: Sequence[Sequence[float]]) -> list[list[float]]:
    """Apply :func:`softmax` independently to each batch row."""
    if isinstance(logits, (str, bytes)):
        raise TypeError("logits must be a sequence of rows")
    try:
        rows = list(logits)
    except TypeError as exc:
        raise TypeError("logits must be a sequence of rows") from exc
    if not rows:
        raise ValueError("logits must not be empty")
    return [softmax(row) for row in rows]


def categorical_entropy(probabilities: Sequence[float], *, base: float = math.e) -> float:
    """Return Shannon entropy, optionally measured in bits with ``base=2``."""
    values = _values(probabilities, "probabilities")
    if isinstance(base, bool) or not isinstance(base, (int, float)):
        raise TypeError("base must be a number")
    if not math.isfinite(base) or base <= 0 or base == 1:
        raise ValueError("base must be positive and different from one")
    if any(value < 0 for value in values):
        raise ValueError("probabilities must be non-negative")
    total = sum(values)
    if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("probabilities must sum to one")
    return -sum(value * math.log(value, base) for value in values if value > 0)


def binary_cross_entropy(target: float, probability: float, *, epsilon: float = 1e-15) -> float:
    """Return clipped binary cross-entropy for one target/probability pair."""
    for name, value in (("target", target), ("probability", probability)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if target < 0 or target > 1:
        raise ValueError("target must be between zero and one")
    if probability < 0 or probability > 1:
        raise ValueError("probability must be between zero and one")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError("epsilon must be a number")
    if not 0 < epsilon < 0.5:
        raise ValueError("epsilon must be between zero and one half")
    clipped = min(max(float(probability), epsilon), 1.0 - epsilon)
    return -(float(target) * math.log(clipped) + (1.0 - float(target)) * math.log(1.0 - clipped))


def binary_cross_entropy_with_logits(target: int, logit: float) -> float:
    """Return stable binary cross-entropy directly from one raw logit."""
    if isinstance(target, bool) or target not in {0, 1}:
        raise ValueError("target must be zero or one")
    if isinstance(logit, bool) or not isinstance(logit, (int, float)):
        raise TypeError("logit must be a number")
    if not math.isfinite(logit):
        raise ValueError("logit must be finite")
    value = float(logit)
    return max(value, 0.0) - value * float(target) + math.log1p(math.exp(-abs(value)))


def binary_cross_entropy_with_logits_batch(
    targets: Sequence[int], logits: Sequence[float]
) -> float:
    """Return mean stable binary cross-entropy across raw logits."""
    if isinstance(targets, (str, bytes)) or isinstance(logits, (str, bytes)):
        raise TypeError("targets and logits must be sequences")
    labels, values = list(targets), list(logits)
    if not labels or len(labels) != len(values):
        raise ValueError("targets and logits must have the same non-zero length")
    losses = [binary_cross_entropy_with_logits(target, logit)
              for target, logit in zip(labels, values)]
    return sum(losses) / len(losses)


def brier_score(
    target: Sequence[float], probabilities: Sequence[float]
) -> float:
    """Return the multiclass Brier score for one probability distribution.

    The score is the sum of squared differences between target and predicted
    probabilities; lower values indicate better calibrated predictions.
    Soft targets are accepted for label smoothing and mixup workflows.
    """
    targets = _values(target, "target")
    predicted = _values(probabilities, "probabilities")
    if len(targets) != len(predicted):
        raise ValueError("target and probabilities must have the same length")
    if any(value < 0 for value in targets):
        raise ValueError("target values must be non-negative")
    if any(value < 0 or value > 1 for value in predicted):
        raise ValueError("probabilities must be between zero and one")
    if not math.isclose(sum(targets), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("target values must sum to one")
    if not math.isclose(sum(predicted), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("probabilities must sum to one")
    return sum((target_value - probability) ** 2
               for target_value, probability in zip(targets, predicted))


def brier_score_batch(
    targets: Sequence[Sequence[float]],
    probabilities: Sequence[Sequence[float]],
) -> float:
    """Return the mean multiclass Brier score across a batch."""
    if isinstance(targets, (str, bytes)) or isinstance(probabilities, (str, bytes)):
        raise TypeError("targets and probabilities must be sequences of rows")
    target_rows = list(targets)
    probability_rows = list(probabilities)
    if not target_rows or not probability_rows:
        raise ValueError("targets and probabilities must not be empty")
    if len(target_rows) != len(probability_rows):
        raise ValueError("targets and probabilities must have the same batch size")
    scores = [brier_score(target, prediction)
              for target, prediction in zip(target_rows, probability_rows)]
    return sum(scores) / len(scores)


def kl_divergence(
    target: Sequence[float], probabilities: Sequence[float], *, epsilon: float = 1e-15
) -> float:
    """Return ``KL(target || probabilities)`` for normalized distributions.

    ``target`` may be a soft teacher distribution, so zero target entries are
    omitted from the sum. Predicted probabilities are clipped only inside the
    logarithm to keep tiny numerical underflow finite.
    """
    targets = _values(target, "target")
    predicted = _values(probabilities, "probabilities")
    if len(targets) != len(predicted):
        raise ValueError("target and probabilities must have the same length")
    if any(value < 0 for value in targets):
        raise ValueError("target values must be non-negative")
    if any(value < 0 or value > 1 for value in predicted):
        raise ValueError("probabilities must be between zero and one")
    if not math.isclose(sum(targets), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("target values must sum to one")
    if not math.isclose(sum(predicted), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("probabilities must sum to one")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError("epsilon must be a number")
    if not 0 < epsilon < 0.5 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be finite and between zero and one half")
    return sum(
        target_value * math.log(target_value / max(probability, epsilon))
        for target_value, probability in zip(targets, predicted)
        if target_value > 0
    )


def jensen_shannon_divergence(
    first: Sequence[float], second: Sequence[float], *, epsilon: float = 1e-15
) -> float:
    """Return the symmetric, finite Jensen-Shannon divergence.

    The midpoint distribution makes this useful for comparing teacher and
    student predictions or averaging disagreement across ensemble members.
    Unlike one-way KL, swapping the two inputs leaves the result unchanged.
    """
    first_values = _values(first, "first")
    second_values = _values(second, "second")
    if len(first_values) != len(second_values):
        raise ValueError("first and second must have the same length")
    midpoint = [(left + right) / 2.0 for left, right in zip(first_values, second_values)]
    return 0.5 * (
        kl_divergence(first_values, midpoint, epsilon=epsilon)
        + kl_divergence(second_values, midpoint, epsilon=epsilon)
    )


def jensen_shannon_divergence_batch(
    first: Sequence[Sequence[float]],
    second: Sequence[Sequence[float]],
    *,
    epsilon: float = 1e-15,
) -> float:
    """Return the mean Jensen-Shannon divergence over paired distributions."""
    if isinstance(first, (str, bytes)) or isinstance(second, (str, bytes)):
        raise TypeError("first and second must be sequences of distributions")
    first_rows, second_rows = list(first), list(second)
    if not first_rows or len(first_rows) != len(second_rows):
        raise ValueError("first and second must have the same non-zero batch size")
    divergences = [
        jensen_shannon_divergence(left, right, epsilon=epsilon)
        for left, right in zip(first_rows, second_rows)
    ]
    return sum(divergences) / len(divergences)


def categorical_cross_entropy_with_logits(
    target: Sequence[float], logits: Sequence[float]
) -> float:
    """Return cross-entropy from logits without materializing softmax values.

    The target distribution may be soft. Log probabilities are computed with
    the log-sum-exp trick, so large-magnitude logits remain finite.
    """
    targets = _values(target, "target")
    log_probabilities = log_softmax(logits)
    if len(targets) != len(log_probabilities):
        raise ValueError("target and logits must have the same length")
    if any(value < 0 for value in targets):
        raise ValueError("target values must be non-negative")
    if not math.isclose(sum(targets), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("target values must sum to one")
    return -sum(target * log_probability for target, log_probability in zip(targets, log_probabilities) if target > 0)


def categorical_cross_entropy_with_logits_batch(
    targets: Sequence[Sequence[float]], logits: Sequence[Sequence[float]]
) -> float:
    """Return mean soft-target cross-entropy for a batch of logits."""
    if isinstance(targets, (str, bytes)) or isinstance(logits, (str, bytes)):
        raise TypeError("targets and logits must be sequences of rows")
    target_rows, logit_rows = list(targets), list(logits)
    if not target_rows or not logit_rows:
        raise ValueError("targets and logits must not be empty")
    if len(target_rows) != len(logit_rows):
        raise ValueError("targets and logits must have the same batch size")
    losses = [categorical_cross_entropy_with_logits(target, row)
              for target, row in zip(target_rows, logit_rows)]
    return sum(losses) / len(losses)


def label_smoothed_cross_entropy_with_logits(
    logits: Sequence[float], target: int, *, smoothing: float = 0.1
) -> float:
    """Return stable cross-entropy with uniform label smoothing.

    The target class receives ``1 - smoothing`` and the remaining classes share
    the smoothing mass. Computing from log-softmax avoids a separate probability
    conversion and remains finite for extreme logits.
    """
    values = _values(logits, "logits")
    if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < len(values):
        raise ValueError("target must be a valid class index")
    if isinstance(smoothing, bool) or not isinstance(smoothing, (int, float)):
        raise TypeError("smoothing must be a number")
    if not math.isfinite(smoothing) or not 0 <= smoothing < 1:
        raise ValueError("smoothing must be between zero and one")
    log_probabilities = log_softmax(values)
    class_count = len(values)
    off_value = float(smoothing) / (class_count - 1) if class_count > 1 else 0.0
    on_value = 1.0 - float(smoothing)
    return -sum(
        (on_value if index == target else off_value) * log_probability
        for index, log_probability in enumerate(log_probabilities)
    )


def label_smoothed_cross_entropy_with_logits_batch(
    logits: Sequence[Sequence[float]], targets: Sequence[int], *, smoothing: float = 0.1
) -> float:
    """Return mean label-smoothed cross-entropy across a logits batch."""
    if isinstance(logits, (str, bytes)) or isinstance(targets, (str, bytes)):
        raise TypeError("logits and targets must be sequences")
    rows, labels = list(logits), list(targets)
    if not rows or not labels:
        raise ValueError("logits and targets must not be empty")
    if len(rows) != len(labels):
        raise ValueError("logits and targets must have the same batch size")
    losses = [label_smoothed_cross_entropy_with_logits(row, target, smoothing=smoothing)
              for row, target in zip(rows, labels)]
    return sum(losses) / len(losses)


def sparse_cross_entropy_with_logits(logits: Sequence[float], target: int) -> float:
    """Return stable cross-entropy for one integer target and raw logits."""
    values = _values(logits, "logits")
    if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < len(values):
        raise ValueError("target must be a valid class index")
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values)) - values[target]


def sparse_cross_entropy_with_logits_batch(
    logits: Sequence[Sequence[float]], targets: Sequence[int]
) -> float:
    """Return mean sparse-label cross-entropy for a batch of logits."""
    if isinstance(logits, (str, bytes)) or isinstance(targets, (str, bytes)):
        raise TypeError("logits and targets must be sequences")
    rows, labels = list(logits), list(targets)
    if not rows or not labels:
        raise ValueError("logits and targets must not be empty")
    if len(rows) != len(labels):
        raise ValueError("logits and targets must have the same batch size")
    losses = [sparse_cross_entropy_with_logits(row, target) for row, target in zip(rows, labels)]
    return sum(losses) / len(losses)


def categorical_cross_entropy(
    target: Sequence[float],
    probabilities: Sequence[float],
    *,
    epsilon: float = 1e-15,
) -> float:
    """Return cross-entropy for one normalized target distribution.

    Soft targets are supported, which makes the function compatible with
    label smoothing and mixup. Probabilities are clipped only for the
    logarithm, so small numerical underflow cannot produce infinite loss.
    """
    targets = _values(target, "target")
    predicted = _values(probabilities, "probabilities")
    if len(targets) != len(predicted):
        raise ValueError("target and probabilities must have the same length")
    if any(value < 0 for value in targets):
        raise ValueError("target values must be non-negative")
    if any(value < 0 or value > 1 for value in predicted):
        raise ValueError("probabilities must be between zero and one")
    if not math.isclose(sum(targets), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("target values must sum to one")
    if not math.isclose(sum(predicted), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("probabilities must sum to one")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError("epsilon must be a number")
    if not 0 < epsilon < 0.5:
        raise ValueError("epsilon must be between zero and one half")
    return -sum(target_value * math.log(max(probability, epsilon))
                for target_value, probability in zip(targets, predicted)
                if target_value > 0)


def categorical_cross_entropy_batch(
    targets: Sequence[Sequence[float]],
    probabilities: Sequence[Sequence[float]],
    *,
    epsilon: float = 1e-15,
) -> float:
    """Return the mean categorical cross-entropy across a batch."""
    if isinstance(targets, (str, bytes)) or isinstance(probabilities, (str, bytes)):
        raise TypeError("targets and probabilities must be sequences of rows")
    target_rows = list(targets)
    probability_rows = list(probabilities)
    if not target_rows or not probability_rows:
        raise ValueError("targets and probabilities must not be empty")
    if len(target_rows) != len(probability_rows):
        raise ValueError("targets and probabilities must have the same batch size")
    losses = [categorical_cross_entropy(target, prediction, epsilon=epsilon)
              for target, prediction in zip(target_rows, probability_rows)]
    return sum(losses) / len(losses)


__all__ = [
    "gumbel_softmax",
    "gumbel_softmax_batch",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "binary_cross_entropy_with_logits_batch",
    "brier_score",
    "brier_score_batch",
    "categorical_cross_entropy",
    "categorical_cross_entropy_with_logits_batch",
    "label_smoothed_cross_entropy_with_logits",
    "label_smoothed_cross_entropy_with_logits_batch",
    "categorical_cross_entropy_with_logits",
    "categorical_cross_entropy_batch",
    "categorical_entropy",
    "jensen_shannon_divergence",
    "jensen_shannon_divergence_batch",
    "kl_divergence",
    "log_softmax",
    "sigmoid",
    "softmax",
    "sparsemax",
    "softmax_batch",
    "sparse_cross_entropy_with_logits",
    "sparse_cross_entropy_with_logits_batch",
]
