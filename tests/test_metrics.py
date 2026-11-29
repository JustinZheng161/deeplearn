import math

import pytest

from deeplearn_utils import (
    accuracy,
    balanced_accuracy,
    confusion_matrix,
    cohen_kappa,
    macro_f1,
    matthews_correlation,
    mean_iou,
    precision_recall_f1,
    top_k_accuracy,
)


def test_accuracy_counts_exact_matches():
    assert accuracy([0, 1, 2, 1], [0, 2, 2, 1]) == pytest.approx(0.75)


def test_accuracy_rejects_empty_or_mismatched_inputs():
    with pytest.raises(ValueError, match="must not be empty"):
        accuracy([], [])
    with pytest.raises(ValueError, match="same length"):
        accuracy([1], [1, 1])


def test_confusion_matrix_discovers_first_seen_class_order():
    assert confusion_matrix(["cat", "dog", "cat"], ["dog", "dog", "cat"]) == [
        [1, 1],
        [0, 1],
    ]


def test_confusion_matrix_respects_explicit_labels():
    assert confusion_matrix([1, 0, 1], [0, 0, 1], labels=[0, 1]) == [[1, 0], [1, 1]]


def test_confusion_matrix_rejects_unknown_and_duplicate_labels():
    with pytest.raises(ValueError, match="do not include"):
        confusion_matrix([0, 1], [0, 1], labels=[0])
    with pytest.raises(ValueError, match="duplicates"):
        confusion_matrix([0], [0], labels=[0, 0])


def test_binary_precision_recall_f1_returns_support():
    result = precision_recall_f1([1, 1, 0, 0], [1, 0, 1, 0])
    assert result == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2.0}


def test_binary_metrics_are_zero_when_positive_class_is_absent():
    assert precision_recall_f1([0, 0], [0, 0], positive_label=1) == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "support": 0.0,
    }


def test_macro_f1_averages_all_observed_classes():
    assert macro_f1([0, 0, 1, 1], [0, 1, 1, 1]) == pytest.approx(11 / 15)


def test_cohen_kappa_is_one_for_perfect_predictions():
    labels = [0, 1, 2, 0, 1, 2]
    assert cohen_kappa(labels, labels) == pytest.approx(1.0)


def test_cohen_kappa_is_zero_for_chance_level_binary_agreement():
    assert cohen_kappa([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(0.0)


def test_cohen_kappa_weighted_modes_reward_nearby_ordinal_errors():
    actual = [0, 1, 2, 2]
    predicted = [1, 1, 1, 2]
    assert cohen_kappa(actual, predicted, weights="linear") > cohen_kappa(actual, predicted)
    assert cohen_kappa(actual, predicted, weights="quadratic") >= cohen_kappa(actual, predicted, weights="linear")


def test_cohen_kappa_validates_weight_mode_and_degenerate_inputs():
    with pytest.raises(ValueError, match="weights"):
        cohen_kappa([0, 1], [0, 1], weights="bad")
    assert cohen_kappa([1, 1], [1, 1]) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="same length"):
        cohen_kappa([0], [0, 1])


def test_matthews_correlation_is_one_for_perfect_predictions():
    assert matthews_correlation([0, 1, 0, 1], [0, 1, 0, 1]) == pytest.approx(1.0)


def test_matthews_correlation_handles_imbalanced_binary_predictions():
    assert matthews_correlation([1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]) == pytest.approx(12 / math.sqrt(240))


def test_matthews_correlation_supports_multiclass_confusion_counts():
    assert matthews_correlation([0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 0]) == pytest.approx(0.25)


def test_matthews_correlation_returns_zero_for_constant_predictions():
    assert matthews_correlation([0, 1, 1], [1, 1, 1]) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="same length"):
        matthews_correlation([0], [0, 1])


def test_mean_iou_averages_class_intersections_over_unions():
    assert mean_iou([0, 0, 1, 1], [0, 1, 1, 1]) == pytest.approx((1 / 2 + 2 / 3) / 2)


def test_mean_iou_supports_explicit_labels_and_missing_class():
    assert mean_iou([0, 0], [0, 1], labels=[0, 1, 2]) == pytest.approx((0.5 + 0.0 + 0.0) / 3)
    with pytest.raises(ValueError, match="duplicates"):
        mean_iou([0], [0], labels=[0, 0])
    with pytest.raises(ValueError, match="do not include"):
        mean_iou([0, 1], [0, 1], labels=[0])


def test_mean_iou_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="same length"):
        mean_iou([0], [0, 1])


def test_balanced_accuracy_weights_classes_equally():
    assert balanced_accuracy([0, 0, 0, 1], [0, 1, 0, 1]) == pytest.approx(5 / 6)


def test_top_k_accuracy_accepts_ties_deterministically():
    targets = [0, 1, 2]
    scores = [[0.5, 0.5, 0.1], [0.2, 0.2, 0.1], [0.1, 0.2, 0.3]]
    assert top_k_accuracy(targets, scores, k=1) == pytest.approx(2 / 3)
    assert top_k_accuracy(targets, scores, k=2) == 1.0


@pytest.mark.parametrize(
    ("k", "error"), [(0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)]
)
def test_top_k_accuracy_validates_k(k, error):
    with pytest.raises(error):
        top_k_accuracy([0], [[1.0]], k=k)


@pytest.mark.parametrize(
    "scores",
    [[], [[1.0], [0.5]], [[float("nan")]], [[1.0, 0.0], [1.0]]],
)
def test_top_k_accuracy_rejects_invalid_score_rows(scores):
    with pytest.raises(ValueError):
        top_k_accuracy([0], scores)


def test_top_k_accuracy_rejects_non_integer_or_out_of_range_targets():
    with pytest.raises(TypeError):
        top_k_accuracy(["0"], [[1.0]])
    with pytest.raises(ValueError):
        top_k_accuracy([2], [[1.0, 0.0]])
