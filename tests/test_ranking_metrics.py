import pytest

from deeplearn_utils import average_precision, best_f1_threshold, pairwise_hinge_ranking_loss, precision_recall_curve, roc_auc


SCORES = [0.9, 0.8, 0.4, 0.1]
LABELS = [1, 0, 1, 0]


def test_pairwise_hinge_ranking_loss_rewards_margin_separated_scores():
    assert pairwise_hinge_ranking_loss([2.0, 1.0, -1.0, -2.0], [1, 1, 0, 0]) == pytest.approx(0.0)
    assert pairwise_hinge_ranking_loss([0.5, 0.0, 0.25], [1, 0, 0], margin=1.0) == pytest.approx((0.5 + 0.75) / 2)


def test_pairwise_hinge_ranking_loss_validates_margin_and_labels():
    with pytest.raises(ValueError, match="positive"):
        pairwise_hinge_ranking_loss([1.0, 0.0], [1, 0], margin=0)
    with pytest.raises(TypeError, match="margin"):
        pairwise_hinge_ranking_loss([1.0, 0.0], [1, 0], margin=True)
    with pytest.raises(ValueError, match="both positive and negative"):
        pairwise_hinge_ranking_loss([1.0], [1])


def test_roc_auc_handles_ordering_and_ties():
    assert roc_auc([0.9, 0.8, 0.4, 0.1], [1, 0, 1, 0]) == pytest.approx(0.75)
    assert roc_auc([0.5, 0.5, 0.1, 0.1], [1, 0, 0, 1]) == pytest.approx(0.5)


def test_precision_recall_curve_returns_one_point_per_unique_score():
    precision, recall, thresholds = precision_recall_curve(SCORES, LABELS)
    assert len(precision) == len(recall) == len(thresholds) == 4
    assert recall[-1] == pytest.approx(1.0)
    assert all(0 <= value <= 1 for value in precision + recall)


def test_average_precision_rewards_better_ranking():
    good = average_precision([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    poor = average_precision([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])
    assert good > poor
    assert good == pytest.approx(1.0)


def test_best_f1_threshold_returns_optimal_operating_point():
    threshold, score = best_f1_threshold([0.9, 0.8, 0.3, 0.1], [1, 1, 0, 0])
    assert threshold == pytest.approx(0.8)
    assert score == pytest.approx(1.0)


def test_ranking_metrics_validate_binary_labels_and_class_balance():
    with pytest.raises(ValueError):
        roc_auc([0.1, 0.2], [1, 1])
    with pytest.raises(ValueError):
        average_precision([0.1], [2])
    with pytest.raises(ValueError):
        best_f1_threshold([], [])


def test_scores_must_be_finite_and_lengths_must_match():
    with pytest.raises(ValueError):
        roc_auc([0.1], [0, 1])
    with pytest.raises(ValueError):
        roc_auc([float("nan"), 0.2], [1, 0])


def test_pairwise_hinge_preserves_large_offset_and_averages_without_overflow():
    # Equal scores still pay the full unit margin, even at huge magnitudes.
    assert pairwise_hinge_ranking_loss([1e308, 1e308], [1, 0]) == 1.0
    # One pair difference overflows by itself, but the mean is representable.
    assert pairwise_hinge_ranking_loss([-1e308, -1e308, 1e308], [1, 0, 0]) == 1e308
    assert pairwise_hinge_ranking_loss([1e308, -1e308], [1, 0]) == 0.0


def test_best_f1_keeps_highest_maximizer_and_never_splits_equal_scores():
    # Highest and lowest thresholds both obtain 2/3 F1.
    assert best_f1_threshold([4.0, 3.0, 2.0, 1.0], [1, 0, 0, 1]) == (4.0, 2 / 3)
    # Predictions cannot distinguish observations with tied scores.
    assert best_f1_threshold([0.7, 0.7, 0.7], [1, 0, 1]) == (0.7, 0.8)


def test_sorted_ranking_algorithms_match_exact_exhaustive_oracles():
    from fractions import Fraction
    from random import Random

    rng = Random(22813)
    for _ in range(240):
        n = rng.randrange(2, 48)
        labels = [0, 1] + [rng.randrange(2) for _ in range(n - 2)]
        rng.shuffle(labels)
        scores = [rng.randrange(-56, 57) / 16 for _ in range(n)]
        margin = rng.randrange(1, 36) / 8
        pos = [Fraction(score) for score, label in zip(scores, labels) if label]
        neg = [Fraction(score) for score, label in zip(scores, labels) if not label]
        exact = sum(max(0, Fraction(margin) + q - p) for p in pos for q in neg)
        exact /= len(pos) * len(neg)
        assert pairwise_hinge_ranking_loss(scores, labels, margin=margin) == pytest.approx(float(exact), abs=1e-13)

        def score(threshold):
            marked = [label for value, label in zip(scores, labels) if value >= threshold]
            return Fraction(2 * sum(marked), len(marked) + sum(labels))

        expected_value, expected_threshold = max((score(x), x) for x in set(scores))
        returned_threshold, returned_value = best_f1_threshold(scores, labels)
        assert returned_threshold == expected_threshold
        assert returned_value == float(expected_value)
