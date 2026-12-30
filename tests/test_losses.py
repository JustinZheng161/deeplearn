import math

import pytest

from deeplearn_utils import balanced_softmax_loss, balanced_softmax_loss_batch, binary_dice_bce_loss, binary_dice_bce_loss_batch, binary_focal_loss, class_balanced_focal_loss, class_balanced_focal_loss_batch, soft_f1_loss, soft_f1_loss_batch, binary_focal_loss_with_logits, binary_focal_loss_with_logits_batch, dice_coefficient, dice_loss, dice_loss_batch, focal_tversky_loss, focal_tversky_loss_batch, lovasz_hinge_loss, multiclass_dice_loss, multiclass_dice_loss_batch, multiclass_lovasz_softmax_loss, multiclass_focal_loss, multiclass_focal_loss_with_logits


def test_binary_focal_logits_matches_probability_form():
    labels = [1, 0]
    logits = [2.0, -2.0]
    probabilities = [1.0 / (1.0 + math.exp(-value)) for value in logits]
    assert binary_focal_loss_with_logits(labels, logits) == pytest.approx(
        binary_focal_loss(labels, probabilities)
    )
    assert binary_focal_loss_with_logits_batch(labels, logits) == pytest.approx(
        binary_focal_loss(labels, probabilities)
    )


def test_binary_focal_logits_is_stable_and_validates_parameters():
    assert math.isfinite(binary_focal_loss_with_logits([1, 0], [1000.0, -1000.0]))
    with pytest.raises(ValueError, match="finite"):
        binary_focal_loss_with_logits([1], [float("inf")])
    with pytest.raises(ValueError, match="gamma"):
        binary_focal_loss_with_logits([1], [0.0], gamma=-1)
    with pytest.raises(ValueError, match="alpha"):
        binary_focal_loss_with_logits([1], [0.0], alpha=2)


def test_binary_focal_loss_is_lower_for_confident_correct_predictions():
    confident = binary_focal_loss([1, 0], [0.99, 0.01])
    uncertain = binary_focal_loss([1, 0], [0.5, 0.5])
    assert confident < uncertain


def test_binary_focal_loss_supports_class_weighting():
    positive = binary_focal_loss([1], [0.8], alpha=0.75)
    negative = binary_focal_loss([0], [0.2], alpha=0.75)
    assert positive != negative


def test_multiclass_focal_loss_validates_normalized_rows():
    loss = multiclass_focal_loss([0, 1], [[0.9, 0.1], [0.2, 0.8]])
    assert loss > 0
    assert loss < multiclass_focal_loss([0, 1], [[0.5, 0.5], [0.5, 0.5]])


def test_multiclass_focal_logits_is_stable_and_matches_probability_form():
    logits = [[2.0, 0.0], [0.0, 2.0]]
    probabilities = [[0.8807970779, 0.1192029221], [0.1192029221, 0.8807970779]]
    expected = multiclass_focal_loss([0, 1], probabilities)
    assert multiclass_focal_loss_with_logits([0, 1], logits) == pytest.approx(expected)
    assert math.isfinite(multiclass_focal_loss_with_logits([0], [[1000.0, 0.0]]))


def test_balanced_softmax_is_stable_and_batch_matches_item_mean():
    counts = [100, 10, 1]
    rows = [[2.0, 1.0, 0.0], [0.0, 2.0, 1.0]]
    labels = [0, 2]
    expected = sum(balanced_softmax_loss(label, row, counts) for label, row in zip(labels, rows)) / 2
    assert balanced_softmax_loss_batch(labels, rows, counts) == pytest.approx(expected)
    assert math.isfinite(balanced_softmax_loss(2, [1000.0, 0.0, -1000.0], counts))
    assert balanced_softmax_loss(2, [0.0, 0.0, 0.0], counts) > balanced_softmax_loss(0, [0.0, 0.0, 0.0], counts)


def test_balanced_softmax_validates_classes_and_batch_lengths():
    with pytest.raises(ValueError, match="positive integers"):
        balanced_softmax_loss(0, [0.0, 0.0], [1, 0])
    with pytest.raises(ValueError, match="same non-zero length"):
        balanced_softmax_loss_batch([0], [[0.0, 0.0], [1.0, 0.0]], [1, 1])
    with pytest.raises(ValueError, match="valid class"):
        balanced_softmax_loss(2, [0.0, 0.0], [1, 1])


def test_class_balanced_focal_weights_rare_classes_and_matches_batch_mean():
    counts = [100, 10, 1]
    rows = [[0.0, 0.0, 0.0], [2.0, 1.0, 0.0]]
    labels = [0, 2]
    expected = sum(
        class_balanced_focal_loss(label, row, counts) for label, row in zip(labels, rows)
    ) / 2
    assert class_balanced_focal_loss_batch(labels, rows, counts) == pytest.approx(expected)
    assert class_balanced_focal_loss(2, rows[0], counts) > class_balanced_focal_loss(0, rows[0], counts)
    assert math.isfinite(class_balanced_focal_loss(2, [1000.0, 0.0, -1000.0], counts))


def test_class_balanced_focal_validates_counts_and_hyperparameters():
    with pytest.raises(ValueError, match="positive integers"):
        class_balanced_focal_loss(0, [0.0, 0.0], [1, 0])
    with pytest.raises(ValueError, match="interval"):
        class_balanced_focal_loss(0, [0.0, 0.0], [1, 1], beta=1)
    with pytest.raises(ValueError, match="gamma"):
        class_balanced_focal_loss(0, [0.0, 0.0], [1, 1], gamma=-1)
    with pytest.raises(ValueError, match="same non-zero length"):
        class_balanced_focal_loss_batch([0], [[0.0, 0.0], [1.0, 0.0]], [1, 1])


def test_soft_f1_loss_rewards_perfect_predictions_and_supports_beta():
    targets = [1, 0, 1, 0]
    probabilities = [1.0, 0.0, 1.0, 0.0]
    assert soft_f1_loss(targets, probabilities, smooth=0) == pytest.approx(0.0)
    assert soft_f1_loss(targets, [0.8, 0.2, 0.8, 0.2], beta=2.0) > 0.0
    assert soft_f1_loss_batch([targets, targets], [probabilities, probabilities], smooth=0) == pytest.approx(0.0)


def test_soft_f1_loss_validates_beta_smooth_and_batch_shapes():
    with pytest.raises(ValueError, match="positive"):
        soft_f1_loss([1], [0.5], beta=0)
    with pytest.raises(ValueError, match="non-negative"):
        soft_f1_loss([1], [0.5], smooth=-1)
    with pytest.raises(ValueError, match="same batch size"):
        soft_f1_loss_batch([[1]], [], beta=1.0)


def test_binary_dice_bce_loss_combines_pixel_and_overlap_terms():
    targets = [1, 0, 1, 0]
    probabilities = [0.9, 0.1, 0.6, 0.4]
    assert binary_dice_bce_loss(targets, probabilities, bce_weight=1.0) == pytest.approx(
        -sum(math.log(value) for value in [0.9, 0.9, 0.6, 0.6]) / 4
    )
    assert binary_dice_bce_loss([1, 0], [1.0, 0.0], smooth=0) == pytest.approx(0.0)
    assert binary_dice_bce_loss_batch([targets, targets], [probabilities, probabilities]) == pytest.approx(
        binary_dice_bce_loss(targets, probabilities)
    )


def test_binary_dice_bce_validates_weights_and_shapes():
    with pytest.raises(ValueError, match="between zero and one"):
        binary_dice_bce_loss([1], [0.5], bce_weight=2)
    with pytest.raises(ValueError, match="same non-zero length"):
        binary_dice_bce_loss([1], [])
    with pytest.raises(ValueError, match="same batch size"):
        binary_dice_bce_loss_batch([[1]], [], bce_weight=0.5)


def test_multiclass_lovasz_softmax_loss_is_zero_for_perfect_masks():
    targets = [0, 1, 2, 1]
    probabilities = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    assert multiclass_lovasz_softmax_loss(targets, probabilities) == pytest.approx(0.0)


def test_multiclass_lovasz_softmax_loss_penalizes_errors_and_supports_explicit_classes():
    targets = [0, 1, 1]
    probabilities = [[0.6, 0.4], [0.7, 0.3], [0.2, 0.8]]
    assert multiclass_lovasz_softmax_loss(targets, probabilities) > 0.0
    assert multiclass_lovasz_softmax_loss(targets, probabilities, classes=[1]) > 0.0
    with pytest.raises(ValueError, match="duplicates"):
        multiclass_lovasz_softmax_loss(targets, probabilities, classes=[0, 0])
    with pytest.raises(ValueError, match="sum to one"):
        multiclass_lovasz_softmax_loss([0], [[0.2, 0.2]])


def test_multiclass_dice_loss_handles_perfect_masks_and_background_selection():
    targets = [0, 1, 2, 1]
    probabilities = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    assert multiclass_dice_loss(targets, probabilities, smooth=0) == pytest.approx(0.0)
    assert multiclass_dice_loss([0, 1], [[1.0, 0.0], [0.8, 0.2]], include_background=False, smooth=0) == pytest.approx(1.0 - 0.4 / 1.04)


def test_multiclass_dice_loss_weights_rare_classes_and_validates_rows():
    targets = [0, 0, 1]
    probabilities = [[0.9, 0.1], [0.9, 0.1], [0.4, 0.6]]
    weighted = multiclass_dice_loss(targets, probabilities, class_weights=[0.1, 0.9])
    unweighted = multiclass_dice_loss(targets, probabilities)
    assert weighted > unweighted
    with pytest.raises(ValueError, match="sum to one"):
        multiclass_dice_loss([0], [[0.2, 0.2]])
    with pytest.raises(ValueError, match="class_weights"):
        multiclass_dice_loss([0], [[1.0, 0.0]], class_weights=[1.0])


def test_multiclass_dice_loss_batch_averages_per_mask():
    targets = [[0, 1], [0, 1, 1, 1]]
    probabilities = [
        [[1.0, 0.0], [0.0, 1.0]],
        [[1.0, 0.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
    ]
    expected = sum(
        multiclass_dice_loss(target, prediction)
        for target, prediction in zip(targets, probabilities)
    ) / 2
    assert multiclass_dice_loss_batch(targets, probabilities) == pytest.approx(expected)
    assert multiclass_dice_loss_batch(targets, probabilities, include_background=False) >= 0


def test_multiclass_dice_loss_batch_validates_batch_shape():
    with pytest.raises(ValueError, match="batch size"):
        multiclass_dice_loss_batch([[0]], [[[1.0, 0.0]], [[1.0, 0.0]]])
    with pytest.raises(TypeError, match="masks"):
        multiclass_dice_loss_batch("bad", [[[1.0, 0.0]]])


def test_dice_loss_batch_averages_independent_binary_masks():
    targets = [[1.0, 0.0], [1.0, 1.0]]
    predictions = [[1.0, 0.0], [0.5, 0.5]]
    expected = (dice_loss(targets[0], predictions[0]) + dice_loss(targets[1], predictions[1])) / 2
    assert dice_loss_batch(targets, predictions) == pytest.approx(expected)
    with pytest.raises(ValueError, match="batch size"):
        dice_loss_batch([[1.0]], [[1.0], [0.0]])


def test_focal_tversky_loss_focuses_on_poor_masks_and_has_batch_mean():
    targets = [1, 1, 0, 0]
    confident = [0.95, 0.9, 0.05, 0.1]
    uncertain = [0.6, 0.4, 0.4, 0.5]
    assert focal_tversky_loss(targets, confident) < focal_tversky_loss(targets, uncertain)
    expected = focal_tversky_loss(targets, confident, gamma=1.0)
    assert focal_tversky_loss_batch([targets, targets], [confident, confident], gamma=1.0) == pytest.approx(expected)
    assert focal_tversky_loss([1, 0], [1, 0], smooth=0) == pytest.approx(0.0)


def test_focal_tversky_validates_gamma_and_batch_alignment():
    with pytest.raises(ValueError):
        focal_tversky_loss([1], [0.5], gamma=0)
    with pytest.raises(TypeError):
        focal_tversky_loss([1], [0.5], gamma=True)
    with pytest.raises(ValueError, match="batch size"):
        focal_tversky_loss_batch([[1]], [[0.5], [0.2]])


def test_dice_coefficient_and_loss_are_complements():
    coefficient = dice_coefficient([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.2])
    assert 0 < coefficient <= 1
    assert dice_loss([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.2]) == pytest.approx(1 - coefficient)


def test_lovasz_hinge_rewards_iou_aligned_predictions():
    targets = [1, 1, 0, 0]
    confident = [3.0, 2.0, -2.0, -3.0]
    uncertain = [0.2, -0.1, 0.1, -0.2]
    assert lovasz_hinge_loss(targets, confident) == pytest.approx(0.0)
    assert lovasz_hinge_loss(targets, confident) < lovasz_hinge_loss(targets, uncertain)


def test_lovasz_hinge_validates_binary_targets_and_logits():
    with pytest.raises(ValueError, match="same non-zero"):
        lovasz_hinge_loss([], [])
    with pytest.raises(ValueError, match="zero or one"):
        lovasz_hinge_loss([2], [1.0])
    with pytest.raises(ValueError, match="finite"):
        lovasz_hinge_loss([1], [float("nan")])


def test_dice_handles_perfect_and_empty_masks_with_smoothing():
    assert dice_coefficient([1, 0], [1, 0], smooth=0) == pytest.approx(1.0)
    assert dice_coefficient([0, 0], [0, 0], smooth=1) == pytest.approx(1.0)


@pytest.mark.parametrize("gamma", [-1, float("nan"), True, "2"])
def test_binary_focal_validates_gamma(gamma):
    with pytest.raises((TypeError, ValueError)):
        binary_focal_loss([1], [0.5], gamma=gamma)


def test_binary_focal_validates_labels_and_probabilities():
    with pytest.raises(ValueError):
        binary_focal_loss([2], [0.5])
    with pytest.raises(ValueError):
        binary_focal_loss([1], [1.5])
    with pytest.raises(ValueError):
        binary_focal_loss([1], [])


def test_multiclass_focal_validates_shapes_and_probability_sums():
    with pytest.raises(ValueError):
        multiclass_focal_loss([0], [[0.2, 0.2]])
    with pytest.raises(ValueError):
        multiclass_focal_loss([2], [[0.5, 0.5]])
    with pytest.raises(ValueError):
        multiclass_focal_loss([0, 1], [[1.0, 0.0], [1.0]])
    with pytest.raises(ValueError):
        multiclass_focal_loss_with_logits([0], [[1.0, 2.0]], gamma=-1)
    with pytest.raises(ValueError):
        multiclass_focal_loss_with_logits([2], [[1.0, 2.0]])
    with pytest.raises(ValueError):
        multiclass_focal_loss_with_logits([0, 1], [[1.0, 2.0], [1.0]])


def test_dice_validates_values_and_shapes():
    with pytest.raises(ValueError):
        dice_coefficient([1], [0.5, 0.5])
    with pytest.raises(ValueError):
        dice_coefficient([2], [0.5])
    with pytest.raises(ValueError):
        dice_coefficient([1], [0.5], smooth=-1)


def test_focal_loss_is_finite_at_probability_boundaries():
    assert math.isfinite(binary_focal_loss([1, 0], [1.0, 0.0]))
    assert math.isfinite(multiclass_focal_loss([0], [[1.0, 0.0]]))


def test_tversky_index_weights_false_negatives_and_complements_loss():
    from deeplearn_utils import tversky_index, tversky_loss

    index = tversky_index([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], alpha=0.3, beta=0.7)
    assert 0.0 < index < 1.0
    assert tversky_loss([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], alpha=0.3, beta=0.7) == pytest.approx(1 - index)
    assert tversky_index([1, 0], [1, 0], smooth=0) == pytest.approx(1.0)


@pytest.mark.parametrize("alpha,beta", [(0, 0), (-1, 1), (1, -1), (True, 1)])
def test_tversky_validates_error_weights(alpha, beta):
    from deeplearn_utils import tversky_index

    with pytest.raises((TypeError, ValueError)):
        tversky_index([1], [0.5], alpha=alpha, beta=beta)
