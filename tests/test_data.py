import pytest

from deeplearn_utils import mixup_batch, stratified_kfold, stratified_split


def test_mixup_batch_is_reproducible_and_interpolates_rows():
    features = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]
    labels = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    first = mixup_batch(features, labels, alpha=0.5, seed=13)
    second = mixup_batch(features, labels, alpha=0.5, seed=13)
    assert first == second
    mixed_features, mixed_labels, permutation, coefficient = first
    assert sorted(permutation) == [0, 1, 2]
    assert 0.0 < coefficient < 1.0
    for row, partner, mixed in zip(features, permutation, mixed_features):
        assert mixed == pytest.approx([
            coefficient * left + (1.0 - coefficient) * right
            for left, right in zip(row, features[partner])
        ])
    assert all(0.0 <= value <= 1.0 for row in mixed_labels for value in row)


def test_mixup_batch_validates_shapes_values_and_alpha():
    with pytest.raises(ValueError, match="same non-zero batch size"):
        mixup_batch([[1.0]], [], seed=1)
    with pytest.raises(ValueError, match="same width"):
        mixup_batch([[1.0], [1.0, 2.0]], [[1.0], [0.0]])
    with pytest.raises(ValueError, match="positive number"):
        mixup_batch([[1.0]], [[1.0]], alpha=0)
    with pytest.raises(ValueError, match="finite"):
        mixup_batch([[float("nan")]], [[1.0]])
    with pytest.raises(TypeError, match="seed"):
        mixup_batch([[1.0]], [[1.0]], seed=True)


def test_stratified_split_preserves_each_class_in_both_sides():
    labels = [0] * 8 + [1] * 4
    train, validation = stratified_split(labels, validation_fraction=0.25, seed=7)

    assert set(train).isdisjoint(validation)
    assert sorted(train + validation) == list(range(len(labels)))
    assert [labels[index] for index in validation].count(0) == 2
    assert [labels[index] for index in validation].count(1) == 1


def test_stratified_split_is_reproducible_and_seeded():
    labels = ["cat", "cat", "dog", "dog", "bird", "bird"]

    first = stratified_split(labels, validation_fraction=0.5, seed=11)
    second = stratified_split(labels, validation_fraction=0.5, seed=11)
    third = stratified_split(labels, validation_fraction=0.5, seed=12)

    assert first == second
    assert first != third


def test_singleton_class_stays_in_training():
    train, validation = stratified_split([0, 0, 1], validation_fraction=0.5, seed=1)

    assert 2 in train
    assert 2 not in validation


@pytest.mark.parametrize(
    "fraction", [0, 1, -0.1, 1.1, True, "0.2"]
)
def test_stratified_split_validates_fraction(fraction):
    with pytest.raises((TypeError, ValueError)):
        stratified_split([0, 1], fraction)


def test_stratified_split_rejects_empty_and_unhashable_labels():
    with pytest.raises(ValueError, match="not be empty"):
        stratified_split([])
    with pytest.raises(TypeError, match="hashable"):
        stratified_split([[0], [1]])


def test_stratified_kfold_covers_samples_once_and_balances_classes():
    labels = [0] * 6 + [1] * 6
    folds = stratified_kfold(labels, 3, seed=5)
    validation_sets = [set(validation) for _, validation in folds]

    assert set.union(*validation_sets) == set(range(len(labels)))
    assert sum(len(current & other) for index, current in enumerate(validation_sets) for other in validation_sets[index + 1:]) == 0
    for _, validation in folds:
        fold_labels = [labels[index] for index in validation]
        assert fold_labels.count(0) == fold_labels.count(1) == 2


def test_stratified_kfold_is_reproducible_and_has_complete_train_sets():
    labels = ["a", "a", "b", "b", "c", "c"]
    first = stratified_kfold(labels, 3, seed=9)
    second = stratified_kfold(labels, 3, seed=9)

    assert first == second
    for train, validation in first:
        assert set(train).isdisjoint(validation)
        assert sorted(train + validation) == list(range(len(labels)))


@pytest.mark.parametrize("folds", [0, 1, 7, True, 1.5])
def test_stratified_kfold_validates_fold_count(folds):
    with pytest.raises((TypeError, ValueError)):
        stratified_kfold([0, 1, 2, 3], folds)


def test_class_balanced_weights_invert_frequency_and_normalize_mean():
    from deeplearn_utils import class_balanced_weights

    weights = class_balanced_weights([0, 0, 0, 1])
    assert weights[:3] == pytest.approx([2 / 3] * 3)
    assert weights[3] == pytest.approx(2.0)
    assert sum(weights) / len(weights) == pytest.approx(1.0)


def test_class_balanced_weights_supports_partial_correction():
    from deeplearn_utils import class_balanced_weights

    weights = class_balanced_weights([0, 0, 1], power=0)
    assert weights == pytest.approx([1.0, 1.0, 1.0])


@pytest.mark.parametrize("power", [-1, True, "1"])
def test_class_balanced_weights_validates_power(power):
    from deeplearn_utils import class_balanced_weights

    with pytest.raises((TypeError, ValueError)):
        class_balanced_weights([0, 1], power=power)


def test_weighted_sample_indices_is_reproducible_and_allows_replacement():
    from deeplearn_utils import weighted_sample_indices

    first = weighted_sample_indices([0.0, 1.0, 0.0], 5, seed=4)
    assert first == [1] * 5
    assert first == weighted_sample_indices([0.0, 1.0, 0.0], 5, seed=4)


def test_weighted_sample_indices_without_replacement_returns_unique_items():
    from deeplearn_utils import weighted_sample_indices

    result = weighted_sample_indices([1.0, 2.0, 3.0], 3, seed=9, replacement=False)
    assert sorted(result) == [0, 1, 2]


@pytest.mark.parametrize(
    ("weights", "count", "replacement"),
    [([], 1, True), ([0.0, 0.0], 1, True), ([1.0], 0, True), ([1.0], 2, False), ([1.0, 0.0], 2, False)],
)
def test_weighted_sample_indices_validates_sampling_requests(weights, count, replacement):
    from deeplearn_utils import weighted_sample_indices

    with pytest.raises(ValueError):
        weighted_sample_indices(weights, count, replacement=replacement)
