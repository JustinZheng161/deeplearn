import pytest

from deeplearn_utils import dropblock1d, dropout, dropout_mask, feature_dropout, stochastic_depth, stochastic_depth_batch


def test_dropout_is_reproducible_and_uses_inverted_scaling():
    first = dropout([1, 2, 3, 4], rate=0.5, seed=7)
    second = dropout([1, 2, 3, 4], rate=0.5, seed=7)
    assert first == second
    assert all(value in {0.0, 2.0, 4.0, 6.0, 8.0} for value in first)


def test_dropout_is_identity_at_evaluation_and_zero_rate():
    values = [1, 2, 3]
    assert dropout(values, rate=0.5, seed=1, training=False) == [1.0, 2.0, 3.0]
    assert dropout(values, rate=0, seed=1) == [1.0, 2.0, 3.0]


def test_feature_dropout_shares_mask_across_rows():
    result = feature_dropout([[1, 2, 3], [4, 5, 6]], rate=0.5, seed=4)
    for column in range(3):
        assert (result[0][column] == 0) == (result[1][column] == 0)


def test_stochastic_depth_is_reproducible_and_preserves_shortcut():
    residual, shortcut = [2, 4], [1, 1]
    assert stochastic_depth(residual, shortcut, drop_rate=0.999, seed=1) == shortcut
    kept = stochastic_depth(residual, shortcut, drop_rate=0, seed=1)
    assert kept == [3.0, 5.0]
    assert stochastic_depth(residual, shortcut, drop_rate=0.5, seed=3) == stochastic_depth(residual, shortcut, drop_rate=0.5, seed=3)


def test_stochastic_depth_batch_is_reproducible_and_keeps_shape():
    residual = [[2.0, 4.0], [1.0, 3.0], [5.0, 7.0]]
    shortcut = [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
    first = stochastic_depth_batch(residual, shortcut, drop_rate=0.5, seed=3)
    assert first == stochastic_depth_batch(residual, shortcut, drop_rate=0.5, seed=3)
    assert len(first) == len(residual)
    assert all(len(row) == 2 for row in first)


def test_stochastic_depth_batch_evaluation_and_zero_rate_are_residual_sums():
    residual = [[2.0, 4.0], [1.0, 3.0]]
    shortcut = [[1.0, 1.0], [1.0, 1.0]]
    expected = [[3.0, 5.0], [2.0, 4.0]]
    assert stochastic_depth_batch(residual, shortcut, drop_rate=0.5, seed=3, training=False) == expected
    assert stochastic_depth_batch(residual, shortcut, drop_rate=0.0) == expected


def test_stochastic_depth_batch_validates_matrix_shapes_and_flags():
    with pytest.raises(ValueError):
        stochastic_depth_batch([[1.0]], [[1.0, 2.0]])
    with pytest.raises(TypeError):
        stochastic_depth_batch([[1.0]], [[1.0]], training=1)


def test_dropout_mask_is_reproducible():
    assert dropout_mask(5, rate=0.2, seed=9) == dropout_mask(5, rate=0.2, seed=9)
    assert len(dropout_mask(5, rate=0.2, seed=9)) == 5


def test_dropblock1d_is_reproducible_and_drops_contiguous_regions():
    values = [[1.0] * 12, [2.0] * 12]
    first = dropblock1d(values, block_size=3, drop_rate=0.7, seed=5)
    assert first == dropblock1d(values, block_size=3, drop_rate=0.7, seed=5)
    assert all(len(row) == 12 for row in first)
    for row in first:
        zero_positions = [index for index, value in enumerate(row) if value == 0]
        if zero_positions:
            assert any(all(index + offset in zero_positions for offset in range(3)) for index in zero_positions)


def test_dropblock1d_evaluation_and_zero_rate_are_identity_copies():
    values = [[1.0, 2.0, 3.0, 4.0]]
    assert dropblock1d(values, 2, drop_rate=0.5, seed=1, training=False) == values
    assert dropblock1d(values, 2, drop_rate=0, seed=1) == values


def test_dropblock1d_validates_block_shape_and_training_flag():
    with pytest.raises(ValueError, match="block_size"):
        dropblock1d([[1.0, 2.0]], block_size=3)
    with pytest.raises(TypeError, match="boolean"):
        dropblock1d([[1.0, 2.0]], block_size=1, training=1)


@pytest.mark.parametrize("rate", [-0.1, 1, True, "0.5"])
def test_dropout_validates_rate(rate):
    with pytest.raises((TypeError, ValueError)):
        dropout([1], rate=rate)


def test_dropout_validates_seeds_and_training_flag():
    with pytest.raises(TypeError):
        dropout([1], seed=True)
    with pytest.raises(TypeError):
        dropout([1], training=1)


def test_feature_dropout_validates_matrix_and_stochastic_dimensions():
    with pytest.raises(ValueError):
        feature_dropout([[1], [2, 3]])
    with pytest.raises(ValueError):
        stochastic_depth([1], [1, 2])
    with pytest.raises(ValueError):
        dropout_mask(0)
