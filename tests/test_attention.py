import pytest

from deeplearn_utils import alibi_bias, alibi_slopes, attention_pool, causal_attention_mask, multi_head_attention, scaled_dot_product_attention


def test_alibi_slopes_and_biases_are_ordered_and_causal():
    slopes = alibi_slopes(2)
    assert len(slopes) == 2
    assert slopes[0] > slopes[1] > 0
    biases = alibi_bias(2, 3, slopes=[1.0, 0.5])
    assert len(biases) == 2 and len(biases[0]) == 3 and len(biases[0][0]) == 3
    assert biases[0][2][2] == pytest.approx(0.0)
    assert biases[0][2][0] == pytest.approx(-2.0)
    assert biases[1][1][0] == pytest.approx(-0.5)


def test_alibi_bias_supports_cross_attention_and_validates_configuration():
    result = alibi_bias(1, 2, 4, slopes=[0.25])
    assert result == [[[-0.5, -0.25, 0.0, 0.0], [-0.75, -0.5, -0.25, 0.0]]]
    with pytest.raises(ValueError, match="match heads"):
        alibi_bias(2, 2, slopes=[1.0])
    with pytest.raises(ValueError, match="positive"):
        alibi_bias(0, 2)
    with pytest.raises(ValueError, match="positive and finite"):
        alibi_bias(1, 2, slopes=[0.0])


def test_attention_returns_normalized_weights_and_weighted_values():
    output, weights = scaled_dot_product_attention([[1, 0]], [[1, 0], [0, 1]], [[2, 0], [0, 4]], scale=1)
    assert sum(weights[0]) == pytest.approx(1.0)
    assert output[0] == pytest.approx([1.462117, 1.075766], abs=1e-5)


def test_attention_mask_blocks_keys_and_handles_fully_masked_rows():
    output, weights = scaled_dot_product_attention(
        [[1, 0], [1, 0]], [[1, 0], [0, 1]], [[2, 0], [0, 4]], mask=[[True, False], [False, False]], scale=1
    )
    assert weights[0] == pytest.approx([1.0, 0.0])
    assert output[0] == pytest.approx([2.0, 0.0])
    assert weights[1] == [0.0, 0.0]
    assert output[1] == [0.0, 0.0]


def test_multi_head_attention_concatenates_head_outputs_and_weights():
    queries = [[1, 0, 0, 1]]
    keys = [[1, 0, 0, 1], [0, 1, 1, 0]]
    values = [[2, 4, 10, 20], [6, 8, 30, 40]]
    output, weights = multi_head_attention(queries, keys, values, heads=2, mask=[[True, False]])
    assert output[0] == pytest.approx([2, 4, 10, 20])
    assert len(weights) == 2
    assert weights[0][0] == pytest.approx([1.0, 0.0])
    assert weights[1][0] == pytest.approx([1.0, 0.0])


def test_causal_mask_supports_equal_and_cross_attention_lengths():
    assert causal_attention_mask(3) == [[True, False, False], [True, True, False], [True, True, True]]
    assert causal_attention_mask(2, 4) == [[True, True, True, False], [True, True, True, True]]


def test_attention_pool_uses_first_query_output():
    pooled = attention_pool([[10, 0]], [[1, 0], [0, 1]], [[2, 0], [0, 4]])
    assert sum(pooled) == pytest.approx(2.0, abs=2e-3)


def test_attention_is_stable_for_large_scores():
    output, weights = scaled_dot_product_attention([[1000, 0]], [[1000, 0], [999, 0]], [[1, 2], [3, 4]])
    assert sum(weights[0]) == pytest.approx(1.0)
    assert all(value >= 0 for value in output[0])


@pytest.mark.parametrize("values", [[], [[1, 2], [3]], "abc"])
def test_attention_validates_matrices(values):
    with pytest.raises((TypeError, ValueError)):
        scaled_dot_product_attention(values, [[1, 2]], [[1, 2]])


def test_attention_validates_dimensions_and_mask():
    with pytest.raises(ValueError, match="same feature"):
        scaled_dot_product_attention([[1]], [[1, 2]], [[1, 2]])
    with pytest.raises(ValueError, match="mask"):
        scaled_dot_product_attention([[1, 0]], [[1, 0]], [[1, 0]], mask=[[True, False]])
    with pytest.raises(TypeError):
        scaled_dot_product_attention([[1, 0]], [[1, 0]], [[1, 0]], mask=[[1]])
    with pytest.raises(ValueError):
        multi_head_attention([[1, 0, 0]], [[1, 0, 0]], [[1, 0, 0]], heads=2)
    with pytest.raises(ValueError):
        multi_head_attention([[1, 0]], [[1, 0]], [[1, 0]], heads=0)


def test_causal_mask_validates_lengths_and_scale():
    with pytest.raises(ValueError):
        causal_attention_mask(0)
    with pytest.raises(ValueError):
        scaled_dot_product_attention([[1]], [[1]], [[1]], scale=0)
