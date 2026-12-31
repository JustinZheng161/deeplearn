import random

import pytest

from deeplearn_utils import (
    EarlyStopping,
    RunningAverage,
    batch_indices,
    iter_minibatches,
    gradient_reversal,
)


def test_gradient_reversal_flips_and_scales_gradients_without_mutation():
    gradients = [[1.0, -2.0], []]
    original = [row[:] for row in gradients]
    assert gradient_reversal(gradients, coefficient=0.5) == [[-0.5, 1.0], []]
    assert gradients == original


def test_gradient_reversal_validates_coefficient_and_values():
    with pytest.raises(ValueError, match="empty"):
        gradient_reversal([])
    with pytest.raises(ValueError, match="non-negative"):
        gradient_reversal([[1.0]], coefficient=-1)
    with pytest.raises(TypeError, match="numbers"):
        gradient_reversal([["bad"]])
    with pytest.raises(ValueError, match="finite"):
        gradient_reversal([[float("inf")]])


def test_stochastic_weight_average_tracks_snapshots_without_aliasing():
    from deeplearn_utils import StochasticWeightAverage

    average = StochasticWeightAverage()
    with pytest.raises(ValueError, match="empty"):
        average.value()
    first = [1.0, 3.0]
    assert average.update(first) == [1.0, 3.0]
    first[0] = 99.0
    assert average.update([3.0, 7.0]) == pytest.approx([2.0, 5.0])
    assert average.value() == pytest.approx([2.0, 5.0])
    assert average.count == 2


def test_stochastic_weight_average_validates_snapshots_and_resets():
    from deeplearn_utils import StochasticWeightAverage

    average = StochasticWeightAverage()
    for invalid in ([], [True], [float("nan")], "parameters"):
        with pytest.raises((TypeError, ValueError)):
            average.update(invalid)
    average.update([1.0, 2.0])
    with pytest.raises(ValueError, match="dimension"):
        average.update([1.0])
    average.reset()
    assert average.count == 0
    assert average.average == []


def test_batch_indices_cover_items_and_keep_final_short_batch():
    batches = list(batch_indices(7, 3))
    assert batches == [[0, 1, 2], [3, 4, 5], [6]]
    assert sorted(index for batch in batches for index in batch) == list(range(7))


def test_batch_indices_shuffle_is_reproducible_without_touching_global_rng():
    random.seed(9)
    before = random.random()
    first = list(batch_indices(10, 4, shuffle=True, seed=7))
    after = random.random()
    random.seed(9)
    assert before == random.random()
    assert after == random.random()
    assert first == list(batch_indices(10, 4, shuffle=True, seed=7))
    assert first != list(batch_indices(10, 4, shuffle=True, seed=8))


@pytest.mark.parametrize(
    ("size", "batch_size", "error"),
    [(True, 2, TypeError), (-1, 2, ValueError), (3, 0, ValueError), (3, 1.5, TypeError)],
)
def test_batch_indices_validates_sizes(size, batch_size, error):
    with pytest.raises(error):
        list(batch_indices(size, batch_size))


def test_iter_minibatches_keeps_features_and_targets_aligned():
    result = list(iter_minibatches(["a", "b", "c"], [1, 2, 3], 2))
    assert result == [(["a", "b"], [1, 2]), (["c"], [3])]


def test_iter_minibatches_shuffles_pairs_together():
    batches = list(iter_minibatches(list(range(6)), list("abcdef"), 2, shuffle=True, seed=4))
    assert sorted(zip(sum((x for x, _ in batches), []), sum((y for _, y in batches), []))) == list(
        zip(range(6), "abcdef")
    )


def test_iter_minibatches_rejects_mismatched_sequences():
    with pytest.raises(ValueError, match="same length"):
        list(iter_minibatches([1], [1, 2], 1))


def test_running_average_weights_batches_and_resets():
    average = RunningAverage()
    assert average.mean == 0.0
    average.update(2.0, weight=2)
    average.update(5.0, weight=1)
    assert average.mean == pytest.approx(3.0)
    average.reset()
    assert average.total == 0.0
    assert average.weight == 0


@pytest.mark.parametrize(
    ("value", "weight", "error"),
    [("loss", 1, TypeError), (1.0, 0, ValueError), (1.0, 1.5, TypeError)],
)
def test_running_average_validates_updates(value, weight, error):
    with pytest.raises(error):
        RunningAverage().update(value, weight=weight)


def test_early_stopping_min_mode_stops_after_patience_bad_epochs():
    stopping = EarlyStopping(patience=2, mode="min")
    assert stopping.update(1.0) is False
    assert stopping.update(1.1) is False
    assert stopping.update(1.2) is True
    assert stopping.state().stopped is True
    stopping.reset()
    assert stopping.state().best is None


def test_early_stopping_max_mode_and_min_delta():
    stopping = EarlyStopping(patience=2, mode="max", min_delta=0.1)
    assert stopping.update(0.5) is False
    assert stopping.update(0.55) is False
    assert stopping.update(0.7) is False
    assert stopping.state().best == 0.7


@pytest.mark.parametrize(
    "kwargs",
    [{"patience": 0}, {"mode": "sideways"}, {"min_delta": -1}, {"patience": True}],
)
def test_early_stopping_validates_configuration(kwargs):
    with pytest.raises((TypeError, ValueError)):
        EarlyStopping(**kwargs)


def test_centralize_gradients_removes_each_row_mean_without_mutation():
    from deeplearn_utils import centralize_gradients

    gradients = [[1.0, 2.0, 3.0], [], [-2.0, 2.0]]
    result = centralize_gradients(gradients)
    assert result[0] == pytest.approx([-1.0, 0.0, 1.0])
    assert result[1] == []
    assert result[2] == pytest.approx([-2.0, 2.0])
    assert gradients == [[1.0, 2.0, 3.0], [], [-2.0, 2.0]]
    assert sum(result[0]) == pytest.approx(0.0)


def test_centralize_gradients_validates_input():
    from deeplearn_utils import centralize_gradients

    with pytest.raises(ValueError):
        centralize_gradients([])
    with pytest.raises(TypeError):
        centralize_gradients([[1.0, "bad"]])
    with pytest.raises(ValueError):
        centralize_gradients([[float("nan")]])


def test_clip_by_global_norm_scales_all_gradients_uniformly():
    from deeplearn_utils import clip_by_global_norm

    clipped, original_norm = clip_by_global_norm([[3.0, 4.0], [0.0]], max_norm=2.0)
    assert original_norm == pytest.approx(5.0)
    assert clipped[0] == pytest.approx([1.2, 1.6])
    assert clipped[1] == [0.0]


def test_clip_by_global_norm_copies_gradients_below_limit():
    from deeplearn_utils import clip_by_global_norm

    clipped, original_norm = clip_by_global_norm([[0.3], []], max_norm=2.0)
    assert clipped == [[0.3], []]
    assert original_norm == pytest.approx(0.3)


@pytest.mark.parametrize("max_norm", [0, -1, True, "1"])
def test_clip_by_global_norm_validates_limit(max_norm):
    from deeplearn_utils import clip_by_global_norm

    with pytest.raises((TypeError, ValueError)):
        clip_by_global_norm([[1.0]], max_norm)


def test_clip_by_value_clamps_outliers_and_reports_changes():
    from deeplearn_utils import clip_by_value

    gradients = [[-3.0, -0.5, 2.0], []]
    clipped, changed = clip_by_value(gradients, minimum=-1.0, maximum=1.0)
    assert clipped == [[-1.0, -0.5, 1.0], []]
    assert changed == 2
    assert gradients == [[-3.0, -0.5, 2.0], []]


def test_clip_by_value_copies_values_inside_bounds():
    from deeplearn_utils import clip_by_value

    clipped, changed = clip_by_value([[0.2], []], minimum=-1.0, maximum=1.0)
    assert clipped == [[0.2], []]
    assert changed == 0


@pytest.mark.parametrize(
    ("minimum", "maximum", "error"),
    [(1.0, -1.0, ValueError), (float("nan"), 1.0, ValueError), (0.0, True, TypeError)],
)
def test_clip_by_value_validates_bounds(minimum, maximum, error):
    from deeplearn_utils import clip_by_value

    with pytest.raises(error):
        clip_by_value([[1.0]], minimum, maximum)


def test_gradient_accumulator_returns_sample_weighted_mean_and_resets():
    from deeplearn_utils import GradientAccumulator

    accumulator = GradientAccumulator()
    accumulator.add([1.0, 3.0], weight=2)
    accumulator.add([5.0, 1.0], weight=1)
    assert accumulator.value() == pytest.approx([7 / 3, 7 / 3])
    assert accumulator.weight == 3
    accumulator.reset()
    assert accumulator.weight == 0
    with pytest.raises(ValueError, match="empty"):
        accumulator.value()


def test_gradient_accumulator_rejects_shape_and_parameter_changes():
    from deeplearn_utils import GradientAccumulator

    accumulator = GradientAccumulator()
    with pytest.raises(ValueError, match="empty"):
        accumulator.add([])
    with pytest.raises((TypeError, ValueError)):
        accumulator.add([1.0], weight=0)
    with pytest.raises(TypeError):
        accumulator.add([1.0], weight=True)
    accumulator.add([1.0, 2.0])
    with pytest.raises(ValueError, match="dimension"):
        accumulator.add([1.0])
    with pytest.raises(TypeError):
        accumulator.add([1.0, "bad"])


def test_parameter_ema_smooths_updates_and_preserves_previous_state():
    from deeplearn_utils import ParameterEMA

    average = ParameterEMA(decay=0.5)
    assert average.update([0.0, 2.0]) == [0.0, 2.0]
    assert average.update([2.0, 4.0]) == pytest.approx([1.0, 3.0])
    assert average.shadow == pytest.approx([1.0, 3.0])


def test_parameter_ema_reset_and_dimension_validation():
    from deeplearn_utils import ParameterEMA

    average = ParameterEMA()
    average.update([1.0])
    with pytest.raises(ValueError, match="dimension"):
        average.update([1.0, 2.0])
    average.reset()
    assert average.shadow == []


@pytest.mark.parametrize("decay", [-1, 1, True, "0.9"])
def test_parameter_ema_validates_decay(decay):
    from deeplearn_utils import ParameterEMA

    with pytest.raises((TypeError, ValueError)):
        ParameterEMA(decay=decay)
