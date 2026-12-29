import pytest

from deeplearn_utils import sinkhorn_normalize


def test_sinkhorn_normalize_balances_square_similarity_matrix():
    plan = sinkhorn_normalize([[4.0, 0.0], [0.0, 4.0]], iterations=100)
    assert sum(plan[0]) == pytest.approx(0.5, abs=1e-8)
    assert sum(plan[1]) == pytest.approx(0.5, abs=1e-8)
    assert sum(plan[row][0] for row in range(2)) == pytest.approx(0.5, abs=1e-8)
    assert plan[0][0] > plan[0][1]
    assert plan[1][1] > plan[1][0]


def test_sinkhorn_normalize_supports_rectangular_plans():
    plan = sinkhorn_normalize([[3.0, 1.0, 0.0], [0.0, 1.0, 3.0]], iterations=80)
    assert [sum(row) for row in plan] == pytest.approx([0.5, 0.5], abs=1e-8)
    assert [sum(plan[row][column] for row in range(2)) for column in range(3)] == pytest.approx(
        [1 / 3, 1 / 3, 1 / 3], abs=1e-8
    )


@pytest.mark.parametrize("kwargs", [{"temperature": 0}, {"iterations": 0}])
def test_sinkhorn_normalize_validates_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        sinkhorn_normalize([[1.0]], **kwargs)


def test_sinkhorn_normalize_validates_matrix_values():
    with pytest.raises(ValueError, match="rectangular"):
        sinkhorn_normalize([[1.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="finite"):
        sinkhorn_normalize([[float("inf")]])
