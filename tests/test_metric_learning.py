import pytest

from deeplearn_utils import (
    barlow_twins_loss,
    batch_hard_triplet_loss,
    contrastive_loss,
    cosine_embedding_loss,
    info_nce_loss,
    pairwise_distance_matrix,
    prototypical_loss,
    triplet_margin_loss,
    vicreg_loss,
)


def test_barlow_twins_loss_rewards_aligned_nonredundant_views():
    first = [[1, 0], [0, 1], [-1, 0], [0, -1]]
    aligned = [[1, 0], [0, 1], [-1, 0], [0, -1]]
    redundant = [[1, 1], [0, 0], [-1, -1], [0, 0]]
    assert barlow_twins_loss(first, aligned) < 1e-9
    assert barlow_twins_loss(first, redundant) > barlow_twins_loss(first, aligned)


def test_barlow_twins_validates_batch_dimensions_and_hyperparameters():
    with pytest.raises(ValueError, match="at least two"):
        barlow_twins_loss([[1, 0]], [[1, 0]])
    with pytest.raises(ValueError, match="same embedding dimension"):
        barlow_twins_loss([[1, 0], [0, 1]], [[1], [0]])
    with pytest.raises(ValueError, match="non-negative"):
        barlow_twins_loss([[1, 0], [0, 1]], [[1, 0], [0, 1]], redundancy_weight=-1)
    with pytest.raises(ValueError, match="positive"):
        barlow_twins_loss([[1, 0], [0, 1]], [[1, 0], [0, 1]], epsilon=0)


def test_vicreg_separates_alignment_and_variance_collapse():
    views = [[1, 0], [0, 1], [-1, 0], [0, -1]]
    collapsed = [[2, 2], [2, 2], [2, 2], [2, 2]]
    assert vicreg_loss(views, views, variance_weight=0, covariance_weight=0) == pytest.approx(0.0)
    assert vicreg_loss(views, views) < vicreg_loss(collapsed, collapsed)
    assert vicreg_loss(
        views,
        [[1.1, 0], [0, 1], [-1, 0], [0, -1]],
        variance_weight=0,
        covariance_weight=0,
    ) > vicreg_loss(views, views, variance_weight=0, covariance_weight=0)


def test_vicreg_validates_batch_dimensions_and_hyperparameters():
    views = [[1, 0], [0, 1]]
    with pytest.raises(ValueError, match="at least two"):
        vicreg_loss([[1, 0]], [[1, 0]])
    with pytest.raises(ValueError, match="same embedding dimension"):
        vicreg_loss(views, [[1], [0]])
    with pytest.raises(ValueError, match="non-negative"):
        vicreg_loss(views, views, covariance_weight=-1)
    with pytest.raises(ValueError, match="positive"):
        vicreg_loss(views, views, variance_target=0)
    with pytest.raises(ValueError, match="positive"):
        vicreg_loss(views, views, epsilon=0)


def test_prototypical_loss_rewards_queries_near_their_class_prototypes():
    support = [[0, 0], [0.2, 0], [3, 3], [3.2, 3]]
    labels = ["left", "left", "right", "right"]
    queries = [[0.1, 0.1], [3.1, 3.0]]
    assert prototypical_loss(support, labels, queries, ["left", "right"]) < 0.1
    assert prototypical_loss(support, labels, queries, ["right", "left"]) > 1.0


def test_prototypical_loss_validates_episode_structure():
    with pytest.raises(ValueError, match="at least two"):
        prototypical_loss([[0, 0], [0.1, 0]], [0, 0], [[0, 0]], [0])
    with pytest.raises(ValueError, match="support set"):
        prototypical_loss([[0, 0], [1, 0]], [0, 1], [[0, 0]], [2])
    with pytest.raises(ValueError, match="same dimension"):
        prototypical_loss([[0, 0], [1, 0]], [0, 1], [[0]], [0])
    with pytest.raises(ValueError, match="same non-empty length"):
        prototypical_loss([[0, 0]], [], [[0, 0]], [0])


def test_pairwise_distance_matrix_is_symmetric():
    matrix = pairwise_distance_matrix([[0, 0], [3, 4], [0, 4]])
    assert matrix[0] == pytest.approx([0, 5, 4])
    assert matrix[1] == pytest.approx([5, 0, 3])
    assert matrix[2] == pytest.approx([4, 3, 0])


def test_contrastive_loss_rewards_similar_and_separated_pairs():
    similar = contrastive_loss([[0, 0]], [[0.1, 0]], [1])
    separated = contrastive_loss([[0, 0]], [[3, 0]], [0])
    violating = contrastive_loss([[0, 0]], [[0.2, 0]], [0])
    assert similar < 0.02
    assert separated == pytest.approx(0.0)
    assert violating > 0


def test_cosine_embedding_loss_handles_similar_and_dissimilar_pairs():
    similar = cosine_embedding_loss([[1, 0]], [[1, 0]], [1])
    separated = cosine_embedding_loss([[1, 0]], [[0, 1]], [-1], margin=0.2)
    violating = cosine_embedding_loss([[1, 0]], [[1, 0]], [-1], margin=0.2)
    assert similar == pytest.approx(0.0)
    assert separated == pytest.approx(0.0)
    assert violating == pytest.approx(0.8)


def test_triplet_margin_loss_is_zero_when_ordering_has_margin():
    good = triplet_margin_loss([[0, 0]], [[0.1, 0]], [[3, 0]], margin=1)
    bad = triplet_margin_loss([[0, 0]], [[3, 0]], [[0.1, 0]], margin=1)
    assert good == pytest.approx(0.0)
    assert bad > 0


def test_squared_distance_options_are_supported():
    assert pairwise_distance_matrix([[0, 0], [3, 4]], squared=True) == [[0.0, 25.0], [25.0, 0.0]]
    assert contrastive_loss([[0, 0]], [[0.5, 0]], [1], squared=True) == pytest.approx(0.25)


def test_batch_hard_triplet_loss_uses_valid_anchors():
    embeddings = [[0, 0], [0.1, 0], [3, 0], [3.1, 0]]
    labels = [0, 0, 1, 1]
    assert batch_hard_triplet_loss(embeddings, labels, margin=1) == pytest.approx(0.0)


def test_batch_hard_triplet_rejects_batches_without_positive_or_negative():
    with pytest.raises(ValueError, match="positive"):
        batch_hard_triplet_loss([[0, 0], [1, 0]], [0, 1])
    with pytest.raises(ValueError, match="positive"):
        batch_hard_triplet_loss([[0, 0], [0.1, 0]], [0, 0])


def test_metric_losses_validate_lengths_and_labels():
    with pytest.raises(ValueError, match="same length"):
        contrastive_loss([[0]], [[0]], [])
    with pytest.raises(ValueError):
        contrastive_loss([[0]], [[0]], [2])
    with pytest.raises(ValueError):
        triplet_margin_loss([[0]], [], [[1]])


@pytest.mark.parametrize("embeddings", [[], [[1, 2], [3]], "abc"])
def test_distance_matrix_validates_embeddings(embeddings):
    with pytest.raises((TypeError, ValueError)):
        pairwise_distance_matrix(embeddings)


def test_metric_losses_validate_margin_and_dimensions():
    with pytest.raises(ValueError):
        contrastive_loss([[0]], [[1]], [1], margin=0)
    with pytest.raises(ValueError, match="dimension"):
        triplet_margin_loss([[0]], [[0, 1]], [[1]])
    with pytest.raises(ValueError):
        cosine_embedding_loss([[1, 0]], [[1, 0]], [0])
    with pytest.raises(ValueError):
        cosine_embedding_loss([[1, 0]], [[1, 0]], [1], margin=2)
    with pytest.raises(ValueError, match="zero vectors"):
        cosine_embedding_loss([[0, 0]], [[1, 0]], [1])


def test_supervised_contrastive_loss_is_finite_and_uses_same_class_positives():
    from deeplearn_utils import supervised_contrastive_loss

    loss = supervised_contrastive_loss([[1, 0], [0.9, 0.1], [-1, 0], [-0.9, 0.1]], [0, 0, 1, 1])
    assert loss >= 0.0
    mixed = supervised_contrastive_loss([[1, 0], [0, 1], [-1, 0], [0, -1]], [0, 0, 1, 1])
    assert loss < mixed


@pytest.mark.parametrize("temperature", [0, -1, True, "0.1"])
def test_supervised_contrastive_validates_temperature(temperature):
    from deeplearn_utils import supervised_contrastive_loss

    with pytest.raises((TypeError, ValueError)):
        supervised_contrastive_loss([[1, 0], [0, 1]], [0, 1], temperature=temperature)


def test_supervised_contrastive_rejects_zero_vectors_and_singletons():
    from deeplearn_utils import supervised_contrastive_loss

    with pytest.raises(ValueError, match="zero vectors"):
        supervised_contrastive_loss([[0, 0], [1, 0]], [0, 0])
    with pytest.raises(ValueError, match="two samples"):
        supervised_contrastive_loss([[1, 0], [0, 1]], [0, 1])


def test_info_nce_rewards_aligned_pairs_and_supports_one_way_prediction():
    queries = [[1, 0], [0, 1]]
    aligned = [[1, 0], [0, 1]]
    swapped = [[0, 1], [1, 0]]
    assert info_nce_loss(queries, aligned) < info_nce_loss(queries, swapped)
    assert info_nce_loss(queries, aligned, symmetric=False) == pytest.approx(
        info_nce_loss(queries, aligned)
    )


def test_info_nce_validates_batch_temperature_and_zero_vectors():
    with pytest.raises(ValueError, match="at least two"):
        info_nce_loss([[1, 0]], [[1, 0]])
    with pytest.raises(ValueError, match="temperature"):
        info_nce_loss([[1, 0], [0, 1]], [[1, 0], [0, 1]], temperature=0)
    with pytest.raises(TypeError, match="boolean"):
        info_nce_loss([[1, 0], [0, 1]], [[1, 0], [0, 1]], symmetric=1)
    with pytest.raises(ValueError, match="zero vectors"):
        info_nce_loss([[0, 0], [0, 1]], [[1, 0], [0, 1]])
