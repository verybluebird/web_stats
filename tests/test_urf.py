import numpy as np
import pytest
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score

from web_stats.plots import urf as urf_module


def three_blobs(per_blob=12, features=20, seed=0):
    rng = np.random.default_rng(seed)
    values = np.vstack(
        [rng.normal(centre, 1.0, size=(per_blob, features)) for centre in (-4, 0, 4)],
    )
    truth = np.repeat([0, 1, 2], per_blob)
    return values, truth


def test_proximity_is_symmetric_with_unit_diagonal():
    values, _ = three_blobs()
    proximity = urf_module.urf_proximity(values, n_trees=200, random_state=1)

    assert proximity.shape == (36, 36)
    np.testing.assert_allclose(proximity, proximity.T)
    np.testing.assert_allclose(np.diag(proximity), 1.0)
    assert proximity.min() >= 0 and proximity.max() <= 1


def test_clustering_recovers_well_separated_groups():
    values, truth = three_blobs()
    proximity = urf_module.urf_proximity(values, n_trees=300, random_state=1)
    distance = urf_module.proximity_to_distance(proximity)

    _, labels = urf_module.cluster_samples(distance, 3)

    assert adjusted_rand_score(truth, labels) == pytest.approx(1.0)


def test_proximity_is_reproducible_for_a_seed():
    values, _ = three_blobs()
    first = urf_module.urf_proximity(values, n_trees=100, random_state=7)
    second = urf_module.urf_proximity(values, n_trees=100, random_state=7)

    np.testing.assert_allclose(first, second)


def test_distance_is_zero_on_diagonal_and_symmetric():
    proximity = np.array([[1.0, 0.25, 0.0], [0.25, 1.0, 0.5], [0.0, 0.5, 1.0]])

    distance = urf_module.proximity_to_distance(proximity)

    np.testing.assert_allclose(np.diag(distance), 0.0)
    np.testing.assert_allclose(distance, distance.T)
    assert distance[0, 1] == pytest.approx(np.sqrt(0.75))
    assert distance[0, 2] == pytest.approx(1.0)


def test_structure_auc_is_near_chance_for_noise_and_high_for_structure():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(40, 20))
    structured, _ = three_blobs()

    assert urf_module.structure_auc(noise, n_trees=100, random_state=1) < 0.7
    assert urf_module.structure_auc(structured, n_trees=100, random_state=1) > 0.9


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (np.zeros((3, 5)), "at least four samples"),
        (np.zeros((6, 1)), "at least two measurements"),
        (np.array([[1.0, np.nan]] * 6), "finite"),
    ],
)
def test_proximity_rejects_unusable_tables(values, message):
    with pytest.raises(ValueError, match=message):
        urf_module.urf_proximity(values, n_trees=10)


def test_cluster_samples_rejects_unknown_linkage():
    with pytest.raises(ValueError, match="Unsupported linkage"):
        urf_module.cluster_samples(np.zeros((4, 4)), 2, method="ward")


def test_pcoa_reproduces_a_euclidean_distance_matrix():
    points = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [3.0, 4.0]])
    distance = np.linalg.norm(points[:, None] - points[None], axis=2)

    coordinates, shares = urf_module.pcoa(distance, n_axes=2)

    rebuilt = np.linalg.norm(coordinates[:, None] - coordinates[None], axis=2)
    np.testing.assert_allclose(rebuilt, distance, atol=1e-9)
    assert shares.sum() == pytest.approx(1.0)


def test_benjamini_hochberg_matches_known_values_and_keeps_nan():
    adjusted = urf_module.benjamini_hochberg([0.01, 0.04, 0.03, np.nan, 0.5])

    np.testing.assert_allclose(
        adjusted[[0, 1, 2, 4]],
        [0.04, 0.0533333, 0.0533333, 0.5],
        atol=1e-6,
    )
    assert np.isnan(adjusted[3])


def test_cluster_feature_tests_ranks_the_informative_measurement_first():
    values = np.column_stack(
        [
            np.r_[np.zeros(6), np.ones(6)] + np.linspace(0, 0.1, 12),
            np.tile([0.0, 1.0], 6),
        ],
    )
    labels = np.repeat([1, 2], 6)

    table = urf_module.cluster_feature_tests(values, labels, ["separating", "flat"])

    assert table.index[0] == "separating"
    assert table.loc["separating", "p-value"] < 0.01
    assert {"FDR", "median cluster 1", "median cluster 2"} <= set(table.columns)


def test_outlyingness_flags_the_isolated_sample():
    proximity = np.full((6, 6), 0.8)
    proximity[5, :] = 0.05
    proximity[:, 5] = 0.05
    np.fill_diagonal(proximity, 1.0)

    scores = urf_module.outlyingness(proximity)

    assert scores.argmax() == 5


def test_all_figures_build_for_a_small_dataset():
    values, truth = three_blobs(per_blob=8)
    names = [f"s{i}" for i in range(len(values))]
    groups = np.array([f"G{t}" for t in truth])
    proximity = urf_module.urf_proximity(values, n_trees=100, random_state=1)
    distance = urf_module.proximity_to_distance(proximity)
    tree, labels = urf_module.cluster_samples(distance, 3)
    coordinates, shares = urf_module.pcoa(distance)
    k_scores = urf_module.silhouette_by_k(distance, tree, range(2, 6))

    figures = [
        urf_module.plot_proximity_heatmap(proximity, tree, groups, labels, names),
        urf_module.plot_pcoa(coordinates, shares, groups, labels),
        urf_module.plot_silhouette(k_scores, np.zeros(len(labels)), labels),
        urf_module.plot_outlyingness(urf_module.outlyingness(proximity), names, groups),
        urf_module.plot_feature_heatmap(
            values[:, :5],
            list("abcde"),
            labels,
            names,
            tree,
        ),
        urf_module.plot_contingency(groups, labels),
    ]

    assert all(figure.axes for figure in figures)
    for figure in figures:
        plt.close(figure)
