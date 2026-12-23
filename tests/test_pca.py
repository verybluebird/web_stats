import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from web_stats.plots import pca as pca_module


def test_confidence_ellipse_follows_covariance_axes():
    fig, ax = plt.subplots()
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    y = 2 * x + 3

    ellipse = pca_module.confidence_ellipse(x, y, ax, n_std=2)

    assert ellipse.center == pytest.approx((0.0, 3.0))
    assert max(ellipse.width, ellipse.height) == pytest.approx(
        4 * np.sqrt(np.linalg.eigvalsh(np.cov(x, y)).max()),
    )
    assert np.abs(np.cos(np.deg2rad(ellipse.angle))) == pytest.approx(1 / np.sqrt(5))
    plt.close(fig)


def test_pca_scores_match_known_two_dimensional_geometry():
    # Each feature has mean 1 or 0.5 and population SD 1 or 0.5.
    # The standardized points are the four corners of a unit square.
    df = pd.DataFrame(
        {
            "Group": ["A", "A", "B", "B"],
            "first": [0.0, 2.0, 0.0, 2.0],
            "second": [0.0, 0.0, 1.0, 1.0],
        },
        index=[10, 12, 20, 22],
    )
    expected_standardized = np.array(
        [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]],
    )

    scores, explained = pca_module.pca_scores(df, ["first", "second"])
    coordinates = scores.iloc[:, :2].to_numpy()

    # PCA may flip or rotate axes when eigenvalues are equal; the geometry is fixed.
    np.testing.assert_allclose(
        coordinates @ coordinates.T,
        expected_standardized @ expected_standardized.T,
        atol=1e-12,
    )
    np.testing.assert_allclose(coordinates.mean(axis=0), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(explained, [0.5, 0.5], atol=1e-12)
    assert scores.index.tolist() == [10, 12, 20, 22]
    assert scores["Group"].tolist() == ["A", "A", "B", "B"]


@pytest.mark.parametrize("group_count", [1, 2, 3])
def test_pca_scores_keep_selected_groups_and_sample_rows(group_count):
    groups = [f"G{i}" for i in range(group_count) for _ in range(3)]
    count = len(groups)
    df = pd.DataFrame(
        {
            "Group": groups,
            "first": range(count),
            "second": [i * i for i in range(count)],
        },
        index=range(10, 10 + count),
    )

    scores, explained = pca_module.pca_scores(df, ["first", "second"])

    assert scores.index.tolist() == df.index.tolist()
    assert scores["Group"].tolist() == groups
    assert scores.iloc[:, :2].notna().all().all()
    assert len(explained) == 2


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"Group": ["A"], "first": [1], "second": [2]}, "two samples"),
        ({"Group": ["A", "A"], "first": [1, 2]}, "two measurements"),
        ({"Group": ["A", "A"], "first": [1, None], "second": [2, 3]}, "finite"),
        ({"Group": ["A", "A"], "first": [1, 1], "second": [2, 2]}, "varying"),
    ],
)
def test_pca_reports_insufficient_input(data, message):
    df = pd.DataFrame(data)
    features = [column for column in df if column != "Group"]
    with pytest.raises(ValueError, match=message):
        pca_module.pca_scores(df, features)


def test_single_group_can_draw_pca(tmp_path, monkeypatch):
    class State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    state = State()
    monkeypatch.setattr(pca_module.st, "session_state", state)
    monkeypatch.setattr(
        pca_module.st,
        "multiselect",
        lambda label, options, **kwargs: list(options),
    )
    monkeypatch.setattr(pca_module.st, "button", lambda label: label == "Draw PCA")
    monkeypatch.setattr(pca_module.st, "pyplot", lambda figure: None)
    monkeypatch.setattr(pca_module, "picture_path", lambda stem: tmp_path / "pca.svg")
    df = pd.DataFrame(
        {"Group": ["A"] * 4, "first": [1, 2, 3, 4], "second": [2, 4, 3, 9]},
    )

    pca_module.draw_pca(df, ["first", "second"])

    assert (tmp_path / "pca.svg").exists()
