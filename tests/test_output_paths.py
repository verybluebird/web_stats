from contextlib import nullcontext

import pandas as pd
import pytest

from web_stats import paths
from web_stats.plots import box, venn
from web_stats.preprocessing import prepare_df


def test_generated_csv_goes_to_output_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        "web_stats.preprocessing.st.download_button",
        lambda *a, **k: None,
    )
    df = pd.DataFrame({"Sample": ["s1"], "Group": ["A"], "value": [2.0]})

    prepare_df(df, [])

    saved = tmp_path / "output" / "df_prepared.csv"
    assert saved.exists()
    assert pd.read_csv(saved, sep=";").columns.tolist() == df.columns.tolist()
    assert not (tmp_path / "df_prepared.csv").exists()


def test_download_keeps_uploaded_stem_and_adds_prepared_suffix(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    downloads = []
    monkeypatch.setattr(
        "web_stats.preprocessing.st.download_button",
        lambda *args, **kwargs: downloads.append(kwargs),
    )
    df = pd.DataFrame({"Sample": ["s1"], "Group": ["A"], "value": [2.0]})

    prepare_df(df, [], "Molecule Ratio Results_RP.csv")

    assert downloads[0]["file_name"] == "Molecule Ratio Results_RP_prepared.csv"
    assert (tmp_path / "output" / "Molecule Ratio Results_RP_prepared.csv").exists()


def test_preparation_report_is_shown_on_interface(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    shown = []
    monkeypatch.setattr(
        "web_stats.preprocessing.st.markdown",
        lambda text: shown.append(text),
    )
    monkeypatch.setattr(
        "web_stats.preprocessing.st.write",
        lambda text: shown.append(text),
    )
    monkeypatch.setattr(
        "web_stats.preprocessing.st.download_button",
        lambda *a, **k: None,
    )
    df = pd.DataFrame({"Sample": ["s1", "s2"], "Group": ["A", "B"], "value": [1, None]})

    prepare_df(df, ["Fill N/A with median"])

    assert shown[0] == "**Preparation report**"
    assert shown[1].startswith("Numeric conversion:")
    assert "1 values filled across 1 measurements" in shown[2]


def test_removed_feature_names_are_only_in_collapsed_expander(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    shown = []
    warnings = []
    expanders = []
    monkeypatch.setattr(
        "web_stats.preprocessing.st.markdown",
        lambda text: shown.append(text),
    )
    monkeypatch.setattr(
        "web_stats.preprocessing.st.write",
        lambda value: shown.append(value),
    )
    monkeypatch.setattr(
        "web_stats.preprocessing.st.warning",
        lambda text: warnings.append(text),
    )
    monkeypatch.setattr(
        "web_stats.preprocessing.st.download_button",
        lambda *a, **k: None,
    )

    def capture_expander(label, expanded):
        expanders.append((label, expanded))
        return nullcontext()

    monkeypatch.setattr("web_stats.preprocessing.st.expander", capture_expander)
    df = pd.DataFrame({"Group": ["A", "B"], "empty": [None, None], "value": [1, 2]})

    prepare_df(df, ["Drop N/A columns"])

    assert expanders == [("Show removed features", False)]
    assert any(
        "1 entirely empty measurements removed" in value
        for value in shown
        if isinstance(value, str)
    )
    assert ["empty"] in shown
    assert not any("empty" in warning for warning in warnings)


def test_no_removed_features_has_no_expander(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        "web_stats.preprocessing.st.download_button",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "web_stats.preprocessing.st.expander",
        lambda *a, **k: pytest.fail("Unexpected expander"),
    )
    df = pd.DataFrame({"Group": ["A", "B"], "value": [1, 2]})
    prepare_df(df, ["Drop N/A columns"])


def test_qc_filtered_features_are_listed_in_expander(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    expanders = []
    shown_tables = []
    monkeypatch.setattr(
        "web_stats.preprocessing.st.download_button",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "web_stats.preprocessing.st.expander",
        lambda label, expanded: (expanders.append((label, expanded)), nullcontext())[1],
    )
    monkeypatch.setattr(
        "web_stats.preprocessing.st.dataframe",
        lambda table: shown_tables.append(table),
    )
    df = pd.DataFrame(
        {
            "Group": ["QC", "QC", "QC", "A"],
            "stable": [10, 10, 10, 1],
            "noisy": [10, 20, 30, 2],
        },
    )

    prepare_df(df, ["QC CV filter"], qc_cv_threshold=30.0)

    assert expanders == [("Show QC-filtered features", False)]
    assert shown_tables[0]["Feature"].tolist() == ["noisy"]


def test_qc_detection_filtered_features_are_listed_in_expander(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    expanders = []
    shown_tables = []
    monkeypatch.setattr(
        "web_stats.preprocessing.st.download_button",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "web_stats.preprocessing.st.expander",
        lambda label, expanded: (expanders.append((label, expanded)), nullcontext())[1],
    )
    monkeypatch.setattr(
        "web_stats.preprocessing.st.dataframe",
        lambda table: shown_tables.append(table),
    )
    df = pd.DataFrame(
        {
            "Group": ["QC", "QC", "QC", "A"],
            "stable": [10, 10, 10, 1],
            "scarce": [10, None, None, 2],
        },
    )

    prepare_df(df, ["QC detection rate filter"], qc_detection_threshold=70.0)

    assert expanders == [("Show QC detection-filtered features", False)]
    assert shown_tables[0]["Feature"].tolist() == ["scarce"]


def test_box_plot_goes_to_pictures_with_windows_safe_name(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(box.st, "pyplot", lambda *a, **k: None)
    data = [pd.DataFrame({"A:B": [1.0, 2.0]}), pd.DataFrame({"A:B": [3.0, 4.0]})]

    box.box_plot("A:B", data, ["X/Y", "Z"])

    saved = list((tmp_path / "output" / "pictures").glob("*.svg"))
    assert len(saved) == 1
    assert ":" not in saved[0].name
    assert "/" not in saved[0].name


def test_box_plot_remains_visible_after_button_click(monkeypatch):
    class State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    state = State()
    drawn = []
    clicks = iter([True, False])
    monkeypatch.setattr(box.st, "session_state", state)
    monkeypatch.setattr(box.st, "selectbox", lambda *a, **k: "feature")
    monkeypatch.setattr(box.st, "button", lambda *a, **k: next(clicks))
    monkeypatch.setattr(box, "box_plot", lambda *a, **k: drawn.append((a, k)))
    table = pd.DataFrame(index=["feature"])
    first = pd.DataFrame({"feature": [1.0]})
    second = pd.DataFrame({"feature": [2.0]})

    box.draw_box_plot(table, first, second, ["A", "B"])
    box.draw_box_plot(table, first, second, ["A", "B"])

    assert len(drawn) == 2
    assert drawn[0][1]["save"] is True
    assert drawn[1][1]["save"] is False


def test_venn_plot_goes_to_pictures(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(venn.st, "write", lambda *a, **k: None)
    monkeypatch.setattr(venn.st, "pyplot", lambda *a, **k: None)

    venn.venn([("first", ["a", "b"]), ("second", ["b", "c"])])

    assert (tmp_path / "output" / "pictures" / "Venn.svg").exists()
