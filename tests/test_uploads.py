import pandas as pd
import pytest

from web_stats.preprocessing import preprocess_data
from web_stats.uploads import (
    clear_uploaded_file,
    prepare_uploaded_data,
    sync_uploaded_file,
    sync_injection_order_file,
    merge_injection_order,
    toggle_dataframe_visibility,
)


FIRST_CSV = b"Sample;Group;value\ns1;A;1\ns2;B;2\n"
SECOND_CSV = b"Sample;Group;value\ns3;C;3\ns4;D;4\n"


def test_switching_files_resets_data_and_analysis():
    state = {}
    sync_uploaded_file(state, "first.csv", FIRST_CSV)
    state["df"]["value"] = 99
    state["significant_metabolites"] = ["old result"]
    state["test_results"] = ["old table"]
    state["boxplot_request"] = (("A", "B"), "value")
    state["statistics"] = ["Student's t-test "]
    state["targets"] = ["A"]
    toggle_dataframe_visibility(state, "show_initial_dataframe")
    state["is_prepared"] = True
    toggle_dataframe_visibility(state, "show_prepared_dataframe")

    sync_uploaded_file(state, "second.csv", SECOND_CSV)

    assert state["df"]["Group"].tolist() == ["C", "D"]
    assert state["df"]["value"].tolist() == [3, 4]
    assert state["significant_metabolites"] == []
    assert state["test_results"] == []
    assert state["boxplot_request"] is None
    assert "statistics" not in state
    assert "targets" not in state
    assert state["show_initial_dataframe"] is False
    assert state["show_prepared_dataframe"] is False
    assert state["is_prepared"] is False


def test_replacing_file_with_same_name_but_new_contents_resets_data():
    state = {}
    sync_uploaded_file(state, "data.csv", FIRST_CSV)
    sync_uploaded_file(state, "data.csv", SECOND_CSV)
    assert state["df"]["Group"].tolist() == ["C", "D"]


def test_ordinary_rerun_preserves_prepared_data():
    state = {}
    sync_uploaded_file(state, "data.csv", FIRST_CSV)
    state["df"]["value"] = 42

    sync_uploaded_file(state, "data.csv", FIRST_CSV)

    assert state["df"]["value"].tolist() == [42, 42]
    assert state["source_df"]["value"].tolist() == [1, 2]


def test_changing_source_kind_resets_results_even_for_identical_csv():
    state = {}
    sync_uploaded_file(state, "same.csv", FIRST_CSV, source_kind="merge_page")
    state["test_results"] = ["old result"]

    sync_uploaded_file(state, "same.csv", FIRST_CSV, source_kind="uploaded_merged")

    assert state["test_results"] == []


def test_repreparing_uses_original_upload_and_clears_results(monkeypatch):
    state = {}
    csv = b"Sample;Group;value\ns1;A;1\ns2;A;2\ns3;B;3\n"
    sync_uploaded_file(state, "data.csv", csv)
    monkeypatch.setattr(
        "web_stats.uploads.prepare_df",
        lambda source,
        operations,
        filename,
        qc_cv_threshold=None,
        qc_detection_threshold=None: preprocess_data(
            source,
            operations,
            qc_cv_threshold=qc_cv_threshold,
            qc_detection_threshold=qc_detection_threshold,
        )[0],
    )

    first = prepare_uploaded_data(state, ["Z-normalization"], "data.csv")
    state["significant_metabolites"] = ["old result"]
    state["statistics"] = ["Student's t-test "]

    second = prepare_uploaded_data(state, ["1-normalization"], "data.csv")

    assert first["value"].tolist() == [-1.0, 0.0, 1.0]
    assert second["value"].tolist() == [0.0, 0.5, 1.0]
    assert state["source_df"]["value"].tolist() == [1, 2, 3]
    pd.testing.assert_frame_equal(state["df"], second)
    assert state["significant_metabolites"] == []
    assert "statistics" not in state
    assert state["is_prepared"] is True


def test_dataframe_visibility_toggles_independently():
    state = {}
    sync_uploaded_file(state, "data.csv", FIRST_CSV)

    toggle_dataframe_visibility(state, "show_initial_dataframe")
    assert state["show_initial_dataframe"] is True
    assert state["show_prepared_dataframe"] is False

    toggle_dataframe_visibility(state, "show_prepared_dataframe")
    assert state["show_initial_dataframe"] is True
    assert state["show_prepared_dataframe"] is True

    toggle_dataframe_visibility(state, "show_initial_dataframe")
    toggle_dataframe_visibility(state, "show_prepared_dataframe")
    assert state["show_initial_dataframe"] is False
    assert state["show_prepared_dataframe"] is False


def test_preparation_passes_both_qc_thresholds(monkeypatch):
    state = {}
    sync_uploaded_file(state, "data.csv", FIRST_CSV)
    received = []

    def capture(
        source,
        operations,
        filename,
        qc_cv_threshold=None,
        qc_detection_threshold=None,
    ):
        received.append((operations, filename, qc_cv_threshold, qc_detection_threshold))
        return source.copy()

    monkeypatch.setattr("web_stats.uploads.prepare_df", capture)
    prepare_uploaded_data(
        state,
        ["QC detection rate filter", "QC CV filter"],
        "data.csv",
        qc_cv_threshold=30.0,
        qc_detection_threshold=70.0,
    )

    assert received == [
        (["QC detection rate filter", "QC CV filter"], "data.csv", 30.0, 70.0),
    ]


def test_clearing_upload_clears_active_data():
    state = {}
    sync_uploaded_file(state, "data.csv", FIRST_CSV)
    clear_uploaded_file(state)
    assert "df" not in state
    assert "source_df" not in state
    assert "_file_signature" not in state


def test_separate_order_csv_matches_by_sample_not_row_position():
    data = pd.DataFrame({"Sample": ["QC-1", "A (1)"], "value": [10, 20]})
    order = pd.DataFrame({"Sample": ["A (1)", "QC-1"], "Injection order": [2, 1]})
    merged = merge_injection_order(data, order)
    assert merged["Injection order"].tolist() == [1, 2]
    assert merged["value"].tolist() == [10, 20]


def test_hilic_order_matches_cleaned_sample_ids():
    data = pd.DataFrame(
        {"Replicate": ["QC- 6(HILIC)", "B_9 (1) (HILIC_MRM)"], "value": [10, 20]},
    )
    order = pd.DataFrame({"Sample": ["B_9 (1)", "QC-6"], "Injection order": [14, 130]})

    merged, _ = preprocess_data(data, ["Clean"], injection_order_df=order)

    assert merged["Injection order"].tolist() == [130, 14]
    assert merged["Sample"].tolist() == ["QC-6", "B_9 (1)"]


def test_injection_order_match_does_not_strip_tags_or_spaces():
    data = pd.DataFrame({"Sample": ["QC-6(HILIC)"], "value": [10]})
    order = pd.DataFrame({"Sample": ["QC-6"], "Injection order": [130]})

    with pytest.raises(ValueError, match="sample mismatch"):
        merge_injection_order(data, order)


@pytest.mark.parametrize(
    "order",
    [
        pd.DataFrame({"Sample": ["s1", "s1"], "Injection order": [1, 2]}),
        pd.DataFrame({"Sample": ["s1", "s3"], "Injection order": [1, 2]}),
        pd.DataFrame({"Sample": ["s1", "s2"], "Injection order": [1, 1]}),
    ],
)
def test_separate_order_csv_rejects_bad_matches_or_duplicate_order(order):
    with pytest.raises(ValueError):
        merge_injection_order(
            pd.DataFrame({"Sample": ["s1", "s2"], "value": [1, 2]}),
            order,
        )


def test_replacing_order_csv_invalidates_prepared_results():
    state = {}
    sync_uploaded_file(state, "data.csv", FIRST_CSV)
    sync_injection_order_file(
        state,
        "order.csv",
        b"Sample;Injection order\ns1;1\ns2;2\n",
    )
    state["is_prepared"] = True
    state["df"]["value"] = 99
    sync_injection_order_file(
        state,
        "order.csv",
        b"Sample;Injection order\ns1;2\ns2;1\n",
    )
    assert state["is_prepared"] is False
    assert state["df"]["value"].tolist() == [1, 2]
