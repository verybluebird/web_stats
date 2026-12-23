from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from web_stats.merge_page import clear_merge_uploads, store_merge_upload
from web_stats.analysis import store_merged_upload


def test_router_opens_analysis_page():
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "src" / "web_stats" / "app.py"),
    )

    app.run(timeout=20)

    assert not app.exception
    assert app.radio[0].label == "Data source"


def test_merge_page_keeps_loaded_frames_and_activates_analysis_source():
    app = AppTest.from_string("from web_stats.merge_page import run_merge\nrun_merge()")
    app.session_state["merge_hilic_df"] = pd.DataFrame(
        {"Sample": ["A (1)", "QC-1"], "Group": ["A", "QC"], "x": [1.0, 9.0]},
    )
    app.session_state["merge_hilic_filename"] = "hilic.csv"
    app.session_state["merge_rp_df"] = pd.DataFrame(
        {"Sample": ["QC-1", "A (1)"], "Group": ["QC", "A"], "y": [8.0, 2.0]},
    )
    app.session_state["merge_rp_filename"] = "rp.csv"

    app.run(timeout=20)
    assert not app.exception
    assert len(app.session_state["merge_result"]) == 1
    assert len([caption for caption in app.caption if "Loaded:" in caption.value]) == 2

    next(
        button
        for button in app.button
        if button.label == "Use this table in the analysis"
    ).click().run(timeout=20)
    assert app.session_state["analysis_source"] == "Merged HILIC + RP"
    assert app.session_state["active_merged_df"]["Sample"].tolist() == ["A (1)"]


def test_merge_page_displays_processing_scale_warning():
    app = AppTest.from_string("from web_stats.merge_page import run_merge\nrun_merge()")
    app.session_state["merge_hilic_df"] = pd.DataFrame(
        {"Sample": ["A", "B"], "Group": ["A", "B"], "x": [11.0, 14.0]},
    )
    app.session_state["merge_hilic_filename"] = "hilic.csv"
    app.session_state["merge_rp_df"] = pd.DataFrame(
        {"Sample": ["A", "B"], "Group": ["A", "B"], "y": [100000.0, 200000.0]},
    )
    app.session_state["merge_rp_filename"] = "rp.csv"

    app.run(timeout=20)

    assert not app.exception
    assert any("log-transformed or scaled" in warning.value for warning in app.warning)


def test_analysis_source_switch_clears_previous_results():
    app = AppTest.from_string(
        "from web_stats.analysis import run_analysis\nrun_analysis()",
    )
    app.session_state["active_merged_df"] = pd.DataFrame(
        {"Sample": ["A (1)", "B (1)"], "Group": ["A", "B"], "HILIC_x": [1.0, 2.0]},
    )
    app.session_state["analysis_source"] = "Merged HILIC + RP"
    app.run(timeout=20)
    assert not app.exception
    app.session_state["test_results"] = ["old result"]

    app.radio[0].set_value("Uploaded single table").run(timeout=20)

    assert not app.exception
    assert app.session_state["test_results"] == []


def test_merge_uploads_use_non_widget_state_and_clear_together():
    state = {}
    contents = b"Sample;Group;value\nA (1);A;1,5\n"

    store_merge_upload(state, "hilic", "hilic.csv", contents)
    store_merge_upload(state, "rp", "rp.csv", contents)

    assert state["merge_hilic_df"].loc[0, "value"] == 1.5
    assert state["merge_rp_filename"] == "rp.csv"
    state["active_merged_df"] = state["merge_hilic_df"]
    state["analysis_source"] = "Merged HILIC + RP"
    state["test_results"] = ["old result"]
    clear_merge_uploads(state)
    assert "merge_hilic_df" not in state
    assert "merge_rp_df" not in state
    assert state["merge_widget_version"] == 1
    assert "active_merged_df" not in state
    assert state["analysis_source"] == "Uploaded single table"
    assert state["test_results"] == []


def test_merged_csv_can_be_loaded_without_using_merge_page():
    state = {}
    store_merged_upload(
        state,
        "previously_merged.csv",
        b"Sample;Group;HILIC_x;RP_x\nA (1);A;1,5;2,5\n",
    )

    assert state["analysis_merged_df"]["HILIC_x"].tolist() == [1.5]
    assert state["analysis_merged_filename"] == "previously_merged.csv"


def test_analysis_uses_direct_merged_upload_before_merge_page_result():
    app = AppTest.from_string(
        "from web_stats.analysis import run_analysis\nrun_analysis()",
    )
    app.session_state["analysis_source"] = "Merged HILIC + RP"
    app.session_state["active_merged_df"] = pd.DataFrame(
        {"Sample": ["old"], "Group": ["A"], "HILIC_x": [1.0]},
    )
    stored = {}
    store_merged_upload(
        stored,
        "saved.csv",
        b"Sample;Group;HILIC_x;RP_x\nnew;A;2;3\n",
    )
    for key, value in stored.items():
        app.session_state[key] = value

    app.run(timeout=20)

    assert not app.exception
    assert app.session_state["source_df"]["Sample"].tolist() == ["new"]


def test_analysis_accepts_saved_merged_csv_without_merge_page_table():
    app = AppTest.from_string(
        "from web_stats.analysis import run_analysis\nrun_analysis()",
    )
    app.session_state["analysis_source"] = "Merged HILIC + RP"
    stored = {}
    store_merged_upload(
        stored,
        "saved.csv",
        b"Sample;Group;HILIC_x;RP_x\nA (1);A;1;2\n",
    )
    for key, value in stored.items():
        app.session_state[key] = value

    app.run(timeout=20).run(timeout=20)

    assert not app.exception
    assert app.session_state["source_df"]["Sample"].tolist() == ["A (1)"]
    assert any("saved.csv" in caption.value for caption in app.caption)
