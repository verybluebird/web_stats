"""Keep the active dataframe aligned with the uploaded CSV."""

from hashlib import sha256
from io import BytesIO

import pandas as pd

from web_stats.preprocessing import merge_injection_order as merge_injection_order
from web_stats.preprocessing import prepare_df, preprocess_data


def read_csv_data(contents):
    """Read the semicolon-delimited CSV format used by both pages."""
    return pd.read_csv(BytesIO(contents), sep=";")


def read_prepared_csv(contents):
    """Read prepared measurements, including comma decimal values."""
    frame = read_csv_data(contents)
    return preprocess_data(frame, [])[0]


def reset_analysis_state(state):
    state["normal"] = 0
    state["significant_metabolites"] = []
    state["test_results"] = []
    state["test_context"] = None
    state["multigroup_context"] = None
    state["multigroup_results"] = []
    state["boxplot_request"] = None
    for key in ("statistics", "step", "targets", "pca_selected_targets", "urf_run"):
        if key in state:
            del state[key]


def toggle_dataframe_visibility(state, key):
    state[key] = not state.get(key, False)


def sync_uploaded_file(state, filename, contents, source_kind="single"):
    """Load a new file once; preserve prepared data on ordinary reruns."""
    signature = (source_kind, filename, sha256(contents).hexdigest())
    if (
        state.get("_file_signature") != signature
        or "source_df" not in state
        or "df" not in state
    ):
        source_df = read_csv_data(contents)
        state["source_df"] = source_df
        state["df"] = source_df.copy()
        state["_file_signature"] = signature
        state["is_prepared"] = False
        state["show_initial_dataframe"] = False
        state["show_prepared_dataframe"] = False
        reset_analysis_state(state)
    return state["source_df"]


def sync_injection_order_file(state, filename=None, contents=None):
    """Invalidate prepared results whenever the optional order CSV changes."""
    signature = None if contents is None else (filename, sha256(contents).hexdigest())
    if state.get("_order_file_signature") != signature:
        state["_order_file_signature"] = signature
        state["order_df"] = (
            None if contents is None else pd.read_csv(BytesIO(contents), sep=";")
        )
        if "source_df" in state:
            state["df"] = state["source_df"].copy()
        state["is_prepared"] = False
        state["show_prepared_dataframe"] = False
        reset_analysis_state(state)


def prepare_uploaded_data(
    state,
    operations,
    filename,
    qc_cv_threshold=None,
    qc_detection_threshold=None,
    missing_value=None,
):
    """Prepare from the original upload, regardless of earlier preparations."""
    options = {
        "qc_cv_threshold": qc_cv_threshold,
        "qc_detection_threshold": qc_detection_threshold,
    }
    if missing_value is not None:
        options["missing_value"] = missing_value
    source = state["source_df"]
    if state.get("order_df") is not None:
        options["injection_order_df"] = state["order_df"]
    prepared = prepare_df(source, operations, filename, **options)
    state["df"] = prepared
    state["is_prepared"] = True
    reset_analysis_state(state)
    return prepared


def clear_uploaded_file(state):
    for key in (
        "_file_signature",
        "_order_file_signature",
        "source_df",
        "order_df",
        "df",
    ):
        if key in state:
            del state[key]
    state["is_prepared"] = False
    state["show_initial_dataframe"] = False
    state["show_prepared_dataframe"] = False
    reset_analysis_state(state)
