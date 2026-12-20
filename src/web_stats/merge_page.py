"""Streamlit page for combining prepared HILIC and RP CSVs."""

from hashlib import sha256

import streamlit as st

from web_stats.merge import merge_prepared_tables
from web_stats.statistics import measurement_columns
from web_stats.uploads import read_prepared_csv, reset_analysis_state


def deactivate_merged_analysis(state):
    state.pop("active_merged_df", None)
    if state.get("analysis_source") == "Merged HILIC + RP":
        state["analysis_source"] = "Uploaded single table"
        state.pop("analysis_source_widget", None)
        reset_analysis_state(state)


def store_merge_upload(state, mode, filename, contents):
    signature = (filename, sha256(contents).hexdigest())
    if state.get(f"merge_{mode}_signature") != signature:
        state[f"merge_{mode}_df"] = None
        state["merge_result"] = None
        state["merge_report"] = None
        deactivate_merged_analysis(state)
        state[f"merge_{mode}_df"] = read_prepared_csv(contents)
        state[f"merge_{mode}_filename"] = filename
        state[f"merge_{mode}_signature"] = signature


def clear_merge_uploads(state):
    for mode in ("hilic", "rp"):
        for suffix in ("df", "filename", "signature"):
            state.pop(f"merge_{mode}_{suffix}", None)
    state["merge_result"] = None
    state["merge_report"] = None
    deactivate_merged_analysis(state)
    state["merge_widget_version"] = state.get("merge_widget_version", 0) + 1


def run_merge():
    st.title("Merge HILIC + RP")
    st.write("Upload prepared HILIC and RP CSVs, without QC samples.")
    version = st.session_state.get("merge_widget_version", 0)
    for mode in ("hilic", "rp"):
        uploaded = st.file_uploader(
            f"{mode.upper()} prepared CSV",
            type="csv",
            key=f"merge_{mode}_upload_{version}",
        )
        if uploaded is not None:
            try:
                store_merge_upload(
                    st.session_state,
                    mode,
                    uploaded.name,
                    uploaded.getvalue(),
                )
            except ValueError as exc:
                st.error(f"{mode.upper()}: {exc}")
        frame = st.session_state.get(f"merge_{mode}_df")
        if frame is not None:
            st.caption(
                f"Loaded: {st.session_state[f'merge_{mode}_filename']} — "
                f"{len(frame)} samples × {len(measurement_columns(frame))} measurements",
            )
    if st.button("Clear HILIC and RP files"):
        clear_merge_uploads(st.session_state)
        st.rerun()

    hilic = st.session_state.get("merge_hilic_df")
    rp = st.session_state.get("merge_rp_df")
    if hilic is not None and rp is not None:
        try:
            merged, report = merge_prepared_tables(hilic, rp)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.write(
            f"Biological samples: HILIC {report.hilic_samples}, RP {report.rp_samples}; "
            f"shared {report.merged_samples}.",
        )
        st.write(
            f"Measurements: HILIC {report.hilic_features}, RP {report.rp_features}.",
        )
        for mode, value_range in (
            ("HILIC", report.hilic_value_range),
            ("RP", report.rp_value_range),
        ):
            if value_range is not None:
                st.write(
                    f"{mode} measurement range: {value_range[0]:.3g} to {value_range[1]:.3g}.",
                )
        if report.scale_warning:
            st.warning(report.scale_warning)

        if report.missing_in_rp:
            st.warning(f"Samples missing in RP: {', '.join(report.missing_in_rp)}")
        if report.missing_in_hilic:
            st.warning(
                f"Samples missing in HILIC: {', '.join(report.missing_in_hilic)}",
            )
        if report.conflicting_features:
            with st.expander("Show feature names found in both modes"):
                st.write(report.conflicting_features)
        if report.group_mismatches:
            st.error(
                f"Group differs for these samples: {', '.join(report.group_mismatches)}",
            )
            return
        if report.merged_samples == 0:
            st.error("No biological samples are shared between the files.")
            return
        st.session_state.merge_result = merged
        st.session_state.merge_report = report

    merged = st.session_state.get("merge_result")
    if merged is not None:
        st.dataframe(merged)
        st.download_button(
            "Download merged CSV",
            merged.to_csv(index=False, sep=";").encode("utf-8-sig"),
            file_name="HILIC_RP_merged.csv",
            mime="text/csv",
        )
        if st.button("Use this table in the analysis"):
            st.session_state.analysis_source = "Merged HILIC + RP"
            st.session_state.pop("analysis_source_widget", None)
            st.session_state.pop("analysis_merged_df", None)
            st.session_state.pop("analysis_merged_filename", None)
            st.session_state.pop("analysis_merged_signature", None)
            st.session_state.analysis_merged_widget_version = (
                st.session_state.get("analysis_merged_widget_version", 0) + 1
            )
            st.session_state.active_merged_df = merged.copy()
            st.success("Ready. Open Analysis in the left menu.")
