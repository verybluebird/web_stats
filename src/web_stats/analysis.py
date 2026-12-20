from io import BytesIO
from hashlib import sha256

import pandas as pd
import streamlit as st
from web_stats.statistics import (
    Shapiro,
    measurement_columns,
    normality,
    perform_test,
)
from web_stats.multigroup import feature_tests, permanova, venn_feature_sets
from web_stats.plots.pca import draw_pca
from web_stats.plots.urf import draw_urf
from web_stats.plots.box import draw_box_plot, draw_box_plot_3more
from web_stats.interface import line, result
from web_stats.plots.venn import venn
from web_stats.preprocessing import SELECTABLE_OPERATIONS
from web_stats.uploads import (
    clear_uploaded_file,
    prepare_uploaded_data,
    read_prepared_csv,
    sync_uploaded_file,
    sync_injection_order_file,
    toggle_dataframe_visibility,
)


def store_merged_upload(state, filename, contents):
    """Keep a validated merged CSV independently of the upload widget."""
    signature = (filename, sha256(contents).hexdigest())
    if state.get("analysis_merged_signature") != signature:
        state["analysis_merged_df"] = None
        frame = read_prepared_csv(contents)
        if not {"Sample", "Group"} <= set(frame.columns):
            raise ValueError("Merged CSV needs Sample and Group columns")
        if (
            frame["Sample"].isna().any()
            or frame["Sample"].astype("string").str.strip().eq("").any()
            or frame["Sample"].duplicated().any()
        ):
            raise ValueError("Merged CSV needs unique, nonempty Sample names")
        measurement_columns(frame)
        state["analysis_merged_df"] = frame
        state["analysis_merged_filename"] = filename
        state["analysis_merged_signature"] = signature


options_list = []

statistics_list_1 = ["Shapiro"]
statistics_list_2 = [
    "Student's t-test ",
    "Kolmogorov–Smirnov test",
    "Mann–Whitney U test",
]


def run_analysis():
    source_options = ["Uploaded single table", "Merged HILIC + RP"]
    source_choice = st.radio(
        "Data source",
        source_options,
        index=source_options.index(
            st.session_state.get("analysis_source", source_options[0]),
        ),
        key="analysis_source_widget",
    )
    st.session_state.analysis_source = source_choice
    if st.session_state.get("_analysis_source_kind") != source_choice:
        clear_uploaded_file(st.session_state)
        st.session_state._analysis_source_kind = source_choice
    order_file = None
    uploaded_file = None
    merged_source = None
    if source_choice == "Uploaded single table":
        chosen = st.file_uploader(
            "Upload data",
            type="csv",
            key="analysis_single_upload",
        )
        if chosen is not None:
            st.session_state.single_upload_name = chosen.name
            st.session_state.single_upload_bytes = chosen.getvalue()
        if st.session_state.get("single_upload_bytes") is not None:
            uploaded_file = BytesIO(st.session_state.single_upload_bytes)
            uploaded_file.name = st.session_state.single_upload_name
            st.caption(f"Loaded: {uploaded_file.name}")
        order_file = st.file_uploader(
            "Upload injection order (optional CSV)",
            type="csv",
            key="injection_order_file",
        )
        st.caption(
            "Separate order CSV: Sample;Injection order — one row per sample, including QC. Sample names must match the cleaned Sample column exactly.",
        )
    else:
        upload_version = st.session_state.get("analysis_merged_widget_version", 0)
        chosen = st.file_uploader(
            "Upload a previously merged HILIC + RP CSV",
            type="csv",
            key=f"analysis_merged_upload_{upload_version}",
        )
        if chosen is not None:
            try:
                store_merged_upload(
                    st.session_state,
                    chosen.name,
                    chosen.getvalue(),
                )
            except ValueError as exc:
                st.error(str(exc))
        if st.session_state.get("analysis_merged_df") is not None:
            frame = st.session_state.analysis_merged_df
            uploaded_file = BytesIO(
                frame.to_csv(index=False, sep=";").encode("utf-8-sig"),
            )
            uploaded_file.name = st.session_state.analysis_merged_filename
            merged_source = "uploaded_merged"
            st.caption(f"Loaded: {uploaded_file.name} — {len(frame)} samples")
            if st.button("Clear uploaded merged CSV"):
                st.session_state.pop("analysis_merged_df", None)
                st.session_state.pop("analysis_merged_filename", None)
                st.session_state.pop("analysis_merged_signature", None)
                st.session_state.analysis_merged_widget_version = upload_version + 1
                st.rerun()
        elif st.session_state.get("active_merged_df") is not None:
            frame = st.session_state.active_merged_df
            uploaded_file = BytesIO(
                frame.to_csv(index=False, sep=";").encode("utf-8-sig"),
            )
            uploaded_file.name = "HILIC_RP_merged.csv"
            merged_source = "merge_page"
            st.caption(f"Loaded table from Merge page: {len(frame)} samples")
        else:
            st.info(
                "Upload a merged CSV here or create one on the Merge HILIC + RP page.",
            )

    if uploaded_file is None:
        clear_uploaded_file(st.session_state)

    uploaded_files = [uploaded_file] if uploaded_file is not None else []
    for uploaded_file in uploaded_files:
        df = sync_uploaded_file(
            st.session_state,
            uploaded_file.name,
            uploaded_file.getvalue(),
            source_kind=merged_source or "single",
        )
        sync_injection_order_file(
            st.session_state,
            order_file.name if order_file is not None else None,
            order_file.getvalue() if order_file is not None else None,
        )
        number_of_groups = 0

        operations = list(SELECTABLE_OPERATIONS)
        if source_choice == "Merged HILIC + RP":
            operations = [
                operation
                for operation in operations
                if operation
                not in {
                    "QC detection rate filter",
                    "QC CV filter",
                    "QC spline drift correction",
                    "PQN normalization",
                }
            ]

        perform_operations = st.multiselect(
            "Select operations",
            operations,
            max_selections=len(operations),
            accept_new_options=False,
            default=["Clean", "Drop N/A columns", "Fill N/A with median"],
        )
        missing_choice = st.selectbox(
            "Values treated as missing",
            ["Blank/NA only", "Zero", "Custom sentinel"],
        )
        missing_value = 0.0 if missing_choice == "Zero" else None
        if missing_choice == "Custom sentinel":
            missing_value = st.number_input("Missing-value sentinel", value=-999.0)
        if "QC spline drift correction" in perform_operations:
            st.caption(
                "Requires an injection-order CSV or column and at least five QC rows spread through the run. Uses a cubic smoothing spline in log space; review drift before applying correction.",
            )
        if "PQN normalization" in perform_operations:
            st.caption(
                "PQN uses median QC feature values as its reference; retain QC rows until preparation completes.",
            )
        qc_detection_threshold = None
        if "QC detection rate filter" in perform_operations:
            qc_detection_threshold = st.number_input(
                "Minimum QC detection rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=70.0,
                step=1.0,
                key="qc_detection_threshold",
            )
        qc_cv_threshold = None
        if "QC CV filter" in perform_operations:
            qc_cv_threshold = st.number_input(
                "Maximum QC CV (%)",
                min_value=0.0,
                value=30.0,
                step=1.0,
                key="qc_cv_threshold",
            )
        if qc_detection_threshold is not None or qc_cv_threshold is not None:
            st.caption(
                "Click OK to prepare the dataframe with the selected QC filters.",
            )
        action_label = (
            "OK"
            if qc_detection_threshold is not None or qc_cv_threshold is not None
            else "Prepare dataframe"
        )
        if st.button(action_label, key="prepare_dataframe"):
            try:
                prepare_uploaded_data(
                    st.session_state,
                    perform_operations,
                    uploaded_file.name,
                    qc_cv_threshold,
                    qc_detection_threshold,
                    missing_value,
                )
            except ValueError as exc:
                st.error(str(exc))

        initial_label = (
            "Hide initial dataframe"
            if st.session_state.show_initial_dataframe
            else "Show initial dataframe"
        )
        st.button(
            initial_label,
            key="toggle_initial_dataframe",
            on_click=toggle_dataframe_visibility,
            args=(st.session_state, "show_initial_dataframe"),
        )
        if st.session_state.show_initial_dataframe:
            st.dataframe(df)

        if st.session_state.is_prepared:
            prepared_label = (
                "Hide prepared dataframe"
                if st.session_state.show_prepared_dataframe
                else "Show prepared dataframe"
            )
            st.button(
                prepared_label,
                key="toggle_prepared_dataframe",
                on_click=toggle_dataframe_visibility,
                args=(st.session_state, "show_prepared_dataframe"),
            )
            if st.session_state.show_prepared_dataframe:
                st.dataframe(st.session_state.df)

        if "Group" not in st.session_state.df.columns:
            st.info(
                "Select Clean and click Prepare dataframe to create Sample and Group columns.",
            )
            continue

        number_of_groups = st.radio(
            "Select number of groups",
            ["1", "2", "3 or more"],
            index=None,
        )

        options_list = st.session_state.df["Group"].unique()
        pca_df = None
        if number_of_groups is None:
            st.write()
        elif number_of_groups == "2":
            gr1 = st.selectbox(
                "Select a first group",  # Label for the widget
                options_list,  # The initial list of options
                index=0,  # Start with no option selected
                placeholder="Choose an option...",  # Placeholder text
                accept_new_options=False,  # Enable text input
            )
            gr2 = st.selectbox(
                "Select a second group",  # Label for the widget
                options_list,  # The initial list of options
                index=1,  # Start with no option selected
                placeholder="Choose an option...",  # Placeholder text
                accept_new_options=False,  # Enable text input
            )
            # st.write(options_list)
            if gr1 is not None and gr2 is not None:
                labels = [gr1, gr2]
                sub_df1 = st.session_state.df.loc[st.session_state.df["Group"] == gr1]
                sub_df2 = st.session_state.df.loc[st.session_state.df["Group"] == gr2]
                pca_df = st.session_state.df.loc[
                    st.session_state.df["Group"].isin([gr1, gr2])
                ]
                test_df = pd.DataFrame(
                    columns=["p-value"],
                    index=measurement_columns(st.session_state.df),
                )
                if st.button("Show dataframes"):
                    st.write("Full dataframe:")
                    st.write(st.session_state.df)
                    st.write("Dataframe, group", gr1)
                    st.write(sub_df1)
                    st.write("Dataframe, group", gr2)
                    st.write(sub_df2)
                st.subheader("Statistical tests")
                tests = st.multiselect(
                    "Select two-group statistics",
                    statistics_list_2,
                    max_selections=len(statistics_list_2),
                    accept_new_options=False,
                    key="statistics",
                )
                st.caption(
                    "Significant metabolites and Venn diagram: Benjamini–Hochberg FDR < 0.05 for each test.",
                )

                context = (gr1, gr2, tuple(tests))
                if st.session_state.get("test_context") != context:
                    st.session_state.test_context = context
                    st.session_state.test_results = []
                    st.session_state.significant_metabolites = []
                    st.session_state.boxplot_request = None

                if st.button("Perform test"):
                    st.session_state.test_results = []
                    for test in tests:
                        current_df = test_df.copy()
                        pair = perform_test(
                            test,
                            sub_df1,
                            sub_df2,
                            st.session_state.normal,
                            current_df,
                            show_result=False,
                        )
                        st.session_state.test_results.append(
                            (pair[0], current_df, pair[1]),
                        )
                    st.session_state.significant_metabolites = [
                        (name, significant)
                        for name, _, significant in st.session_state.test_results
                    ]

                for name, table, _ in st.session_state.test_results:
                    st.markdown(f"**{name.strip()}**")
                    result(table)
                    line(5)
                if len(st.session_state.significant_metabolites) >= 2:
                    venn(st.session_state.significant_metabolites)

                line(10)
                draw_box_plot(test_df, sub_df1, sub_df2, labels)

        elif number_of_groups == "3 or more":
            groups = st.multiselect(
                "Select groups",
                options_list,
                max_selections=len(options_list),
                accept_new_options=False,
            )
            selected_multi_tests = st.multiselect(
                "Select multi-group statistics",
                ["ANOVA", "Kruskal–Wallis", "PERMANOVA"],
                key="multigroup_tests",
            )
            permutations = 999
            if "PERMANOVA" in selected_multi_tests:
                permutations = st.number_input(
                    "PERMANOVA permutations",
                    min_value=99,
                    value=999,
                    step=100,
                )
                st.caption(
                    "Global test on standardized measurements using Euclidean distance. Requires complete data; group dispersion can also affect the result.",
                )
            context = (tuple(groups), tuple(selected_multi_tests), int(permutations))
            if st.session_state.get("multigroup_context") != context:
                st.session_state.multigroup_context = context
                st.session_state.multigroup_results = []
                st.session_state.boxplot_request = None
            if groups:
                pca_df = st.session_state.df.loc[
                    st.session_state.df["Group"].isin(groups)
                ]
            if st.button("Perform multi-group tests"):
                if len(groups) < 3:
                    st.warning("Select at least three groups to run these tests.")
                elif not selected_multi_tests:
                    st.warning("Select at least one multi-group test.")
                else:
                    st.session_state.multigroup_results = []
                    for test_name in selected_multi_tests:
                        try:
                            if test_name == "PERMANOVA":
                                tested = permanova(pca_df, groups, int(permutations))
                            else:
                                tested = feature_tests(pca_df, groups, test_name)
                            st.session_state.multigroup_results.append(
                                (test_name, tested, None),
                            )
                        except ValueError as exc:
                            st.session_state.multigroup_results.append(
                                (test_name, None, str(exc)),
                            )
            for test_name, tested, error in st.session_state.multigroup_results:
                st.markdown(f"**{test_name}**")
                if error:
                    st.warning(error)
                elif test_name == "PERMANOVA":
                    st.dataframe(pd.DataFrame([tested]), hide_index=True)
                else:
                    result(tested)
                    st.caption(
                        f"{int((tested['FDR'] < 0.05).sum())} measurements with FDR < 0.05",
                    )
            multi_venn_sets = venn_feature_sets(st.session_state.multigroup_results)
            if multi_venn_sets:
                venn(multi_venn_sets)
            sub_dfs = []
            for label in groups:
                sub_dfs.append(
                    st.session_state.df.loc[st.session_state.df["Group"] == label],
                )

            line(10)
            test_df = pd.DataFrame(
                columns=["p-value"],
                index=measurement_columns(st.session_state.df),
            )
            if len(groups) >= 3:
                draw_box_plot_3more(sub_dfs, test_df, groups)
        elif number_of_groups == "1":
            gr1 = st.selectbox(
                "Select a group",  # Label for the widget
                options_list,  # The initial list of options
                index=None,  # Start with no option selected
                placeholder="Choose an option...",  # Placeholder text
                accept_new_options=False,  # Enable text input
            )
            if gr1 is not None:
                sub_df1 = st.session_state.df.loc[st.session_state.df["Group"] == gr1]
                if st.button("Show dataframe"):
                    st.write("Dataframe:")
                    st.write(sub_df1)
                test_df = pd.DataFrame(
                    columns=["p-value"],
                    index=measurement_columns(st.session_state.df),
                )

                test = st.selectbox(
                    "Select one-group statistics",  # Label for the widget
                    statistics_list_1,  # The initial list of options
                    index=None,  # Start with no option selected
                    placeholder="Choose an option...",  # Placeholder text
                    accept_new_options=False,  # Enable text input
                )
                if test == "Shapiro":
                    p_val, normal = Shapiro(sub_df1)
                    normality(sub_df1, normal)

        if pca_df is not None:
            line(10)
            draw_pca(pca_df, measurement_columns(pca_df))
            line(10)
            draw_urf(pca_df, measurement_columns(pca_df))
