import pandas as pd
import numpy as np
import pytest

from web_stats.preprocessing import clean_dataframe, detect_mode, preprocess_data


def test_clean_rp_export_keeps_qc_and_full_scientific_values():
    raw = pd.DataFrame(
        {
            "Replicate": ["QC-0 (RP)", "QC-13(RP)", "B_9 (1) (RP)", "B_9 (2) (RP)"],
            "Agmatine_pos Min Quantification": [
                "Normalized Area: 7,3455E+5",
                None,
                "Normalized Area: 1,2345E+6",
                "Normalized Area: 2,5000E+4 (Transition 'Ion [1/2]' is truncated)",
            ],
            "Other_pos Min Quantification": ["1,5", "2,5", "3,5", "4,5"],
        },
    )

    cleaned, notices = preprocess_data(raw, ["Clean"])

    assert cleaned.columns.tolist() == ["Sample", "Group", "Agmatine_pos", "Other_pos"]
    assert cleaned["Sample"].tolist() == ["QC-0", "QC-13", "B_9 (1)", "B_9 (2)"]
    assert cleaned["Group"].tolist() == ["QC", "QC", "B_9", "B_9"]
    assert cleaned.loc[0, "Agmatine_pos"] == pytest.approx(734550.0)
    assert cleaned.loc[2, "Agmatine_pos"] == pytest.approx(1234500.0)
    assert cleaned.loc[3, "Agmatine_pos"] == pytest.approx(25000.0)
    assert pd.isna(cleaned.loc[1, "Agmatine_pos"])
    assert cleaned["Other_pos"].tolist() == [1.5, 2.5, 3.5, 4.5]
    assert notices == []
    assert "Replicate" in raw.columns


def test_clean_is_idempotent_for_already_structured_csv():
    original = pd.DataFrame(
        {"Sample": ["LP_8 (1) "], "Group": ["LP_8"], "value": [2.5]},
    )
    first, _ = preprocess_data(original, ["Clean"])
    second, _ = preprocess_data(first, ["Clean"])
    pd.testing.assert_frame_equal(first, second)


def test_clean_rejects_unrecognized_sample_name():
    raw = pd.DataFrame({"Replicate": ["unknown (RP)"], "value": ["1"]})
    with pytest.raises(ValueError, match="Cannot derive Group"):
        clean_dataframe(raw)


def test_clean_derives_numeric_group_replicate_names():
    raw = pd.DataFrame(
        {
            "Replicate": [
                "11-3 (HILIC)",
                "11-5 (HILIC)",
                "6-1 (HILIC)",
                "QC-1 (HILIC)",
            ],
            "value Min Quantification": ["1,5", "2,5", "3,5", "4,5"],
        },
    )

    cleaned, _ = preprocess_data(raw, ["Clean"])

    assert cleaned["Sample"].tolist() == ["11-3", "11-5", "6-1", "QC-1"]
    assert cleaned["Group"].tolist() == ["11", "11", "6", "QC"]
    assert cleaned["value"].tolist() == [1.5, 2.5, 3.5, 4.5]


def test_clean_removes_rp_mrm_tag_from_samples():
    raw = pd.DataFrame(
        {
            "Replicate": ["11-3 (RP_MRM)", "B_9 (1) (RP_MRM)", "QC-1 (RP_MRM)2"],
            "value Min Quantification": ["1", "2", "3"],
        },
    )

    cleaned = clean_dataframe(raw, mode="RP")

    assert cleaned["Sample"].tolist() == ["11-3", "B_9 (1)", "QC-1"]
    assert cleaned["Group"].tolist() == ["11", "B_9", "QC"]


def test_conversion_preserves_metadata_and_reports_invalid_values():
    original = pd.DataFrame(
        {
            "value": ["1,5", "bad", None],
            "Sample": ["s1", "s2", "s3"],
            "Replicate": ["r1", "r2", "r3"],
            "Group": ["A", "A", "B"],
            "Unnamed: 0": [10, 11, 12],
            "other": ["2", "3", "4"],
        },
    )

    prepared, notices = preprocess_data(original, [])

    assert prepared.loc[0, "value"] == pytest.approx(1.5)
    assert pd.isna(prepared.loc[1, "value"])
    assert prepared["other"].tolist() == [2, 3, 4]
    for column in ("Sample", "Replicate", "Group", "Unnamed: 0"):
        pd.testing.assert_series_equal(prepared[column], original[column])
    assert original.loc[0, "value"] == "1,5"
    assert any("value: 1 value(s)" in notice for notice in notices)


def test_median_fill_only_when_selected():
    original = pd.DataFrame(
        {
            "Group": ["A", "A", "B"],
            "Sample": ["s1", "s2", "s3"],
            "value": ["1", None, "3"],
        },
    )

    without_fill, _ = preprocess_data(original, [])
    with_fill, _ = preprocess_data(original, ["Fill N/A with median"])

    assert pd.isna(without_fill.loc[1, "value"])
    assert with_fill.loc[1, "value"] == pytest.approx(2.0)
    assert with_fill["Group"].tolist() == original["Group"].tolist()


def test_operations_have_fixed_order_regardless_of_selection_order():
    original = pd.DataFrame(
        {
            "Sample": ["s1", "s2", "s3", "s4"],
            "Group": ["A", "A", "B", "B"],
            "value": ["1", "2", "100", None],
            "constant": ["4", "4", "4", "4"],
            "empty": [None, None, None, None],
        },
    )
    selected = [
        "1-normalization",
        "Cap outliers (IQR)",
        "Fill N/A with median",
        "Drop N/A columns",
        "Z-normalization",
    ]

    first, _ = preprocess_data(original, selected)
    second, _ = preprocess_data(original, list(reversed(selected)))

    pd.testing.assert_frame_equal(first, second)
    assert "empty" not in first
    assert first["value"].between(0, 1).all()
    assert first["Sample"].tolist() == original["Sample"].tolist()


@pytest.mark.parametrize("operation", ["Z-normalization", "1-normalization"])
def test_constant_measurement_is_left_unchanged_and_reported(operation):
    original = pd.DataFrame(
        {
            "Sample": ["s1", "s2", "s3"],
            "Group": ["A", "A", "B"],
            "constant": [4, 4, 4],
            "value": [1, 2, 3],
        },
    )

    prepared, notices = preprocess_data(original, [operation])

    assert prepared["constant"].tolist() == [4, 4, 4]
    assert prepared["Group"].tolist() == original["Group"].tolist()
    assert any("constant" in notice for notice in notices)


def test_drop_empty_measurements_after_numeric_conversion():
    original = pd.DataFrame(
        {"Group": ["A", "B"], "bad": ["x", "y"], "value": ["1", "2"]},
    )

    details = {}
    prepared, notices = preprocess_data(
        original,
        ["Drop N/A columns"],
        report_details=details,
    )

    assert prepared.columns.tolist() == ["Group", "value"]
    assert details["removed_features"] == ["bad"]
    assert not any("bad" in notice for notice in notices)


def test_drop_na_columns_keeps_partly_observed_measurements_and_metadata():
    original = pd.DataFrame(
        {
            "Sample": ["s1", "s2"],
            "Group": ["A", "B"],
            "empty": [None, None],
            "partial": ["1", None],
        },
    )

    prepared, _ = preprocess_data(original, ["Drop N/A columns"])

    assert prepared.columns.tolist() == ["Sample", "Group", "partial"]
    assert pd.isna(prepared.loc[1, "partial"])
    assert prepared["Group"].tolist() == ["A", "B"]


def test_cap_outliers_uses_iqr_bounds_and_preserves_metadata():
    original = pd.DataFrame(
        {
            "Sample": [f"s{i}" for i in range(5)],
            "Group": ["A"] * 5,
            "value": [1, 2, 2, 3, 100],
        },
    )

    prepared, _ = preprocess_data(original, ["Cap outliers (IQR)"])

    assert prepared["value"].tolist() == pytest.approx([1, 2, 2, 3, 4.5])
    assert prepared["Sample"].tolist() == original["Sample"].tolist()
    assert original.loc[4, "value"] == 100


def test_z_normalization_uses_sample_standard_deviation():
    original = pd.DataFrame(
        {"Group": ["A", "A", "B"], "Sample": ["s1", "s2", "s3"], "value": [1, 2, 3]},
    )

    prepared, notices = preprocess_data(original, ["Z-normalization"])

    assert prepared["value"].tolist() == pytest.approx([-1.0, 0.0, 1.0])
    assert prepared["Group"].tolist() == original["Group"].tolist()
    assert notices == []


def test_one_normalization_maps_minimum_to_zero_and_maximum_to_one():
    original = pd.DataFrame(
        {"Group": ["A", "A", "B"], "Sample": ["s1", "s2", "s3"], "value": [2, 4, 6]},
    )

    prepared, notices = preprocess_data(original, ["1-normalization"])

    assert prepared["value"].tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert prepared["Sample"].tolist() == original["Sample"].tolist()
    assert notices == []


def test_report_counts_each_selected_operation_in_processing_order():
    original = pd.DataFrame(
        {
            "Sample": [f"A ({i})" for i in range(1, 6)],
            "Group": ["A"] * 5,
            "value": [1, 2, 2, 3, 100],
            "partial": [2, None, 3, 4, 5],
            "constant": [4] * 5,
            "empty": [None] * 5,
        },
    )
    reports = []

    preprocess_data(
        original,
        [
            "1-normalization",
            "Z-normalization",
            "Cap outliers (IQR)",
            "Fill N/A with median",
            "Drop N/A columns",
            "Clean",
        ],
        reports,
    )

    assert [report.split(":")[0] for report in reports] == [
        "Clean",
        "Drop N/A columns",
        "Fill N/A with median",
        "Cap outliers (IQR)",
        "Z-normalization",
        "1-normalization",
    ]
    assert "1 entirely empty measurements removed" in reports[1]
    assert "1 values filled across 1 measurements" in reports[2]
    assert "1 values capped across 1 measurements" in reports[3]
    assert "2 measurements scaled; 1 skipped" in reports[4]
    assert "2 measurements scaled; 1 skipped" in reports[5]


def test_qc_cv_filter_removes_high_cv_and_undefined_features_but_keeps_qc_rows():
    original = pd.DataFrame(
        {
            "Sample": ["QC-1", "QC-2", "QC-3", "A (1)", "A (2)"],
            "Group": ["QC", "QC", "QC", "A", "A"],
            "stable": [10, 10, 10, 100, 200],
            "noisy": [10, 20, 30, 1, 2],
            "scarce": [10, None, None, 1, 2],
        },
    )
    reports = []
    details = {}

    prepared, _ = preprocess_data(
        original,
        ["QC CV filter"],
        reports,
        details,
        qc_cv_threshold=30.0,
    )

    assert prepared.columns.tolist() == ["Sample", "Group", "stable"]
    assert prepared["Group"].tolist() == original["Group"].tolist()
    assert "1 above threshold, 1 without valid QC CV; 3 QC rows used" in reports[-1]
    removed = {item["Feature"]: item for item in details["qc_filtered_features"]}
    assert removed["noisy"]["QC CV (%)"] == pytest.approx(50.0)
    assert pd.isna(removed["scarce"]["QC CV (%)"])
    assert all("Reason" not in item for item in removed.values())


def test_qc_cv_threshold_keeps_feature_at_boundary():
    original = pd.DataFrame(
        {"Group": ["QC", "QC", "QC", "A"], "value": [10, 20, 30, 100]},
    )
    prepared, _ = preprocess_data(
        original,
        ["QC CV filter"],
        qc_cv_threshold=50.0,
    )
    assert "value" in prepared.columns


def test_qc_filter_runs_before_median_fill():
    original = pd.DataFrame(
        {
            "Group": ["QC", "QC", "QC", "A", "A"],
            "stable": [10, 10, 10, 1, 2],
            "incomplete": [10, 20, None, 1, 2],
        },
    )
    prepared, _ = preprocess_data(
        original,
        ["Fill N/A with median", "QC CV filter"],
        qc_cv_threshold=40.0,
    )
    assert "stable" in prepared.columns
    assert "incomplete" not in prepared.columns


@pytest.mark.parametrize("threshold", [None, -1.0])
def test_qc_filter_requires_valid_threshold(threshold):
    original = pd.DataFrame(
        {"Group": ["QC", "QC"], "value": [1, 2]},
    )
    with pytest.raises(ValueError, match="non-negative QC CV percentage"):
        preprocess_data(original, ["QC CV filter"], qc_cv_threshold=threshold)


def test_qc_filter_requires_two_qc_rows():
    original = pd.DataFrame(
        {"Group": ["QC", "A", "A"], "value": [1, 2, 3]},
    )
    with pytest.raises(ValueError, match="at least two QC rows"):
        preprocess_data(original, ["QC CV filter"], qc_cv_threshold=30.0)


def test_qc_detection_rate_uses_all_qc_rows_and_keeps_boundary():
    original = pd.DataFrame(
        {
            "Group": ["QC"] * 10 + ["A"],
            "at_boundary": [10] * 7 + [None] * 3 + [5],
            "below_boundary": [10] * 6 + [None] * 4 + [5],
        },
    )
    reports = []
    details = {}

    prepared, _ = preprocess_data(
        original,
        ["QC detection rate filter"],
        reports,
        details,
        qc_detection_threshold=70.0,
    )

    assert prepared.columns.tolist() == ["Group", "at_boundary"]
    assert len(prepared) == 11
    assert "1 below threshold; 10 QC rows used" in reports[-1]
    assert details["qc_detection_filtered_features"] == [
        {
            "Feature": "below_boundary",
            "Detected QC rows": 6,
            "QC detection rate (%)": 60.0,
        },
    ]


def test_qc_detection_runs_before_imputation_and_cv():
    original = pd.DataFrame(
        {
            "Group": ["QC"] * 10 + ["A"],
            "stable": [10] * 10 + [5],
            "low_detection": [10] * 6 + [None] * 4 + [5],
            "high_cv": [10] * 5 + [30] * 5 + [5],
        },
    )
    reports = []

    prepared, _ = preprocess_data(
        original,
        ["Fill N/A with median", "QC CV filter", "QC detection rate filter"],
        reports,
        qc_cv_threshold=30.0,
        qc_detection_threshold=70.0,
    )

    assert prepared.columns.tolist() == ["Group", "stable"]
    assert [report.split(" (")[0].split(":")[0] for report in reports] == [
        "Numeric conversion",
        "QC detection rate filter",
        "QC CV filter",
        "Fill N/A with median",
    ]


def test_seventy_percent_requires_eleven_of_fifteen_qc_detections():
    original = pd.DataFrame(
        {
            "Group": ["QC"] * 15 + ["A"],
            "keep": [1] * 11 + [None] * 4 + [1],
            "remove": [1] * 10 + [None] * 5 + [1],
        },
    )
    prepared, _ = preprocess_data(
        original,
        ["QC detection rate filter"],
        qc_detection_threshold=70.0,
    )
    assert prepared.columns.tolist() == ["Group", "keep"]


@pytest.mark.parametrize("threshold", [None, -1.0, 101.0])
def test_qc_detection_rejects_invalid_threshold(threshold):
    original = pd.DataFrame({"Group": ["QC"], "value": [1]})
    with pytest.raises(ValueError, match="between 0 and 100"):
        preprocess_data(
            original,
            ["QC detection rate filter"],
            qc_detection_threshold=threshold,
        )


def test_qc_detection_requires_qc_rows():
    original = pd.DataFrame({"Group": ["A", "B"], "value": [1, 2]})
    with pytest.raises(ValueError, match="needs QC rows"):
        preprocess_data(
            original,
            ["QC detection rate filter"],
            qc_detection_threshold=70.0,
        )


def test_missing_zero_changes_detection_rate():
    frame = pd.DataFrame({"Group": ["QC", "QC", "QC", "A"], "value": [0, 0, 10, 5]})
    with pytest.raises(ValueError, match="removed all"):
        preprocess_data(
            frame,
            ["QC detection rate filter"],
            qc_detection_threshold=50,
            missing_value=0,
        )


def test_drift_correction_preserves_injection_order_and_flattens_linear_qc():
    frame = pd.DataFrame(
        {
            "Group": ["QC", "A", "QC", "A", "QC", "A", "QC", "A", "QC"],
            "Injection order": list(range(9)),
            "value": [10 * 1.1**i for i in range(9)],
        },
    )
    result, _ = preprocess_data(frame, ["QC spline drift correction"])
    assert result.loc[result.Group.eq("QC"), "value"].to_numpy() == pytest.approx(
        [10 * 1.1**4] * 5,
        rel=0.01,
    )
    assert result["Injection order"].tolist() == list(range(9))


def test_qc_cv_filter_uses_drift_corrected_values_when_both_selected():
    frame = pd.DataFrame(
        {
            "Group": ["QC", "A", "QC", "A", "QC", "A", "QC", "A", "QC"],
            "Injection order": list(range(9)),
            "stable": [10.0] * 9,
            "drifting": [10 * 1.1**i for i in range(9)],
        },
    )
    reports = []

    corrected, _ = preprocess_data(
        frame,
        ["QC CV filter", "QC spline drift correction"],
        reports=reports,
        qc_cv_threshold=10.0,
    )
    uncorrected, _ = preprocess_data(
        frame,
        ["QC CV filter"],
        qc_cv_threshold=10.0,
    )

    assert "drifting" in corrected.columns
    assert "drifting" not in uncorrected.columns
    assert reports.index(
        next(r for r in reports if r.startswith("QC spline drift correction")),
    ) < reports.index(
        next(r for r in reports if r.startswith("QC CV filter")),
    )


def test_pqn_log_and_pareto_are_applied_in_order():
    frame = pd.DataFrame(
        {
            "Group": ["QC", "QC", "A"],
            "x": [10, 10, 20],
            "y": [20, 20, 40],
        },
    )
    result, _ = preprocess_data(frame, ["PQN normalization", "Log transformation"])
    assert result["x"].tolist() == pytest.approx([np.log2(10)] * 3)
    assert result["y"].tolist() == pytest.approx([np.log2(20)] * 3)


def hilic_export(tags):
    return pd.DataFrame(
        {
            "Replicate": tags,
            "Agmatine_pos Min Quantification": [
                f"Normalized Area: {i},5E+5" for i, _ in enumerate(tags, start=1)
            ],
        },
    )


def test_clean_hilic_export_matches_rp_cleaning():
    raw = hilic_export(
        [
            "QC-0 (HILIC_MRM)",
            "QC-13(HILIC_MRM)",
            "B_9 (1) (HILIC_MRM)",
            "B_ L (2) (HILIC_MRM)",
        ],
    )

    cleaned, notices = preprocess_data(raw, ["Clean"])

    assert cleaned.columns.tolist() == ["Sample", "Group", "Agmatine_pos"]
    assert cleaned["Sample"].tolist() == ["QC-0", "QC-13", "B_9 (1)", "B_ L (2)"]
    assert cleaned["Group"].tolist() == ["QC", "QC", "B_9", "B_ L"]
    assert cleaned.loc[2, "Agmatine_pos"] == pytest.approx(350000.0)
    assert notices == []


def test_clean_normalizes_spaced_qc_id_for_injection_order_matching():
    raw = hilic_export(
        ["QC- 6(HILIC)", "QC_ 7 (HILIC_MRM)", "QC-1 (HILIC)2", "B_9 (1) (HILIC)"],
    )

    cleaned = clean_dataframe(raw)

    assert cleaned["Sample"].tolist() == ["QC-6", "QC-7", "QC-1", "B_9 (1)"]
    assert cleaned["Group"].tolist() == ["QC", "QC", "QC", "B_9"]


@pytest.mark.parametrize(
    "tagged",
    [
        "B_9 (1) (HILIC_MRM)",
        "B_9 (1) (HILIC)",
        "B_9 (1)(hilic_mrm)",
        "B_9 (HILIC_MRM) (1)",
        "  B_9   (1)  ( HILIC_MRM ) ",
    ],
)
def test_hilic_tag_is_removed_wherever_it_sits(tagged):
    cleaned = clean_dataframe(hilic_export([tagged]))

    assert cleaned["Sample"].tolist() == ["B_9 (1)"]
    assert cleaned["Group"].tolist() == ["B_9"]


def test_rp_and_hilic_names_clean_to_the_same_sample_ids():
    rp = clean_dataframe(hilic_export(["B_9 (1) (RP)", "QC-1 (RP)"]))
    hilic = clean_dataframe(hilic_export(["B_9 (1) (HILIC_MRM)", "QC-1 (HILIC_MRM)"]))

    assert rp["Sample"].tolist() == hilic["Sample"].tolist()


def test_group_names_that_contain_mode_words_are_not_touched():
    rp = clean_dataframe(hilic_export(["RP_3 (1) (RP)", "HILIC_B (2) (RP)"]))
    hilic = clean_dataframe(
        hilic_export(["RP_3 (1) (HILIC_MRM)", "HILIC_B (2) (HILIC_MRM)"]),
    )

    for cleaned in (rp, hilic):
        assert cleaned["Sample"].tolist() == ["RP_3 (1)", "HILIC_B (2)"]
        assert cleaned["Group"].tolist() == ["RP_3", "HILIC_B"]


def test_detect_mode():
    assert detect_mode(pd.Series(["A (1) (RP)", "QC-1(RP)"])) == "RP"
    assert detect_mode(pd.Series(["A (1) (HILIC_MRM)"])) == "HILIC"
    assert detect_mode(pd.Series(["A (1)", "QC-1"])) is None
    with pytest.raises(ValueError, match="mix RP and HILIC"):
        detect_mode(pd.Series(["A (1) (RP)", "A (2) (HILIC_MRM)"]))


def test_expected_mode_is_checked_against_the_sample_tags():
    hilic = hilic_export(["A (1) (HILIC_MRM)"])
    rp = hilic_export(["A (1) (RP)"])

    assert clean_dataframe(hilic, mode="HILIC")["Sample"].tolist() == ["A (1)"]
    assert clean_dataframe(rp, mode="rp")["Sample"].tolist() == ["A (1)"]
    with pytest.raises(ValueError, match="Expected RP samples.*tagged HILIC"):
        clean_dataframe(hilic, mode="RP")
    with pytest.raises(ValueError, match="Expected HILIC samples.*tagged RP"):
        clean_dataframe(rp, mode="HILIC")
    with pytest.raises(ValueError, match="mode must be one of"):
        clean_dataframe(rp, mode="GC")


def test_untagged_structured_csv_is_accepted_for_either_mode():
    structured = pd.DataFrame({"Sample": ["A (1)"], "Group": ["A"], "value": [1.0]})

    for mode in ("RP", "HILIC"):
        pd.testing.assert_frame_equal(
            clean_dataframe(structured, mode=mode),
            structured,
            check_dtype=False,
        )
