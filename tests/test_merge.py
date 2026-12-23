import pandas as pd
import pytest

from web_stats.merge import merge_prepared_tables
from web_stats.uploads import read_prepared_csv


def test_merge_matches_sample_names_not_row_positions_and_excludes_qc():
    hilic = pd.DataFrame(
        {
            "Sample": ["A (1)", "QC-1", "B (1)"],
            "Group": ["A", "QC", "B"],
            "shared": [1.0, 5.0, 2.0],
        },
    )
    rp = pd.DataFrame(
        {
            "Sample": ["B (1)", "QC-1", "A (1)"],
            "Group": ["B", "QC", "A"],
            "shared": [20.0, 50.0, 10.0],
        },
    )

    merged, report = merge_prepared_tables(hilic, rp)

    assert merged["Sample"].tolist() == ["A (1)", "B (1)"]
    assert merged["HILIC_shared"].tolist() == [1.0, 2.0]
    assert merged["RP_shared"].tolist() == [10.0, 20.0]
    assert report.conflicting_features == ["shared"]
    assert report.merged_samples == 2
    assert report.hilic_value_range == (1.0, 2.0)
    assert report.rp_value_range == (10.0, 20.0)
    assert report.scale_warning is None


def test_merge_warns_when_log_scale_is_mixed_with_raw_intensities():
    hilic = pd.DataFrame(
        {"Sample": ["A", "B"], "Group": ["A", "B"], "x": [11.0, 14.0]},
    )
    rp = pd.DataFrame(
        {"Sample": ["A", "B"], "Group": ["A", "B"], "y": [100000.0, 200000.0]},
    )

    merged, report = merge_prepared_tables(hilic, rp)

    assert merged is not None
    assert "log-transformed or scaled" in report.scale_warning
    assert report.hilic_value_range == (11.0, 14.0)
    assert report.rp_value_range == (100000.0, 200000.0)


def test_merge_warns_when_only_one_mode_is_centered():
    hilic = pd.DataFrame(
        {"Sample": ["A", "B"], "Group": ["A", "B"], "x": [-1.0, 1.0]},
    )
    rp = pd.DataFrame(
        {"Sample": ["A", "B"], "Group": ["A", "B"], "y": [100.0, 200.0]},
    )

    _, report = merge_prepared_tables(hilic, rp)

    assert "negative values" in report.scale_warning


def test_merge_reports_samples_missing_in_either_mode():
    hilic = pd.DataFrame({"Sample": ["A", "B"], "Group": ["A", "B"], "x": [1, 2]})
    rp = pd.DataFrame({"Sample": ["B", "C"], "Group": ["B", "C"], "y": [3, 4]})

    merged, report = merge_prepared_tables(hilic, rp)

    assert merged["Sample"].tolist() == ["B"]
    assert report.missing_in_rp == ["A"]
    assert report.missing_in_hilic == ["C"]


def test_merge_blocks_group_mismatch():
    hilic = pd.DataFrame({"Sample": ["A"], "Group": ["one"], "x": [1]})
    rp = pd.DataFrame({"Sample": ["A"], "Group": ["two"], "y": [2]})

    merged, report = merge_prepared_tables(hilic, rp)

    assert merged is None
    assert report.group_mismatches == ["A"]


def test_merge_rejects_duplicate_samples():
    hilic = pd.DataFrame({"Sample": ["A", "A"], "Group": ["one", "one"], "x": [1, 2]})
    rp = pd.DataFrame({"Sample": ["A"], "Group": ["one"], "y": [3]})

    with pytest.raises(ValueError, match="duplicate Sample"):
        merge_prepared_tables(hilic, rp)


def test_both_pages_read_semicolons_and_decimal_commas():
    data = b"Sample;Group;value\nA;one;1,5\nB;two;2,5\n"

    frame = read_prepared_csv(data)

    assert frame["value"].tolist() == [1.5, 2.5]
