import numpy as np
import pandas as pd
import pytest
from scipy import stats

from web_stats import statistics as statistics_module
from web_stats.statistics import (
    Kolmogorov,
    Mann_Whitney,
    Shapiro,
    T_Test,
    measurement_columns,
    perform_test,
    shapiro_results,
    stat_significant,
)


def result_frame(*columns):
    return pd.DataFrame(index=list(columns), columns=["p-value"])


def test_measurement_columns_ignore_metadata_regardless_of_order():
    df = pd.DataFrame(
        {
            "first": [1.0, 2.0],
            "Group": ["A", "B"],
            "Unnamed: 0": [0, 1],
            "Sample": ["s1", "s2"],
            "Replicate": ["r1", "r2"],
            "second": [3.0, 4.0],
        },
    )
    assert measurement_columns(df) == ["first", "second"]


def test_measurement_columns_reject_non_numeric_values():
    with pytest.raises(ValueError, match="bad"):
        measurement_columns(pd.DataFrame({"Group": ["A"], "bad": ["text"]}))


@pytest.mark.parametrize(
    ("function", "scipy_test"),
    [
        (T_Test, lambda a, b: stats.ttest_ind(a, b, equal_var=True)),
        (Mann_Whitney, lambda a, b: stats.mannwhitneyu(a, b, method="auto")),
        (Kolmogorov, stats.ks_2samp),
    ],
)
def test_two_group_p_values_match_scipy_with_missing_and_infinite_values(
    function,
    scipy_test,
):
    a = [1.0, 2.0, 3.0, 4.0, np.nan, np.inf]
    b = [2.0, 3.0, 4.0, 5.0, np.nan, -np.inf]
    first = pd.DataFrame({"Group": ["A"] * len(a), "value": a})
    second = pd.DataFrame({"Group": ["B"] * len(b), "value": b})

    actual = function(first, second, result_frame("value"))

    assert actual.loc["value", "p-value"] == pytest.approx(
        scipy_test(a[:4], b[:4]).pvalue,
    )


def test_mann_whitney_uses_tie_aware_method():
    a = [1.0, 1.0, 2.0, 2.0]
    b = [1.0, 2.0, 3.0, 3.0]
    first = pd.DataFrame({"value": a})
    second = pd.DataFrame({"value": b})

    actual = Mann_Whitney(first, second, result_frame("value"))

    assert actual.loc["value", "p-value"] == pytest.approx(
        stats.mannwhitneyu(a, b, method="asymptotic").pvalue,
    )


@pytest.mark.parametrize("function", [T_Test, Mann_Whitney, Kolmogorov])
def test_insufficient_two_group_data_has_no_p_value(function):
    first = pd.DataFrame({"value": [np.nan, np.inf]})
    second = pd.DataFrame({"value": [1.0, 2.0]})

    actual = function(first, second, result_frame("value"))

    assert pd.isna(actual.loc["value", "p-value"])


def test_t_test_needs_two_observations_per_group():
    first = pd.DataFrame({"value": [1.0, np.nan]})
    second = pd.DataFrame({"value": [2.0, 3.0]})
    assert pd.isna(T_Test(first, second, result_frame("value")).loc["value", "p-value"])


def test_shapiro_uses_all_measurements_and_returns_lowest_p_value():
    first = [0.1, 0.4, 0.6, 0.8, 1.1, 1.3, 1.7, 2.0]
    second = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0]
    df = pd.DataFrame({"first": first, "Group": ["A"] * 8, "second": second})

    p_value, normal = Shapiro(df)

    expected = min(stats.shapiro(first).pvalue, stats.shapiro(second).pvalue)
    assert p_value == pytest.approx(expected)
    assert normal == int(expected > 0.05)


def test_shapiro_reports_each_measurement_and_sample_count():
    df = pd.DataFrame(
        {"first": [1.0, 2.0, 3.0, 4.0], "second": [1.0, 2.0, np.nan, 4.0]},
    )

    actual = shapiro_results(df)

    assert actual.index.tolist() == ["first", "second"]
    assert actual.loc["first", "n"] == 4
    assert actual.loc["second", "n"] == 3
    assert actual.loc["first", "p-value"] == pytest.approx(
        stats.shapiro([1.0, 2.0, 3.0, 4.0]).pvalue,
    )


def test_shapiro_rejects_too_few_usable_observations():
    df = pd.DataFrame({"value": [1.0, 2.0, np.nan]})
    p_value, normal = Shapiro(df)
    assert np.isnan(p_value)
    assert normal == 0


def test_shapiro_does_not_call_constant_data_normal():
    p_value, normal = Shapiro(pd.DataFrame({"value": [2.0, 2.0, 2.0, 2.0]}))
    assert np.isnan(p_value)
    assert normal == 0


def test_significance_ignores_missing_p_values():
    df = pd.DataFrame({"FDR": [0.01, np.nan, 0.2]}, index=["a", "b", "c"])
    assert stat_significant(df).tolist() == ["a"]


def test_fdr_correction_controls_significance_and_venn_input(monkeypatch):
    monkeypatch.setattr(statistics_module.st, "markdown", lambda *args: None)
    shown = []
    monkeypatch.setattr(
        statistics_module,
        "result",
        lambda table: shown.append(table.copy()),
    )
    monkeypatch.setattr(
        statistics_module,
        "Mann_Whitney",
        lambda first, second, table: table.assign(
            **{"p-value": [0.001, 0.02, 0.049, 0.9, np.nan]},
        ),
    )
    table = result_frame("a", "b", "c", "d", "missing")

    _, significant = perform_test(
        "Mann–Whitney U test",
        pd.DataFrame(),
        pd.DataFrame(),
        0,
        table,
    )

    assert significant.tolist() == ["a", "b"]
    assert shown[0]["FDR"].iloc[:4].to_numpy(dtype=float) == pytest.approx(
        [0.004, 0.04, 0.049 * 4 / 3, 0.9],
    )
    assert pd.isna(shown[0].loc["missing", "FDR"])


@pytest.mark.parametrize(
    "test_name",
    ["Student's t-test ", "Mann–Whitney U test", "Kolmogorov–Smirnov test"],
)
def test_offered_two_group_tests_dispatch(test_name, monkeypatch):
    monkeypatch.setattr(statistics_module.st, "markdown", lambda *args: None)
    monkeypatch.setattr(statistics_module.st, "write", lambda *args: None)
    shown = []
    monkeypatch.setattr(
        statistics_module,
        "result",
        lambda table: shown.append(table.copy()),
    )
    first = pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0]})
    second = pd.DataFrame({"value": [2.0, 3.0, 4.0, 5.0]})

    name, significant = perform_test(
        test_name,
        first,
        second,
        0,
        result_frame("value"),
    )

    assert name == test_name
    assert isinstance(significant, np.ndarray)
    assert "FDR" in shown[0].columns


def test_unknown_test_is_rejected():
    with pytest.raises(ValueError, match="Unsupported statistical test"):
        perform_test("ANOVA", pd.DataFrame(), pd.DataFrame(), 0, result_frame())
