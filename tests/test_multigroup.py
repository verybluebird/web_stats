import numpy as np
import pandas as pd
import pytest
from scipy import stats

from web_stats.multigroup import feature_tests, permanova, venn_feature_sets


def three_group_data():
    return pd.DataFrame(
        {
            "Group": ["A"] * 4 + ["B"] * 4 + ["C"] * 4,
            "signal": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "noise": [1, 3, 2, 4] * 3,
            "missing": [np.nan] * 4 + [1, 2, 3, 4] * 2,
        },
    )


@pytest.mark.parametrize(
    "method,scipy_test",
    [
        ("ANOVA", stats.f_oneway),
        ("Kruskal–Wallis", stats.kruskal),
    ],
)
def test_feature_tests_match_scipy_and_adjust_fdr(method, scipy_test):
    df = three_group_data()
    table = feature_tests(df, ["A", "B", "C"], method)
    parts = [df.loc[df.Group.eq(group), "signal"] for group in ("A", "B", "C")]

    assert table.loc["signal", "statistic"] == pytest.approx(
        scipy_test(*parts).statistic,
    )
    assert table.loc["signal", "p-value"] == pytest.approx(scipy_test(*parts).pvalue)
    assert table.loc["signal", "FDR"] == pytest.approx(
        min(table.loc["signal", "p-value"] * 2, 1),
    )
    assert pd.isna(table.loc["missing", "FDR"])


def test_permanova_statistic_matches_between_and_within_sums_of_squares():
    df = pd.DataFrame(
        {
            "Group": ["A", "A", "B", "B", "C", "C"],
            "first": [0, 0, 1, 1, 2, 2],
            "second": [0, 1, 0, 1, 0, 1],
        },
    )
    result = permanova(df, ["A", "B", "C"], permutations=99, random_state=4)

    assert result["pseudo-F"] == pytest.approx(1.5)
    assert result["R²"] == pytest.approx(0.5)
    assert 0 < result["p-value"] <= 1
    assert result == permanova(df, ["A", "B", "C"], permutations=99, random_state=4)


def test_permanova_rejects_missing_measurements():
    df = three_group_data()
    with pytest.raises(ValueError, match="complete finite"):
        permanova(df, ["A", "B", "C"])


def test_venn_uses_only_fdr_significant_features_from_both_feature_tests():
    anova = pd.DataFrame(
        {"p-value": [0.001, 0.001, 0.01], "FDR": [0.003, 0.04, 0.08]},
        index=["shared", "anova_only", "raw_only"],
    )
    kruskal = pd.DataFrame(
        {"p-value": [0.002, 0.002, 0.01], "FDR": [0.006, 0.07, 0.03]},
        index=["shared", "not_significant", "kruskal_only"],
    )
    results = [
        ("ANOVA", anova, None),
        ("PERMANOVA", {"p-value": 0.01}, None),
        ("Kruskal–Wallis", kruskal, None),
    ]

    pairs = venn_feature_sets(results)

    assert pairs[0][0] == "ANOVA"
    assert pairs[0][1].tolist() == ["shared", "anova_only"]
    assert pairs[1][0] == "Kruskal–Wallis"
    assert pairs[1][1].tolist() == ["shared", "kruskal_only"]
    assert venn_feature_sets(results[:2]) == []
