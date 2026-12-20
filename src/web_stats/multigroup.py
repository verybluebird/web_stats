"""Feature-wise and global tests for three or more independent groups."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

from web_stats.plots.urf import benjamini_hochberg
from web_stats.statistics import finite_values, measurement_columns, stat_significant


def venn_feature_sets(results):
    """Return the two FDR-significant feature lists for the multi-group Venn plot."""
    wanted = {"ANOVA", "Kruskal–Wallis"}
    pairs = [
        (name, stat_significant(table))
        for name, table, error in results
        if name in wanted and error is None
    ]
    return pairs if len(pairs) == 2 else []


def feature_tests(df, groups, method):
    """Test each measurement across selected groups and apply BH within this test."""
    if len(groups) < 3:
        raise ValueError("Select at least three groups")
    if method not in ("ANOVA", "Kruskal–Wallis"):
        raise ValueError(f"Unsupported multi-group test: {method}")
    subsets = [df.loc[df["Group"] == group] for group in groups]
    rows = {}
    for column in measurement_columns(df):
        values = [finite_values(subset[column]) for subset in subsets]
        if any(len(part) < 2 for part in values) or np.ptp(np.concatenate(values)) == 0:
            statistic, p_value = np.nan, np.nan
        elif method == "ANOVA":
            tested = stats.f_oneway(*values)
            statistic, p_value = tested.statistic, tested.pvalue
        else:
            tested = stats.kruskal(*values)
            statistic, p_value = tested.statistic, tested.pvalue
        rows[column] = {"statistic": statistic, "p-value": p_value}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["FDR"] = benjamini_hochberg(table["p-value"].to_numpy(dtype=float))
    return table


def permanova(df, groups, permutations=999, random_state=0):
    """One-factor Euclidean PERMANOVA on standardized measurements."""
    if len(groups) < 3:
        raise ValueError("Select at least three groups")
    if permutations < 1:
        raise ValueError("Use at least one permutation")
    selected = df.loc[df["Group"].isin(groups)]
    labels = selected["Group"].to_numpy()
    if any(np.sum(labels == group) < 2 for group in groups):
        raise ValueError("PERMANOVA needs at least two samples in each group")
    values = selected[measurement_columns(selected)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(
            "PERMANOVA needs complete finite measurements; fill missing values first",
        )
    varying = np.ptp(values, axis=0) > 0
    if not varying.any():
        raise ValueError("PERMANOVA needs varying measurements")
    values = StandardScaler().fit_transform(values[:, varying])
    total_ss = float(np.sum((values - values.mean(axis=0)) ** 2))
    n, g = len(labels), len(groups)

    def pseudo_f(grouping):
        between_ss = sum(
            np.sum(grouping == group)
            * np.sum(
                (values[grouping == group].mean(axis=0) - values.mean(axis=0)) ** 2,
            )
            for group in groups
        )
        within_ss = max(total_ss - between_ss, 0.0)
        statistic = (
            (between_ss / (g - 1)) / (within_ss / (n - g)) if within_ss > 0 else np.inf
        )
        return statistic, between_ss / total_ss

    observed, r_squared = pseudo_f(labels)
    rng = np.random.default_rng(random_state)
    exceedances = sum(
        pseudo_f(rng.permutation(labels))[0] >= observed for _ in range(permutations)
    )
    return {
        "pseudo-F": observed,
        "R²": r_squared,
        "p-value": (exceedances + 1) / (permutations + 1),
        "permutations": permutations,
        "samples": n,
        "measurements": int(varying.sum()),
    }
