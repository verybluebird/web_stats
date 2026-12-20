"""Statistical calculations and their Streamlit presentation helpers."""

import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from web_stats.interface import result
from web_stats.plots.urf import benjamini_hochberg

METADATA_COLUMNS = {"Sample", "Group", "Replicate", "Unnamed: 0", "Injection order"}


def measurement_columns(df):
    columns = [column for column in df.columns if column not in METADATA_COLUMNS]
    if not columns:
        raise ValueError("No measurement columns found")
    non_numeric = [
        column for column in columns if not pd.api.types.is_numeric_dtype(df[column])
    ]
    if non_numeric:
        raise ValueError(
            "Measurement columns must be numeric: " + ", ".join(non_numeric),
        )
    return columns


def finite_values(series):
    """Return usable observations without missing or infinite values."""
    values = series.dropna().to_numpy(dtype=float)
    return values[np.isfinite(values)]


def stat_significant(test_df):
    fdr_values = pd.to_numeric(test_df["FDR"], errors="coerce")
    return test_df.index[fdr_values < 0.05].to_numpy()


def T_Test(sub_df1, sub_df2, test_df):
    """Two-sided Student independent-samples t test for each measurement."""
    for column in measurement_columns(sub_df1):
        a = finite_values(sub_df1[column])
        b = finite_values(sub_df2[column])
        test_df.loc[column, "p-value"] = (
            stats.ttest_ind(a, b, equal_var=True).pvalue
            if len(a) >= 2 and len(b) >= 2 and (np.var(a) > 0 or np.var(b) > 0)
            else np.nan
        )
    return test_df


def Mann_Whitney(sub_df1, sub_df2, test_df):
    for column in measurement_columns(sub_df1):
        a = finite_values(sub_df1[column])
        b = finite_values(sub_df2[column])
        test_df.loc[column, "p-value"] = (
            stats.mannwhitneyu(a, b, method="auto").pvalue
            if len(a) and len(b)
            else np.nan
        )
    return test_df


def Mann_Whitney_U(sub_df1, sub_df2, test_df):
    """Compatibility alias for the original function name."""
    return Mann_Whitney(sub_df1, sub_df2, test_df)


def Kolmogorov(sub_df1, sub_df2, test_df):
    """Two-sample Kolmogorov–Smirnov test for each measurement."""
    for column in measurement_columns(sub_df1):
        a = finite_values(sub_df1[column])
        b = finite_values(sub_df2[column])
        test_df.loc[column, "p-value"] = (
            stats.ks_2samp(a, b).pvalue if len(a) and len(b) else np.nan
        )
    return test_df


def shapiro_results(sub_df1):
    """Return the Shapiro p-value and usable sample count per measurement."""
    rows = {}
    for column in measurement_columns(sub_df1):
        values = finite_values(sub_df1[column])
        p_value = (
            stats.shapiro(values).pvalue
            if len(values) >= 3 and np.ptp(values) > 0
            else np.nan
        )
        rows[column] = {"n": len(values), "p-value": p_value}
    return pd.DataFrame.from_dict(rows, orient="index")


def Shapiro(sub_df1):
    """Return the lowest usable Shapiro p-value and an overall normality flag."""
    p_values = shapiro_results(sub_df1)["p-value"]
    valid = p_values.dropna()
    normal = int(len(valid) == len(p_values) and (valid > 0.05).all())
    return (valid.min() if not valid.empty else np.nan), normal


def perform_test(test, sub_df1, sub_df2, normal, test_df, show_result=True):
    if test == "Student's t-test ":
        st.markdown("*Performing Student's t-test.*")
        st.markdown("*Testing for normality.*")
        _, normal1 = Shapiro(sub_df1)
        _, normal2 = Shapiro(sub_df2)
        if normal1 == 0 or normal2 == 0:
            st.write("Normality could not be established for every measurement.")
        else:
            st.write("No normality violation detected by Shapiro–Wilk.")
        test_df = T_Test(sub_df1, sub_df2, test_df)
    elif test == "Mann–Whitney U test":
        st.markdown("*Performing Mann–Whitney U test.*")
        test_df = Mann_Whitney(sub_df1, sub_df2, test_df)
    elif test == "Kolmogorov–Smirnov test":
        st.markdown("*Performing Kolmogorov–Smirnov test.*")
        test_df = Kolmogorov(sub_df1, sub_df2, test_df)
    else:
        raise ValueError(f"Unsupported statistical test: {test}")
    p_values = pd.to_numeric(test_df["p-value"], errors="coerce")
    test_df["FDR"] = benjamini_hochberg(p_values.to_numpy())
    if show_result:
        result(test_df)
    return test, stat_significant(test_df)


def normality(sub_df1, normal):
    st.write("Testing for normality.")
    if normal == 0:
        st.write("Normality could not be established for every measurement.")
    else:
        st.write("No normality violation detected by Shapiro–Wilk.")
    st.dataframe(shapiro_results(sub_df1))
