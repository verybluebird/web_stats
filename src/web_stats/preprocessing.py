import re

import pandas as pd
import numpy as np
from scipy.interpolate import UnivariateSpline
import streamlit as st
from pathlib import Path
from web_stats.statistics import METADATA_COLUMNS, measurement_columns
from web_stats.paths import output_path

global df

# Text that the instrument software appends to measurement column names.
COLUMN_SUFFIXES = (" Min Quantification",)
# Chromatography tag at the end of sample names, e.g. "B_9 (1) (RP)" or "QC-0 (HILIC_MRM)".
MODES = ("RP", "HILIC")
_MODE_TAG = re.compile(r"\s*\(\s*(?P<tag>(?:RP|HILIC)(?:_MRM)?)\s*\)", re.IGNORECASE)


SELECTABLE_OPERATIONS = (
    "Clean",
    "Drop N/A columns",
    "QC detection rate filter",
    "QC CV filter",
    "QC spline drift correction",
    "Fill N/A with median",
    "PQN normalization",
    "Log transformation",
    "Pareto scaling",
    "Auto scaling",
    "Cap outliers (IQR)",
    "Z-normalization",
    "1-normalization",
)


# Removing the outliers
def removeOutliers(data, col):
    # print('data col', data[col])

    Q3 = np.quantile(data[col], 0.75)
    Q1 = np.quantile(data[col], 0.25)
    IQR = Q3 - Q1

    print("IQR value for column %s is: %s" % (col, IQR))

    global filtered_data
    df_cleaned_capped = data.copy()

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Cap values below the lower bound to the lower bound
    # df_cleaned_capped[col] = np.where(
    #     df_cleaned_capped[col] < lower_bound,
    #     lower_bound,
    #     df_cleaned_capped[col]
    # )
    for i in range(df_cleaned_capped[col].size):
        x = df_cleaned_capped[col][i]
        if x > upper_bound:
            df_cleaned_capped[col][i] = upper_bound
            print(
                "In col:",
                col,
                "upper outlier is:",
                x,
                "changed to",
                df_cleaned_capped[col][i],
            )
        elif x < lower_bound:
            df_cleaned_capped[col][i] = lower_bound
            print(
                "In col:",
                col,
                "lower outlier is:",
                x,
                "changed to",
                df_cleaned_capped[col][i],
            )

    # Cap values above the upper bound to the upper bound
    # df_cleaned_capped[col] = np.where(
    #     df_cleaned_capped[col] > upper_bound,
    #     upper_bound,
    #     df_cleaned_capped[col]
    # )

    filtered_data = df_cleaned_capped


# z-normalization
def normalizeDf(z_scaled, skipped=None):
    for column in measurement_columns(z_scaled):
        scale = z_scaled[column].std()
        if pd.isna(scale) or scale == 0:
            if skipped is not None:
                skipped.append(column)
            continue
        z_scaled[column] = (z_scaled[column] - z_scaled[column].mean()) / scale
    return z_scaled


# min-max normalization
def normalizeDf_1(df_min_max_scaled, skipped=None):
    for column in measurement_columns(df_min_max_scaled):
        scale = df_min_max_scaled[column].max() - df_min_max_scaled[column].min()
        if pd.isna(scale) or scale == 0:
            if skipped is not None:
                skipped.append(column)
            continue
        df_min_max_scaled[column] = (
            df_min_max_scaled[column] - df_min_max_scaled[column].min()
        ) / scale
    return df_min_max_scaled


def renameCols(z_scaled):
    # Prepare for Metaboanalyst
    z_scaled.rename(columns={"Replicate": "Sample"}, inplace=True)
    z_scaled.insert(1, "Group", z_scaled["Sample"].str.split(" "))
    z_scaled["Group"] = z_scaled["Group"].map(lambda x: x[0])
    return z_scaled


def prepareDf(df, outputFile1, outputFile2):
    # Drop N/A columns
    df = df.dropna(axis=1, how="all")

    df = df.astype(str)

    # Delete unnecessary symbols
    for col in df.columns:
        df.rename(columns={col: col.removesuffix(" Min Quantification")}, inplace=True)

    # Delete unnecessary symbols
    for molecule in df:
        # print(molecule)
        if molecule != "Replicate":
            df[molecule] = df[molecule].str.replace(",", ".")
            df[molecule] = df[molecule].map(lambda x: x.lstrip(r"NormalizedArea: "))
            df[molecule] = df[molecule].map(lambda x: x[:9])
        else:
            df[molecule] = df[molecule].map(lambda x: x.rstrip(r" (HILIC_MRM)"))
            df[molecule] = df[molecule].map(lambda x: x.rstrip(r" (RP_MRM)"))
            df[molecule] = df[molecule].map(lambda x: x.lstrip(r"#"))
            df[molecule] = df[molecule].map(lambda x: str(x).replace(r"-", r" ("))
            df[molecule] = df[molecule].map(lambda x: x + r")")

    # print("df", df.describe())
    # Удаление QC
    df = df.loc[df["Replicate"].str[:6] != "LP (QC"]
    df = df.loc[df["Replicate"].str[:5] != "LP (1"]

    # print("df", df.describe())
    # print("df1", df1.describe())

    # Заполнение N/A медианой
    for molecule in df:
        if molecule != "Replicate":
            # print(molecule)
            df[molecule] = df[molecule].astype(float)
            # print(df[molecule].median())
            df[molecule] = df[molecule].fillna(df[molecule].median())

    print("Shape of data after outlier removal is: ", df.shape)

    # Удаление выбросов
    for i in df.columns[1:]:
        # print(i, 'original data', df[i])
        if i == df.columns[1]:
            removeOutliers(df, i)
        else:
            # print(i, 'filtered_data', filtered_data[i])
            if filtered_data[i].size != 0:
                removeOutliers(filtered_data, i)
            else:
                print("filtered_data[", i, "] size is 0")

    # Assigning filtered data back to our original variable
    df = filtered_data
    df = df.sort_values("Replicate")
    print("Shape of data after outlier removal is: ", df.shape)

    df.to_csv(outputFile1, sep=";")
    z_scaled = df.copy()
    z_scaled = normalizeDf(z_scaled)
    z_scaled = renameCols(z_scaled)

    # Save to file
    z_scaled.to_csv(outputFile2, sep=";", index=False)


def selectTwoGroups(df, gr1_name, gr2_name):
    df1 = df.loc[df["Group"] == gr1_name]
    df2 = df.loc[df["Group"] == gr2_name]

    df_res = pd.concat([df1, df2])
    return df_res


def detect_mode(samples):
    """Return "RP", "HILIC" or None according to the tags in raw sample names."""
    tags = (
        pd.Series(samples, dtype="string")
        .str.extractall(_MODE_TAG)["tag"]
        .str.upper()
        .map(lambda tag: "HILIC" if tag.startswith("HILIC") else "RP")
    )
    found = set(tags)
    if len(found) > 1:
        raise ValueError("Sample names mix RP and HILIC tags")
    return found.pop() if found else None


def _strip_column_suffixes(column):
    for suffix in COLUMN_SUFFIXES:
        column = column.removesuffix(suffix)
    return column


def clean_dataframe(df, mode=None):
    """Reshape an RP or HILIC export into Sample, Group, and measurement columns.

    If mode ("RP" or "HILIC") is given, the sample-name tags must not belong to the
    other mode; files without any tag (already cleaned CSVs) are accepted.
    """
    if mode is not None:
        mode = str(mode).upper()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")

    cleaned = df.copy()
    renamed = [_strip_column_suffixes(column) for column in cleaned.columns]
    if len(renamed) != len(set(renamed)):
        raise ValueError("Cleaning would create duplicate measurement column names")
    cleaned.columns = renamed

    if "Replicate" in cleaned.columns:
        if "Sample" in cleaned.columns:
            raise ValueError("Input has both Sample and Replicate columns")
        cleaned = cleaned.rename(columns={"Replicate": "Sample"})
    if "Sample" not in cleaned.columns:
        raise ValueError("Input needs a Sample or Replicate column")

    raw_samples = cleaned["Sample"].astype("string")
    found = detect_mode(raw_samples)
    if mode is not None and found not in (None, mode):
        raise ValueError(
            f"Expected {mode} samples, but the sample names are tagged {found}",
        )

    cleaned["Sample"] = (
        raw_samples.str.replace(
            r"(?i)^(QC[-_]\s*\d+)\s*\(\s*(?:RP|HILIC)(?:_MRM)?\s*\)\d+$",
            r"\1",
            regex=True,
        )
        .str.replace(_MODE_TAG, "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.replace(r"(?i)^QC[-_]\s*(\d+)$", r"QC-\1", regex=True)
    )
    if "Group" not in cleaned.columns:
        sample = cleaned["Sample"]
        qc = sample.str.fullmatch(r"QC[-_]\d+", na=False)
        numbered = sample.str.contains(r"\s+\(\d+\)$", regex=True, na=False)
        numeric_group_replicate = sample.str.fullmatch(r"\d+-\d+", na=False)
        invalid = ~(qc | numbered | numeric_group_replicate)
        if invalid.any():
            examples = sample[invalid].head(3).tolist()
            raise ValueError(f"Cannot derive Group from Sample: {examples}")
        group = sample.str.replace(r"\s+\(\d+\)$", "", regex=True).str.strip()
        group = group.mask(
            numeric_group_replicate,
            sample.str.extract(r"^(\d+)-\d+$", expand=False),
        )
        cleaned["Group"] = group.mask(qc, "QC")

    for column in cleaned.columns:
        if column not in METADATA_COLUMNS and not pd.api.types.is_numeric_dtype(
            cleaned[column],
        ):
            cleaned[column] = (
                cleaned[column]
                .astype("string")
                .str.replace(r"^\s*Normalized Area:\s*", "", regex=True)
                .str.replace(r"\s+\(Transition .+ is truncated\)$", "", regex=True)
            )

    measurements = [
        column for column in cleaned.columns if column not in METADATA_COLUMNS
    ]
    metadata = [
        column
        for column in cleaned.columns
        if column in METADATA_COLUMNS and column not in {"Sample", "Group"}
    ]
    return cleaned.loc[:, ["Sample", "Group", *metadata, *measurements]]


def merge_injection_order(source, order_file):
    """Match an order CSV to already cleaned Sample names exactly."""
    if "Sample" not in source or "Sample" not in order_file:
        raise ValueError("Both dataframes need a Sample column")
    if "Injection order" not in order_file:
        raise ValueError("Injection-order CSV needs an Injection order column")
    if "Injection order" in source:
        raise ValueError("Measurement CSV already has an Injection order column")
    left = source["Sample"].astype("string")
    right = order_file["Sample"].astype("string")
    if (
        left.isna().any()
        or right.isna().any()
        or left.str.strip().eq("").any()
        or right.str.strip().eq("").any()
    ):
        raise ValueError("Sample names cannot be blank")
    if left.duplicated().any() or right.duplicated().any():
        raise ValueError("Sample names must be unique in both CSV files")
    if set(left) != set(right):
        missing = sorted(set(left) - set(right))
        extra = sorted(set(right) - set(left))
        raise ValueError(
            f"Injection-order sample mismatch: missing {missing[:5]}; extra {extra[:5]}",
        )
    order = pd.to_numeric(order_file["Injection order"], errors="coerce")
    if not np.isfinite(order.to_numpy(dtype=float)).all() or order.duplicated().any():
        raise ValueError(
            "Injection order must contain a unique finite number for every sample",
        )
    lookup = pd.Series(order.to_numpy(), index=right.to_numpy())
    merged = source.copy()
    merged.insert(len(merged.columns), "Injection order", left.map(lookup).to_numpy())
    return merged


def filter_qc_detection_rate(df, columns, threshold):
    """Keep measurements detected in at least the chosen fraction of QC rows."""
    if threshold is None or not np.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("Enter a QC detection rate between 0 and 100 percent")
    if "Group" not in df.columns:
        raise ValueError(
            "QC detection filtering needs a Group column; select Clean first",
        )
    qc_rows = df["Group"].astype("string").str.strip().str.upper().eq("QC")
    qc_count = int(qc_rows.sum())
    if qc_count == 0:
        raise ValueError("QC detection filtering needs QC rows")

    removed = []
    for column in columns:
        detected = int(df.loc[qc_rows, column].notna().sum())
        rate = detected / qc_count * 100
        if rate < threshold:
            removed.append(
                {
                    "Feature": column,
                    "Detected QC rows": detected,
                    "QC detection rate (%)": rate,
                },
            )
    if len(removed) == len(columns):
        raise ValueError(
            "QC detection filter removed all measurements; choose a different threshold",
        )
    filtered = df.drop(columns=[item["Feature"] for item in removed])
    return filtered, removed, qc_count


def filter_qc_cv(df, columns, threshold):
    """Remove measurements whose QC sample CV exceeds the chosen percentage."""
    if threshold is None or not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Enter a non-negative QC CV percentage before filtering")
    if "Group" not in df.columns:
        raise ValueError("QC CV filtering needs a Group column; select Clean first")
    qc_rows = df["Group"].astype("string").str.strip().str.upper().eq("QC")
    qc_count = int(qc_rows.sum())
    if qc_count < 2:
        raise ValueError("QC CV filtering needs at least two QC rows")

    removed = []
    above_threshold = 0
    undefined_cv = 0
    for column in columns:
        values = df.loc[qc_rows, column].dropna()
        mean = values.mean()
        if len(values) < 2 or not np.isfinite(mean) or mean <= 0:
            removed.append({"Feature": column, "QC CV (%)": np.nan})
            undefined_cv += 1
            continue
        cv = values.std(ddof=1) / mean * 100
        if not np.isfinite(cv):
            removed.append({"Feature": column, "QC CV (%)": np.nan})
            undefined_cv += 1
        elif cv > threshold:
            removed.append({"Feature": column, "QC CV (%)": cv})
            above_threshold += 1

    if len(removed) == len(columns):
        raise ValueError(
            "QC CV filter removed all measurements; choose a different threshold",
        )
    filtered = df.drop(columns=[item["Feature"] for item in removed])
    return filtered, removed, qc_count, above_threshold, undefined_cv


def _qc_spline_trend(x, y, positions):
    """Select a cubic smoothing spline by leave-one-QC-out prediction error."""
    x_min, x_range = x.min(), x.max() - x.min()
    scaled_x = (x - x_min) / x_range
    variance = max(float(np.var(y)), 1e-8)
    candidates = len(x) * variance * np.array([0, 0.001, 0.01, 0.1, 1, 10])
    best_error, best_smoothing = np.inf, None
    for smoothing in candidates:
        errors = []
        for held_out in range(len(x)):
            keep = np.arange(len(x)) != held_out
            spline = UnivariateSpline(scaled_x[keep], y[keep], k=3, s=smoothing)
            errors.append((float(spline(scaled_x[held_out])) - y[held_out]) ** 2)
        error = float(np.mean(errors))
        if np.isfinite(error) and error < best_error:
            best_error, best_smoothing = error, smoothing
    if best_smoothing is None:
        raise ValueError("Could not fit a stable QC smoothing spline")
    spline = UnivariateSpline(scaled_x, y, k=3, s=best_smoothing)
    # Avoid extrapolating beyond the first and last QC injections.
    positions = np.clip(positions, x.min(), x.max())
    return spline((positions - x_min) / x_range)


def correct_qc_drift(df, columns):
    """Fit QC splines in log space, correct additively, then exponentiate."""
    if "Injection order" not in df or "Group" not in df:
        raise ValueError("QC spline correction needs Group and Injection order columns")
    order = pd.to_numeric(df["Injection order"], errors="coerce")
    if order.isna().any() or order.duplicated().any():
        raise ValueError("Injection order must contain a unique number for every row")
    qc = df["Group"].astype("string").str.upper().eq("QC")
    if qc.sum() < 5:
        raise ValueError("QC spline correction needs at least five QC injections")
    corrected = df.copy()
    for column in columns:
        if (df[column].dropna() < 0).any():
            raise ValueError(f"{column}: QC spline correction needs nonnegative values")
        values = df[column].mask(df[column].eq(0), 1.1)
        valid = qc & values.notna()
        if valid.sum() < 5:
            raise ValueError(
                f"{column}: QC spline correction needs five usable QC values",
            )
        x = order[valid].to_numpy(dtype=float)
        y = np.log(values[valid].to_numpy(dtype=float))
        sort = np.argsort(x)
        trend = _qc_spline_trend(x[sort], y[sort], order.to_numpy(dtype=float))
        corrected[column] = np.exp(np.log(values) + y.mean() - trend)
    return corrected


def pqn_normalize(df, columns):
    """Divide each sample by its median quotient to the QC reference spectrum."""
    qc = df["Group"].astype("string").str.upper().eq("QC") if "Group" in df else None
    if qc is None or not qc.any():
        raise ValueError("PQN needs QC rows for its reference spectrum")
    reference = df.loc[qc, columns].median()
    usable = reference.notna() & (reference > 0)
    if not usable.any():
        raise ValueError("PQN needs positive QC reference values")
    quotients = df.loc[:, reference.index[usable]].div(reference[usable], axis=1)
    quotients = quotients.where(quotients > 0)
    factors = quotients.median(axis=1)
    if factors.isna().any() or (factors <= 0).any():
        raise ValueError("PQN needs at least one positive quotient per sample")
    result = df.copy()
    result.loc[:, columns] = result.loc[:, columns].div(factors, axis=0)
    return result


def preprocess_data(
    df,
    perform_operations,
    reports=None,
    report_details=None,
    qc_cv_threshold=None,
    qc_detection_threshold=None,
    missing_value=None,
    injection_order_df=None,
):
    """Apply selected operations to measurements in a fixed order."""
    if reports is None:
        reports = []
    if report_details is None:
        report_details = {}
    selected = set(perform_operations)
    supported = set(SELECTABLE_OPERATIONS) | {"Remove outliers"}
    unknown = selected - supported
    if unknown:
        raise ValueError(f"Unknown preprocessing operations: {sorted(unknown)}")

    prepared = clean_dataframe(df) if "Clean" in selected else df.copy()
    if injection_order_df is not None:
        prepared = merge_injection_order(prepared, injection_order_df)
    columns = [column for column in prepared.columns if column not in METADATA_COLUMNS]
    if not columns:
        raise ValueError("No measurement columns found")
    notices = []
    invalid_total = 0
    invalid_by_column = {}

    # Convert measurements before missing-value and scaling operations.
    for column in columns:
        original = prepared[column]
        text = original.astype("string").str.strip().str.replace(",", ".", regex=False)
        converted = (
            pd.to_numeric(text, errors="coerce")
            .astype(float)
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
        )
        invalid = int(
            (original.notna() & text.ne("").fillna(False) & converted.isna()).sum(),
        )
        if invalid:
            invalid_by_column[column] = invalid
            invalid_total += invalid
        prepared[column] = converted

        if missing_value is not None:
            prepared[column] = prepared[column].mask(prepared[column].eq(missing_value))

    if "Clean" in selected:
        renamed = sum(_strip_column_suffixes(column) != column for column in df.columns)
        qc_rows = int(prepared["Group"].eq("QC").sum())
        reports.append(
            f"Clean: {len(prepared)} rows ({qc_rows} QC), {len(columns)} measurements; "
            f"{renamed} columns renamed, {invalid_total} values could not be converted.",
        )
    else:
        reports.append(
            f"Numeric conversion: {len(columns)} measurements checked; "
            f"{invalid_total} values could not be converted.",
        )

    if "Drop N/A columns" in selected:
        empty = [column for column in columns if prepared[column].isna().all()]
        prepared = prepared.drop(columns=empty)
        report_details["removed_features"] = empty
        reports.append(
            f"Drop N/A columns: {len(empty)} entirely empty measurements removed.",
        )
        columns = [column for column in columns if column not in empty]
        if not columns:
            raise ValueError("No measurements remain after dropping empty columns")

    if "QC detection rate filter" in selected:
        prepared, removed, qc_count = filter_qc_detection_rate(
            prepared,
            columns,
            qc_detection_threshold,
        )
        report_details["qc_detection_filtered_features"] = removed
        columns = [column for column in columns if column in prepared.columns]
        reports.append(
            f"QC detection rate filter ({qc_detection_threshold:g}%): "
            f"{len(columns)} measurements kept; {len(removed)} below threshold; "
            f"{qc_count} QC rows used.",
        )

    if "QC spline drift correction" in selected:
        prepared = correct_qc_drift(prepared, columns)
        reports.append(
            f"QC spline drift correction: {len(columns)} measurements corrected in log space.",
        )

    if "QC CV filter" in selected:
        prepared, removed, qc_count, above, undefined = filter_qc_cv(
            prepared,
            columns,
            qc_cv_threshold,
        )
        report_details["qc_filtered_features"] = removed
        columns = [column for column in columns if column in prepared.columns]
        reports.append(
            f"QC CV filter ({qc_cv_threshold:g}%): {len(columns)} measurements kept; "
            f"{above} above threshold, {undefined} without valid QC CV; "
            f"{qc_count} QC rows used.",
        )

    for column in columns:
        invalid = invalid_by_column.get(column, 0)
        if invalid:
            notices.append(
                f"{column}: {invalid} value(s) could not be converted to numbers.",
            )

    if "Fill N/A with median" in selected:
        filled_values = 0
        affected_columns = 0
        for column in columns:
            missing = int(prepared[column].isna().sum())
            median = prepared[column].median()
            if pd.notna(median):
                prepared[column] = prepared[column].fillna(median)
                filled_values += missing
                affected_columns += int(missing > 0)
        reports.append(
            f"Fill N/A with median: {filled_values} values filled "
            f"across {affected_columns} measurements.",
        )

    if "Remove outliers" in selected or "Cap outliers (IQR)" in selected:
        capped_values = 0
        affected_columns = 0
        for column in columns:
            values = prepared[column].dropna()
            if values.empty:
                continue
            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1
            capped = prepared[column].clip(
                lower=q1 - 1.5 * iqr,
                upper=q3 + 1.5 * iqr,
            )
            changed = int(
                (prepared[column].notna() & (prepared[column] != capped)).sum(),
            )
            capped_values += changed
            affected_columns += int(changed > 0)
            prepared[column] = capped
        reports.append(
            f"Cap outliers (IQR): {capped_values} values capped "
            f"across {affected_columns} measurements.",
        )

    if "PQN normalization" in selected:
        prepared = pqn_normalize(prepared, columns)
        reports.append(
            "PQN normalization: sample median quotients applied using QC reference.",
        )

    if "Log transformation" in selected:
        for column in columns:
            if (prepared[column].dropna() <= 0).any():
                raise ValueError(f"{column}: log transformation needs positive values")
            prepared[column] = np.log2(prepared[column])
        reports.append("Log transformation: log2 applied to measurements.")

    for operation, power in (("Pareto scaling", 0.5), ("Auto scaling", 1.0)):
        if operation in selected:
            if (
                "Z-normalization" in selected
                or "1-normalization" in selected
                or (operation == "Pareto scaling" and "Auto scaling" in selected)
            ):
                raise ValueError("Select only one scaling method")
            skipped = []
            for column in columns:
                scale = prepared[column].std()
                if pd.isna(scale) or scale == 0:
                    skipped.append(column)
                    continue
                prepared[column] = (
                    prepared[column] - prepared[column].mean()
                ) / scale**power
            reports.append(
                f"{operation}: {len(columns) - len(skipped)} measurements scaled; {len(skipped)} skipped.",
            )
            if skipped:
                notices.append(
                    f"{operation} skipped constant measurements: " + ", ".join(skipped),
                )

    if "Z-normalization" in selected:
        skipped = []
        prepared = normalizeDf(prepared, skipped)
        if skipped:
            notices.append(
                "Z-normalization skipped constant or undersized measurements: "
                + ", ".join(skipped),
            )
        reports.append(
            f"Z-normalization: {len(columns) - len(skipped)} measurements scaled; "
            f"{len(skipped)} skipped.",
        )

    if "1-normalization" in selected:
        skipped = []
        prepared = normalizeDf_1(prepared, skipped)
        if skipped:
            notices.append(
                "1-normalization skipped constant measurements: " + ", ".join(skipped),
            )
        reports.append(
            f"1-normalization: {len(columns) - len(skipped)} measurements scaled; "
            f"{len(skipped)} skipped.",
        )

    return prepared, notices


def prepare_df(
    df,
    perform_operations,
    source_filename="df.csv",
    qc_cv_threshold=None,
    qc_detection_threshold=None,
    missing_value=None,
    injection_order_df=None,
):
    reports = []
    report_details = {}
    prepared, notices = preprocess_data(
        df,
        perform_operations,
        reports,
        report_details,
        qc_cv_threshold,
        qc_detection_threshold,
        missing_value,
        injection_order_df,
    )
    st.markdown("**Preparation report**")
    for report in reports:
        st.write(report)
        if report.startswith("Drop N/A columns:") and report_details.get(
            "removed_features",
        ):
            with st.expander("Show removed features", expanded=False):
                st.write(report_details["removed_features"])
        if report.startswith("QC detection rate filter") and report_details.get(
            "qc_detection_filtered_features",
        ):
            with st.expander("Show QC detection-filtered features", expanded=False):
                st.dataframe(
                    pd.DataFrame(report_details["qc_detection_filtered_features"]),
                )
        if report.startswith("QC CV filter") and report_details.get(
            "qc_filtered_features",
        ):
            with st.expander("Show QC-filtered features", expanded=False):
                st.dataframe(pd.DataFrame(report_details["qc_filtered_features"]))
    for notice in notices:
        st.warning(notice)

    prepared_filename = f"{Path(source_filename).stem}_prepared.csv"
    prepared.to_csv(output_path(prepared_filename), sep=";", index=False)
    output_csv = prepared.to_csv(index=False, sep=";").encode("utf-8")
    st.download_button(
        "Download CSV",
        output_csv,
        file_name=prepared_filename,
        mime="text/csv",
    )
    return prepared
