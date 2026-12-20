"""Combine prepared HILIC and RP measurements by biological sample."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from web_stats.statistics import measurement_columns


@dataclass
class MergeReport:
    hilic_samples: int
    rp_samples: int
    merged_samples: int
    hilic_features: int
    rp_features: int
    missing_in_rp: list[str]
    missing_in_hilic: list[str]
    conflicting_features: list[str]
    group_mismatches: list[str]
    hilic_value_range: tuple[float, float] | None
    rp_value_range: tuple[float, float] | None
    scale_warning: str | None


def _value_profile(frame, features):
    values = frame[features].to_numpy(dtype=float).ravel()
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    return {
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "median_abs": float(np.median(np.abs(values))),
        "p95": float(np.percentile(values, 95)),
    }


def _scale_warning(hilic_profile, rp_profile):
    if hilic_profile is None or rp_profile is None:
        return "One mode has no finite measurement values; processing levels cannot be compared."
    profiles = (hilic_profile, rp_profile)
    if (hilic_profile["minimum"] < 0) != (rp_profile["minimum"] < 0):
        return "One mode has negative values while the other does not. Check whether only one file was centered or scaled."
    if any(
        profile["minimum"] >= 0 and profile["maximum"] <= 1 for profile in profiles
    ) and any(profile["p95"] > 10 for profile in profiles):
        return "One mode is in the 0–1 range while the other is much larger. Check whether only one file was normalized."
    smaller, larger = sorted(profile["median_abs"] for profile in profiles)
    if smaller <= 100 and larger >= 1000 * max(smaller, 1e-12):
        return "The modes differ greatly in typical value magnitude. Check whether one file was log-transformed or scaled."
    return None


def merge_prepared_tables(hilic: pd.DataFrame, rp: pd.DataFrame):
    """Return a merged biological table and a report; QC rows stay mode-specific."""
    prepared = {}
    for mode, frame in (("HILIC", hilic), ("RP", rp)):
        if not {"Sample", "Group"} <= set(frame.columns):
            raise ValueError(f"{mode} needs Sample and Group columns; prepare it first")
        if (
            frame["Sample"].isna().any()
            or frame["Sample"].astype("string").str.strip().eq("").any()
        ):
            raise ValueError(f"{mode} has blank Sample names")
        if frame["Sample"].duplicated().any():
            duplicates = frame.loc[frame["Sample"].duplicated(), "Sample"].tolist()
            raise ValueError(f"{mode} has duplicate Sample names: {duplicates[:5]}")
        features = measurement_columns(frame)
        prepared[mode] = (
            frame.loc[frame["Group"].ne("QC")].set_index("Sample"),
            features,
        )

    hilic_bio, hilic_features = prepared["HILIC"]
    rp_bio, rp_features = prepared["RP"]
    shared = hilic_bio.index.intersection(rp_bio.index, sort=False)
    missing_in_rp = hilic_bio.index.difference(rp_bio.index, sort=False).tolist()
    missing_in_hilic = rp_bio.index.difference(hilic_bio.index, sort=False).tolist()
    group_mismatches = [
        sample
        for sample in shared
        if hilic_bio.at[sample, "Group"] != rp_bio.at[sample, "Group"]
    ]
    hilic_profile = _value_profile(hilic_bio.loc[shared], hilic_features)
    rp_profile = _value_profile(rp_bio.loc[shared], rp_features)
    report = MergeReport(
        hilic_samples=len(hilic_bio),
        rp_samples=len(rp_bio),
        merged_samples=len(shared) - len(group_mismatches),
        hilic_features=len(hilic_features),
        rp_features=len(rp_features),
        missing_in_rp=missing_in_rp,
        missing_in_hilic=missing_in_hilic,
        conflicting_features=sorted(set(hilic_features) & set(rp_features)),
        group_mismatches=group_mismatches,
        hilic_value_range=(hilic_profile["minimum"], hilic_profile["maximum"])
        if hilic_profile
        else None,
        rp_value_range=(rp_profile["minimum"], rp_profile["maximum"])
        if rp_profile
        else None,
        scale_warning=_scale_warning(hilic_profile, rp_profile),
    )
    if group_mismatches:
        return None, report
    merged = pd.DataFrame(
        {"Sample": shared, "Group": hilic_bio.loc[shared, "Group"].to_numpy()},
    )
    for mode, frame, features in (
        ("HILIC", hilic_bio, hilic_features),
        ("RP", rp_bio, rp_features),
    ):
        for feature in features:
            merged[f"{mode}_{feature}"] = frame.loc[shared, feature].to_numpy()
    return merged, report
