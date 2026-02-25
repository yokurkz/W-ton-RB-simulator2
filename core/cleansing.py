"""Outlier cleansing based on rolling MAD within unique datasets."""

import numpy as np
import pandas as pd


def rolling_mad_outlier_detection(
    df: pd.DataFrame,
    ton_col: str,
    quality_col: str,
    k: float = 3.0,
    window: int = 5,
) -> pd.Series:
    """
    Detect outliers using rolling median +/- k * MAD.
    Saturation (consecutive similar values) is allowed.

    Returns a boolean Series where True = outlier.
    """
    sorted_df = df.sort_values(ton_col).copy()
    values = sorted_df[quality_col].values.astype(float)
    n = len(values)

    if n < 3:
        return pd.Series(False, index=sorted_df.index)

    is_outlier = pd.Series(False, index=sorted_df.index)

    half_win = max(window // 2, 1)

    for i in range(n):
        start = max(0, i - half_win)
        end = min(n, i + half_win + 1)
        local_vals = values[start:end]

        median = np.median(local_vals)
        mad = np.median(np.abs(local_vals - median))
        # Prevent zero MAD from flagging everything
        if mad < 1e-10:
            mad = np.std(local_vals) * 0.6745 if np.std(local_vals) > 0 else 0
        if mad < 1e-10:
            continue

        deviation = abs(values[i] - median)
        if deviation > k * mad:
            is_outlier.iloc[i] = True

    # Saturation allowance: consecutive similar values are not outliers
    _allow_saturation(sorted_df, quality_col, is_outlier)

    return is_outlier.reindex(df.index)


def _allow_saturation(
    sorted_df: pd.DataFrame,
    quality_col: str,
    is_outlier: pd.Series,
    similarity_threshold: float = 0.05,
) -> None:
    """
    If a flagged point has similar neighbors (saturation), remove the flag.
    """
    values = sorted_df[quality_col].values.astype(float)
    n = len(values)

    for i in range(n):
        if not is_outlier.iloc[i]:
            continue
        neighbors_similar = 0
        val = values[i]
        for j in [i - 1, i + 1]:
            if 0 <= j < n:
                ref = abs(val) if abs(val) > 1e-10 else 1.0
                if abs(values[j] - val) / ref < similarity_threshold:
                    neighbors_similar += 1
        if neighbors_similar >= 1:
            is_outlier.iloc[i] = False


def cleanse_unique_dataset(
    df: pd.DataFrame,
    ton_col: str,
    quality_col: str,
    unique_keys: list[str],
    k: float = 3.0,
) -> pd.DataFrame:
    """
    Apply outlier detection per unique dataset.
    Returns a copy of df with an 'is_outlier' column.
    """
    result = df.copy()
    result["is_outlier"] = False

    if not unique_keys:
        outliers = rolling_mad_outlier_detection(df, ton_col, quality_col, k)
        result["is_outlier"] = outliers
        return result

    groups = df.groupby(unique_keys, sort=False)
    for _, group_df in groups:
        if len(group_df) < 3:
            continue
        outliers = rolling_mad_outlier_detection(group_df, ton_col, quality_col, k)
        result.loc[outliers.index, "is_outlier"] = outliers

    return result
