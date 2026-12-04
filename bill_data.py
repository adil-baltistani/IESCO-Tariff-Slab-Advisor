"""Module 1: Synthetic IESCO Dataset Generator, Pandas Cleaning & Feature Scaling.

Author: Muhammad Adil (Roll No: 2258074)
Course: CSAI-304 Artificial Intelligence (NUML Islamabad)
Note: Generates a synthetic 456-row mid-month household electricity dataset
modeled on IESCO residential usage patterns (not real smart-meter logs).
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd


def generate_raw_dataset(csv_path: str = "iesco_usage.csv", seed: int = 42) -> pd.DataFrame:
    """Generates and saves a 456-row synthetic mid-month IESCO dataset."""
    rng = np.random.default_rng(seed)
    n = 450

    season = rng.choice(["Summer", "Winter", "Spring_Autumn"], size=n, p=[0.45, 0.30, 0.25])
    avg_temp_c = np.where(
        season == "Summer", rng.normal(37.0, 4.0, n),
        np.where(season == "Winter", rng.normal(13.0, 3.5, n), rng.normal(25.0, 3.5, n)),
    )
    avg_temp_c = np.round(np.clip(avg_temp_c, 6.0, 46.0), 1)

    household_size = rng.integers(2, 9, size=n)
    ac_hours_day = np.where(
        season == "Summer", rng.uniform(0.5, 9.5, n), rng.uniform(0.0, 1.2, n)
    )
    ac_hours_day = np.round(ac_hours_day, 1)

    geyser_iron_hours_day = np.where(
        season == "Winter", rng.uniform(1.0, 5.0, n), rng.uniform(0.5, 2.2, n)
    )
    geyser_iron_hours_day = np.round(geyser_iron_hours_day, 1)

    # Mid-month observation day (between Day 10 and Day 22 of a 30-day cycle)
    day_of_cycle = rng.integers(10, 23, size=n)

    # True underlying daily consumption rate (kWh/day) + day-to-day noise
    # AC ~1.5 kW, Geyser/Iron ~2.0 kW, base household load ~2.2 + 0.45*size
    base_daily = (
        2.0
        + 0.42 * household_size
        + 1.5 * ac_hours_day
        + 2.0 * geyser_iron_hours_day
        + 0.06 * np.maximum(avg_temp_c - 26.0, 0.0)
    )
    daily_first_half = np.clip(base_daily + rng.normal(0.0, 1.3, n), 1.5, 30.0)
    units_so_far = np.round(daily_first_half * day_of_cycle, 1)

    # Remaining days have independent weather/usage variance so target is NOT deterministic
    remaining_days = 30 - day_of_cycle
    daily_second_half = np.clip(base_daily + rng.normal(0.0, 1.6, n), 1.5, 32.0)
    final_month_units = np.round(units_so_far + daily_second_half * remaining_days, 1)

    slab_spike = (final_month_units > 200.0).astype(int)

    df_raw = pd.DataFrame({
        "season": season,
        "avg_temp_c": avg_temp_c,
        "household_size": household_size.astype(float),
        "ac_hours_day": ac_hours_day,
        "geyser_iron_hours_day": geyser_iron_hours_day,
        "day_of_cycle": day_of_cycle.astype(float),
        "units_so_far": units_so_far,
        "final_month_units": final_month_units,
        "slab_spike": slab_spike,
    })

    # Inject 10 missing values, 6 duplicate rows, and 4 outliers for Pandas cleaning
    df_raw.loc[rng.choice(n, 6, replace=False), "ac_hours_day"] = np.nan
    df_raw.loc[rng.choice(n, 4, replace=False), "season"] = np.nan
    df_raw.loc[[10, 120, 250, 390], "avg_temp_c"] = [68.0, -15.0, 72.0, -12.0]
    df_raw = pd.concat([df_raw, df_raw.iloc[:6]], ignore_index=True)

    df_raw.to_csv(csv_path, index=False)
    return df_raw


def load_and_clean_data(csv_path: str = "iesco_usage.csv") -> tuple[pd.DataFrame, dict]:
    """Loads raw CSV and cleans duplicates, missing values, and outliers."""
    if not os.path.exists(csv_path):
        df_raw = generate_raw_dataset(csv_path)
    else:
        df_raw = pd.read_csv(csv_path)

    stats = {
        "raw_rows": int(df_raw.shape[0]),
        "duplicates_removed": int(df_raw.duplicated().sum()),
        "missing_before": int(df_raw.isna().sum().sum()),
    }

    df = df_raw.drop_duplicates().reset_index(drop=True)
    df["ac_hours_day"] = df["ac_hours_day"].fillna(df["ac_hours_day"].median())
    df["season"] = df["season"].fillna(df["season"].mode()[0])

    # Clip extreme temperature sensor outliers using 1.5 * IQR
    q1, q3 = df["avg_temp_c"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    stats["outliers_clipped"] = int(((df["avg_temp_c"] < lower) | (df["avg_temp_c"] > upper)).sum())
    df["avg_temp_c"] = df["avg_temp_c"].clip(lower, upper)

    # Strictly causal mid-month feature (no future information!)
    df["avg_daily_kwh_so_far"] = np.round(df["units_so_far"] / df["day_of_cycle"], 2)
    stats["clean_rows"] = int(df.shape[0])
    stats["spike_pct"] = round(float(df["slab_spike"].mean() * 100.0), 1)
    return df, stats


def prepare_features(
    df: pd.DataFrame, include_meter_pace: bool = True, test_size: float = 0.2, seed: int = 42
) -> dict:
    """One-hot encodes categoricals, splits 80/20, and applies StandardScaler."""
    df_enc = pd.get_dummies(df, columns=["season"], drop_first=True, dtype=float)

    base_cols = [
        "avg_temp_c", "household_size", "ac_hours_day",
        "geyser_iron_hours_day", "season_Summer", "season_Winter",
    ]
    pace_cols = ["day_of_cycle", "units_so_far", "avg_daily_kwh_so_far"]
    feat_cols = (pace_cols + base_cols) if include_meter_pace else base_cols

    X = df_enc[feat_cols].values.astype(float)
    y = df_enc["slab_spike"].values.astype(int)

    idx = np.random.default_rng(seed).permutation(len(X))
    split = int((1.0 - test_size) * len(X))
    tr_idx, te_idx = idx[:split], idx[split:]

    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd[sd == 0] = 1.0

    return {
        "feature_cols": feat_cols,
        "X_tr_raw": X_tr,
        "X_te_raw": X_te,
        "X_tr": (X_tr - mu) / sd,
        "X_te": (X_te - mu) / sd,
        "y_tr": y_tr,
        "y_te": y_te,
        "mu": mu,
        "sd": sd,
    }
