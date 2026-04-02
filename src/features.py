"""
Feature engineering module.

Merges raw datasets and creates temporal, lag, rolling, and contextual features
for the Prophet + XGBoost ensemble.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import (
    DATE_COL,
    TARGET_COL,
    DATA_RAW,
    DATA_PROCESSED,
    TRAIN_END,
    TEST_START,
    ensure_dirs,
)


def load_raw() -> dict[str, pd.DataFrame]:
    """Load raw parquet files."""
    return {
        name: pd.read_parquet(DATA_RAW / f"{name}.parquet")
        for name in ("passengers", "weather", "flights", "calendar")
    }


def merge_datasets(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge all datasets on the datetime column."""
    df = datasets["passengers"].copy()
    for name in ("weather", "flights", "calendar"):
        other = datasets[name]
        df = df.merge(other, on=DATE_COL, how="left")

    # Fill missing flight counts (some hours may have no departures)
    df["scheduled_departures"] = df["scheduled_departures"].fillna(0).astype(int)
    df["dominant_airline"] = df["dominant_airline"].fillna("none")
    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-based features extracted from the datetime column."""
    dt = df[DATE_COL]
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek
    df["day_of_month"] = dt.dt.day
    df["month"] = dt.dt.month
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    df["quarter"] = dt.dt.quarter
    df["year"] = dt.dt.year
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Cyclical encoding for hour and month
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Peak hour indicator (06-09 and 16-19)
    df["is_peak_hour"] = ((df["hour"].between(6, 9)) | (df["hour"].between(16, 19))).astype(int)

    # Part of day
    bins = [0, 6, 12, 18, 24]
    labels = ["night", "morning", "afternoon", "evening"]
    df["part_of_day"] = pd.cut(df["hour"], bins=bins, labels=labels, right=False, include_lowest=True)

    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag and rolling-window features."""
    target = TARGET_COL

    # Lag features (previous hours, same hour yesterday/last week)
    for lag in [1, 2, 3, 6, 12, 24, 48, 168]:  # 168 = 1 week
        df[f"lag_{lag}h"] = df[target].shift(lag)

    # Rolling statistics
    for window in [6, 12, 24, 48, 168]:
        rolled = df[target].shift(1).rolling(window, min_periods=1)
        df[f"rolling_mean_{window}h"] = rolled.mean()
        df[f"rolling_std_{window}h"] = rolled.std()

    # Rolling max for peak detection
    df["rolling_max_24h"] = df[target].shift(1).rolling(24, min_periods=1).max()

    # Difference features
    df["diff_1h"] = df[target].diff(1)
    df["diff_24h"] = df[target].diff(24)

    # Same hour, same day-of-week last week
    df["same_hour_last_week"] = df[target].shift(168)

    return df


def add_weather_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Add weather-derived and interaction features."""
    # Weather severity index (composite)
    df["weather_severity"] = (
        (df["precipitation_mm"] / 10).clip(upper=1) * 0.3
        + (df["snowfall_cm"] / 15).clip(upper=1) * 0.4
        + (df["wind_speed_kmh"] / 60).clip(upper=1) * 0.3
    )

    # Temperature bins
    df["temp_bin"] = pd.cut(
        df["temperature_c"],
        bins=[-40, -15, 0, 15, 30, 45],
        labels=["extreme_cold", "cold", "mild", "warm", "hot"],
    )

    # Interaction: bad weather during peak hours
    df["severity_x_peak"] = df["weather_severity"] * df.get("is_peak_hour", 0)

    return df


def add_flight_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add flight-schedule derived features."""
    # Flights in next 2 hours (proxy for upcoming demand)
    df["departures_next_2h"] = (
        df["scheduled_departures"].shift(-1).fillna(0)
        + df["scheduled_departures"].shift(-2).fillna(0)
    ).astype(int)

    # Rolling flight count
    df["departures_rolling_6h"] = (
        df["scheduled_departures"].rolling(6, min_periods=1).sum()
    )

    return df


def build_features(datasets: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Full feature-engineering pipeline. Returns a single DataFrame ready for modeling."""
    ensure_dirs()

    if datasets is None:
        datasets = load_raw()

    df = merge_datasets(datasets)
    df = add_temporal_features(df)
    df = add_lag_features(df)
    df = add_weather_interactions(df)
    df = add_flight_features(df)

    # Drop rows with NaN from lagging (first ~168 hours)
    initial_len = len(df)
    df = df.dropna(subset=[c for c in df.columns if c.startswith("lag_")])
    print(f"[Features] Dropped {initial_len - len(df)} rows with NaN lags")

    # Save processed dataset
    df.to_parquet(DATA_PROCESSED / "features.parquet", index=False)
    print(f"[Features] Feature matrix: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"[Features] Saved to {DATA_PROCESSED / 'features.parquet'}")

    return df


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based train/test split."""
    train = df[df[DATE_COL] <= TRAIN_END].copy()
    test = df[df[DATE_COL] >= TEST_START].copy()
    print(f"[Split] Train: {len(train):,} rows | Test: {len(test):,} rows")
    return train, test


if __name__ == "__main__":
    build_features()
