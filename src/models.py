"""
Modeling module – Prophet + XGBoost hybrid ensemble.

1. Prophet captures trend, weekly/annual seasonality, and holiday effects.
2. XGBoost models the residuals using all engineered features.
3. Final prediction = Prophet forecast + XGBoost residual prediction.
"""

from __future__ import annotations

import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from xgboost import XGBRegressor

from src.utils import DATE_COL, TARGET_COL, OUTPUTS_MODELS, ensure_dirs

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Feature lists ────────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "hour", "day_of_week", "month", "week_of_year", "quarter", "is_weekend",
    "hour_sin", "hour_cos", "month_sin", "month_cos", "dow_sin", "dow_cos",
    "is_peak_hour",
    # Lag / rolling
    "lag_1h", "lag_2h", "lag_3h", "lag_6h", "lag_12h", "lag_24h", "lag_48h", "lag_168h",
    "rolling_mean_6h", "rolling_mean_12h", "rolling_mean_24h", "rolling_mean_48h", "rolling_mean_168h",
    "rolling_std_6h", "rolling_std_12h", "rolling_std_24h", "rolling_std_48h", "rolling_std_168h",
    "rolling_max_24h",
    "diff_1h", "diff_24h", "same_hour_last_week",
    # Weather
    "temperature_c", "precipitation_mm", "snowfall_cm", "wind_speed_kmh",
    "weather_severity", "severity_x_peak",
    # Flights
    "scheduled_departures", "departures_next_2h", "departures_rolling_6h",
    # Calendar
    "is_holiday", "is_school_break", "is_special_event",
]


# ── Prophet wrapper ──────────────────────────────────────────────────────────

def train_prophet(train: pd.DataFrame) -> tuple[Prophet, pd.DataFrame]:
    """Fit a Prophet model on the training set and return in-sample predictions."""
    prophet_df = train[[DATE_COL, TARGET_COL]].rename(
        columns={DATE_COL: "ds", TARGET_COL: "y"}
    )

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=True,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10,
        seasonality_mode="additive",
    )
    model.add_country_holidays(country_name="CA")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(prophet_df)

    forecast = model.predict(prophet_df)
    forecast = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].rename(
        columns={"ds": DATE_COL}
    )
    return model, forecast


def predict_prophet(model: Prophet, df: pd.DataFrame) -> pd.DataFrame:
    """Generate Prophet predictions for a given DataFrame."""
    future = df[[DATE_COL]].rename(columns={DATE_COL: "ds"})
    forecast = model.predict(future)
    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].rename(
        columns={"ds": DATE_COL}
    )


# ── XGBoost on residuals ────────────────────────────────────────────────────

def train_xgboost(
    train: pd.DataFrame,
    prophet_train_preds: pd.DataFrame,
) -> XGBRegressor:
    """Train XGBoost on Prophet residuals."""
    merged = train.merge(prophet_train_preds, on=DATE_COL, how="left")
    merged["residual"] = merged[TARGET_COL] - merged["yhat"]

    available = [f for f in NUMERIC_FEATURES if f in merged.columns]
    X = merged[available].fillna(0)
    y = merged["residual"]

    model = XGBRegressor(
        n_estimators=800,
        max_depth=7,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    model.fit(X, y, verbose=False)
    return model


def predict_xgboost(model: XGBRegressor, df: pd.DataFrame) -> np.ndarray:
    """Generate XGBoost residual predictions."""
    available = [f for f in NUMERIC_FEATURES if f in df.columns]
    X = df[available].fillna(0)
    return model.predict(X)


# ── Ensemble ─────────────────────────────────────────────────────────────────

def ensemble_predict(
    prophet_preds: pd.DataFrame,
    xgb_residuals: np.ndarray,
) -> np.ndarray:
    """Combine Prophet baseline + XGBoost residuals."""
    return (prophet_preds["yhat"].values + xgb_residuals).clip(min=0)


# ── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict[str, float]:
    """Compute regression metrics."""
    metrics = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred) * 100,
        "R2": r2_score(y_true, y_pred),
    }
    if label:
        print(f"\n{'─' * 50}")
        print(f"  {label}")
        print(f"{'─' * 50}")
        for k, v in metrics.items():
            print(f"  {k:>6s}: {v:>12,.2f}{'%' if k == 'MAPE' else ''}")
    return metrics


# ── Persistence ──────────────────────────────────────────────────────────────

def save_models(prophet_model: Prophet, xgb_model: XGBRegressor) -> None:
    """Serialize trained models to disk."""
    ensure_dirs()
    joblib.dump(prophet_model, OUTPUTS_MODELS / "prophet_model.pkl")
    joblib.dump(xgb_model, OUTPUTS_MODELS / "xgb_residual_model.pkl")
    print(f"[Models] Saved to {OUTPUTS_MODELS}")


def load_models() -> tuple[Prophet, XGBRegressor]:
    """Load trained models from disk."""
    prophet_model = joblib.load(OUTPUTS_MODELS / "prophet_model.pkl")
    xgb_model = joblib.load(OUTPUTS_MODELS / "xgb_residual_model.pkl")
    return prophet_model, xgb_model
