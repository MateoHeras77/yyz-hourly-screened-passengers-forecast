"""
End-to-end pipeline: ETL → Features → Train → Evaluate → Save.

Run with:  uv run python -m src.pipeline
"""

from __future__ import annotations

import time

import pandas as pd

from src.etl import run_etl
from src.features import build_features, split_train_test
from src.models import (
    evaluate,
    ensemble_predict,
    predict_prophet,
    predict_xgboost,
    save_models,
    train_prophet,
    train_xgboost,
)
from src.utils import DATA_PROCESSED, DATE_COL, TARGET_COL


def main() -> None:
    """Run the full forecasting pipeline."""
    t0 = time.time()
    print("=" * 60)
    print("  YYZ Hourly Screened Passengers Demand Forecast")
    print("=" * 60)

    # ── Step 1: ETL ──────────────────────────────────────────────────────
    print("\n▶ Step 1/5: Generating synthetic data...")
    datasets = run_etl()

    # ── Step 2: Feature engineering ──────────────────────────────────────
    print("\n▶ Step 2/5: Engineering features...")
    df = build_features(datasets)

    # ── Step 3: Train/test split ─────────────────────────────────────────
    print("\n▶ Step 3/5: Splitting data...")
    train, test = split_train_test(df)

    # ── Step 4: Model training ───────────────────────────────────────────
    print("\n▶ Step 4/5: Training models...")

    # Prophet
    print("  Training Prophet...")
    prophet_model, prophet_train_preds = train_prophet(train)

    # XGBoost on residuals
    print("  Training XGBoost on residuals...")
    xgb_model = train_xgboost(train, prophet_train_preds)

    # ── Step 5: Evaluation ───────────────────────────────────────────────
    print("\n▶ Step 5/5: Evaluating...")

    # Prophet-only predictions on test set
    prophet_test_preds = predict_prophet(prophet_model, test)
    evaluate(
        test[TARGET_COL].values,
        prophet_test_preds["yhat"].values.clip(min=0),
        label="Prophet Only (Test)",
    )

    # XGBoost residual predictions on test set
    xgb_test_residuals = predict_xgboost(xgb_model, test)

    # Ensemble
    ensemble_preds = ensemble_predict(prophet_test_preds, xgb_test_residuals)
    ensemble_metrics = evaluate(
        test[TARGET_COL].values,
        ensemble_preds,
        label="Prophet + XGBoost Ensemble (Test)",
    )

    # Save predictions
    results = test[[DATE_COL, TARGET_COL]].copy()
    results["prophet_pred"] = prophet_test_preds["yhat"].values.clip(min=0)
    results["xgb_residual"] = xgb_test_residuals
    results["ensemble_pred"] = ensemble_preds
    results.to_parquet(DATA_PROCESSED / "test_predictions.parquet", index=False)

    # Save models
    save_models(prophet_model, xgb_model)

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  Pipeline completed in {elapsed:.1f}s")
    print(f"  Ensemble R²: {ensemble_metrics['R2']:.4f}")
    print(f"  Ensemble MAPE: {ensemble_metrics['MAPE']:.2f}%")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
