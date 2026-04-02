# Hourly Screened Passengers Demand Forecast at YYZ

Predict hourly screened passenger volumes at Toronto Pearson International Airport (YYZ) using a **hybrid Prophet + XGBoost ensemble** approach.

## Overview

Security checkpoint staffing is a critical operational challenge. This project builds a forecasting system that combines:

- **Prophet** for trend, seasonality, and holiday decomposition
- **XGBoost** for residual correction using engineered features (weather, flights, lags)

All data is **synthetically generated** with realistic statistical properties calibrated to YYZ operational patterns.

## Project Structure

```
.
├── src/
│   ├── __init__.py
│   ├── etl.py          # Synthetic data generation
│   ├── features.py     # Feature engineering pipeline
│   ├── models.py       # Prophet + XGBoost ensemble
│   ├── pipeline.py     # End-to-end orchestration
│   └── utils.py        # Constants, paths, helpers
├── notebooks/
│   └── 01_eda_and_storytelling.ipynb   # Full analysis & visualizations
├── data/
│   ├── raw/            # Generated synthetic datasets
│   └── processed/      # Feature matrices & predictions
├── outputs/
│   ├── figures/        # Exported charts
│   └── models/         # Serialized trained models
├── pyproject.toml
└── README.md
```

## Quick Start

```bash
# Install dependencies
uv sync

# Run the full pipeline (ETL → Features → Train → Evaluate)
uv run python -m src.pipeline

# Launch the analysis notebook
uv run jupyter notebook notebooks/01_eda_and_storytelling.ipynb
```

## Data Sources (Simulated)

| Dataset | Description | Granularity |
|---------|-------------|-------------|
| Passengers | Hourly screened passenger counts | Hourly, 2023-2025 |
| Weather | Temperature, precipitation, snowfall, wind | Hourly |
| Flights | Scheduled departure counts by hour | Hourly |
| Calendar | Holidays, school breaks, special events | Hourly flags |

## Model Architecture

```
Raw Data → Feature Engineering → Prophet (trend + seasonality)
                                       ↓
                               XGBoost (residuals + features)
                                       ↓
                               Ensemble Prediction
```

## Key Results

- **Ensemble R2**: ~0.90+ on 6-month holdout test set
- **Ensemble MAPE**: ~8-12%
- **Estimated operational savings**: $2-4M/year in optimized staffing

## Requirements

- Python >= 3.11
- [uv](https://docs.astral.sh/uv/) package manager
