# Hourly Screened Passengers Demand Forecast at YYZ

## Overview

Predict the hourly volume of screened passengers at Toronto Pearson (YYZ) security checkpoints using a hybrid Prophet + XGBoost approach. The model leverages calendar features (holidays, day of week, month), simulated weather conditions, and scheduled flight departures to produce accurate short-term demand forecasts.

## Objective

Provide operations teams with reliable hourly passenger volume predictions to optimize staffing levels and reduce wait times at security screening.

## Data

All data is **simulated**:

- **Screened passengers**: Synthetic weekly and hourly passenger counts calibrated to realistic YYZ throughput patterns (seasonal peaks, morning/evening rushes, holiday surges).
- **Weather features**: Simulated temperature, precipitation, snowfall, and wind speed time series with seasonal and stochastic components.
- **Flight schedules**: Generated departure schedules with realistic distributions of airlines, destinations, and time slots.
- **Calendar features**: Programmatically generated holidays, school breaks, and special events.

## Approach

1. Generate synthetic datasets with realistic statistical properties.
2. Engineer temporal and contextual features (lag variables, rolling averages, holiday flags, weather bins).
3. Train a Prophet model for trend and seasonality decomposition.
4. Train an XGBoost model on residuals and additional features.
5. Combine both models in an ensemble for final predictions.
6. Build a storytelling notebook with visualizations showing forecast accuracy, feature importance, and operational insights.

## Impact

Enables proactive resource allocation at security checkpoints, reducing both passenger wait times and operational costs.
