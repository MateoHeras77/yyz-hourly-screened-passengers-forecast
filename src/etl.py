"""
ETL module – Synthetic data generation for YYZ screened-passenger forecast.

Generates four realistic datasets:
  1. Hourly screened passenger counts
  2. Hourly weather observations
  3. Flight departure schedule
  4. Calendar / holiday features
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import holidays

from src.utils import (
    RANDOM_SEED,
    DATE_COL,
    TARGET_COL,
    DATE_START,
    DATE_END,
    DATA_RAW,
    YYZ_DAILY_MEAN,
    YYZ_PEAK_HOUR_SHARE,
    ensure_dirs,
)

RNG = np.random.default_rng(RANDOM_SEED)

# ── Hourly passenger profile (share of daily traffic by hour) ────────────────
# Realistic bimodal distribution: morning rush 06-09, evening 16-19
_HOUR_PROFILE = np.array([
    0.005, 0.003, 0.002, 0.002,  # 00-03
    0.010, 0.025, 0.055, 0.080,  # 04-07
    0.090, 0.085, 0.075, 0.065,  # 08-11
    0.060, 0.058, 0.055, 0.060,  # 12-15
    0.070, 0.072, 0.065, 0.045,  # 16-19
    0.030, 0.020, 0.012, 0.006,  # 20-23
])
_HOUR_PROFILE = _HOUR_PROFILE / _HOUR_PROFILE.sum()  # normalize


def generate_passengers(date_range: pd.DatetimeIndex) -> pd.DataFrame:
    """Generate synthetic hourly screened-passenger counts."""
    n = len(date_range)
    day_of_year = date_range.dayofyear
    day_of_week = date_range.dayofweek
    hour = date_range.hour
    year = date_range.year

    # Annual seasonality: summer peak (Jul-Aug), winter dip, spring-break bump
    annual_season = (
        1.0
        + 0.22 * np.sin(2 * np.pi * (day_of_year - 80) / 365)   # summer peak
        + 0.06 * np.sin(4 * np.pi * (day_of_year - 70) / 365)    # spring break
    )

    # Day-of-week effect: weekdays higher, Friday peak, Sunday dip
    dow_factor = np.array([1.05, 1.02, 1.00, 1.03, 1.10, 0.92, 0.85])
    weekly = np.array([dow_factor[d] for d in day_of_week])

    # Hour-of-day profile
    hourly = np.array([_HOUR_PROFILE[h] for h in hour])

    # Year-over-year growth trend (~3 % annually from 2023 baseline)
    trend = 1.0 + 0.03 * (year - 2023) + 0.03 * (day_of_year / 365)

    # Combine components
    expected = YYZ_DAILY_MEAN * annual_season * weekly * hourly * trend

    # Add multiplicative noise
    noise = RNG.lognormal(mean=0, sigma=0.08, size=n)
    passengers = np.maximum((expected * noise).astype(int), 0)

    return pd.DataFrame({DATE_COL: date_range, TARGET_COL: passengers})


def generate_weather(date_range: pd.DatetimeIndex) -> pd.DataFrame:
    """Generate synthetic hourly weather for Toronto (YYZ)."""
    n = len(date_range)
    doy = date_range.dayofyear
    hour = date_range.hour

    # Temperature (°C): seasonal + diurnal cycle + noise
    temp_seasonal = -5 + 20 * np.sin(2 * np.pi * (doy - 100) / 365)
    temp_diurnal = 3 * np.sin(2 * np.pi * (hour - 6) / 24)
    temperature = temp_seasonal + temp_diurnal + RNG.normal(0, 3, n)

    # Precipitation probability increases in spring/fall
    precip_prob = 0.08 + 0.06 * np.sin(2 * np.pi * (doy - 260) / 365)
    precip_flag = RNG.random(n) < precip_prob
    precipitation_mm = np.where(precip_flag, RNG.exponential(3, n), 0.0).round(1)

    # Snowfall only when temperature < 2 °C
    snow_flag = precip_flag & (temperature < 2)
    snowfall_cm = np.where(snow_flag, RNG.exponential(4, n), 0.0).round(1)

    # Wind speed (km/h)
    wind_speed = RNG.weibull(2, n) * 15
    wind_speed = wind_speed.round(1)

    return pd.DataFrame({
        DATE_COL: date_range,
        "temperature_c": temperature.round(1),
        "precipitation_mm": precipitation_mm,
        "snowfall_cm": snowfall_cm,
        "wind_speed_kmh": wind_speed,
    })


def generate_flights(date_range: pd.DatetimeIndex) -> pd.DataFrame:
    """Generate a synthetic hourly aggregated flight-departure schedule."""
    dates = pd.Series(date_range.date).unique()
    records = []

    airlines = [
        "Air Canada", "WestJet", "Porter Airlines",
        "United", "American", "Delta", "British Airways",
        "Lufthansa", "Air France", "Emirates",
    ]
    weights = [0.30, 0.18, 0.10, 0.08, 0.07, 0.07, 0.05, 0.05, 0.05, 0.05]

    for date in dates:
        dow = pd.Timestamp(date).dayofweek
        # More flights on weekdays
        n_flights = int(RNG.normal(420 if dow < 5 else 340, 25))
        n_flights = max(n_flights, 200)

        # Departure hour distribution mirrors passenger profile
        hours = RNG.choice(24, size=n_flights, p=_HOUR_PROFILE)
        chosen_airlines = RNG.choice(airlines, size=n_flights, p=weights)

        for h in range(24):
            mask = hours == h
            count = int(mask.sum())
            if count > 0:
                records.append({
                    DATE_COL: pd.Timestamp(date) + pd.Timedelta(hours=int(h)),
                    "scheduled_departures": count,
                    "dominant_airline": pd.Series(chosen_airlines[mask]).mode().iloc[0],
                })

    return pd.DataFrame(records)


def generate_calendar(date_range: pd.DatetimeIndex) -> pd.DataFrame:
    """Generate calendar features: holidays, school breaks, special events."""
    ca_holidays = holidays.Canada(prov="ON", years=range(2023, 2026))

    df = pd.DataFrame({DATE_COL: date_range})
    df["date_only"] = df[DATE_COL].dt.date

    # Public holidays
    df["is_holiday"] = df["date_only"].apply(lambda d: d in ca_holidays).astype(int)
    df["holiday_name"] = df["date_only"].apply(lambda d: ca_holidays.get(d, ""))

    # School breaks (Ontario approximate)
    df["is_school_break"] = 0
    for year in range(2023, 2026):
        # March break: 3rd week of March
        march_break = pd.date_range(f"{year}-03-10", f"{year}-03-17").date
        # Summer break
        summer = pd.date_range(f"{year}-06-28", f"{year}-09-02").date
        # Winter break
        winter = pd.date_range(f"{year}-12-20", f"{year+1 if year < 2025 else year}-01-03").date
        for brk in (march_break, summer, winter):
            df.loc[df["date_only"].isin(brk), "is_school_break"] = 1

    # Special events (simulated: major sports, concerts, etc.)
    event_dates = set()
    for year in range(2023, 2026):
        event_dates.update(pd.date_range(f"{year}-07-01", periods=3).date)   # Canada Day weekend
        event_dates.update(pd.date_range(f"{year}-09-01", periods=4).date)   # TIFF
        event_dates.update(pd.date_range(f"{year}-06-15", periods=3).date)   # Grand Prix travel
    df["is_special_event"] = df["date_only"].isin(event_dates).astype(int)

    df.drop(columns=["date_only"], inplace=True)
    return df


def run_etl() -> dict[str, pd.DataFrame]:
    """Execute full ETL pipeline: generate all synthetic datasets and save to disk."""
    ensure_dirs()
    date_range = pd.date_range(start=DATE_START, end=DATE_END, freq="h")

    passengers = generate_passengers(date_range)
    weather = generate_weather(date_range)
    flights = generate_flights(date_range)
    calendar = generate_calendar(date_range)

    # Save raw data
    passengers.to_parquet(DATA_RAW / "passengers.parquet", index=False)
    weather.to_parquet(DATA_RAW / "weather.parquet", index=False)
    flights.to_parquet(DATA_RAW / "flights.parquet", index=False)
    calendar.to_parquet(DATA_RAW / "calendar.parquet", index=False)

    print(f"[ETL] Generated {len(passengers):,} hourly records ({DATE_START} to {DATE_END})")
    print(f"[ETL] Passengers mean: {passengers[TARGET_COL].mean():,.0f}/hr")
    print(f"[ETL] Flight records: {len(flights):,}")
    print(f"[ETL] Saved to {DATA_RAW}")

    return {
        "passengers": passengers,
        "weather": weather,
        "flights": flights,
        "calendar": calendar,
    }


if __name__ == "__main__":
    run_etl()
