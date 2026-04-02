"""Shared utilities: paths, constants, and helper functions."""

from pathlib import Path

# ── Project paths ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
OUTPUTS_FIGURES = ROOT_DIR / "outputs" / "figures"
OUTPUTS_MODELS = ROOT_DIR / "outputs" / "models"

# ── Constants ────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
TARGET_COL = "screened_passengers"
DATE_COL = "datetime"
FREQ = "h"  # hourly frequency

# YYZ operational constants (realistic calibration)
YYZ_ANNUAL_PAX = 50_000_000  # ~50M screened passengers per year
YYZ_DAILY_MEAN = YYZ_ANNUAL_PAX / 365  # ~137k/day
YYZ_PEAK_HOUR_SHARE = 0.09  # peak hour ≈ 9 % of daily traffic
YYZ_OPERATING_HOURS = (4, 24)  # 04:00 – 23:59

# Date range for synthetic data
DATE_START = "2023-01-01"
DATE_END = "2025-12-31"
TRAIN_END = "2025-06-30"
TEST_START = "2025-07-01"

# ── Helper functions ─────────────────────────────────────────────────────────

def ensure_dirs() -> None:
    """Create all output directories if they don't exist."""
    for d in (DATA_RAW, DATA_PROCESSED, OUTPUTS_FIGURES, OUTPUTS_MODELS):
        d.mkdir(parents=True, exist_ok=True)
