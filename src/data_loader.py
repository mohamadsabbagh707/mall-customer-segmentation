"""Data loading utilities for the mall customer dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config
from src.logger import get_logger

logger = get_logger(__name__)


def load_data(path: Path | str = config.DATA_FILE) -> pd.DataFrame:
    """Load the mall customer dataset from a CSV file.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is empty or required feature columns are missing.
    """
    path = Path(path)
    logger.info("Loading data from %s", path)

    if not path.exists():
        logger.error("Data file not found: %s", path)
        raise FileNotFoundError(
            f"Could not find data file at '{path}'. "
            "Make sure mall_customers.csv is in the data/ directory."
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        logger.error("Data file is empty: %s", path)
        raise ValueError(f"The data file '{path}' is empty.") from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to read data file: %s", exc)
        raise

    if df.empty:
        raise ValueError(f"The data file '{path}' contains no rows.")

    missing = [c for c in config.FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing expected feature columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    logger.info("Loaded %d rows and %d columns", df.shape[0], df.shape[1])
    return df
