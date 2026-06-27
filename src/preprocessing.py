"""Data preprocessing for the customer segmentation model.

K-Means is distance-based, so the numeric features are scaled to comparable
ranges with :class:`~sklearn.preprocessing.StandardScaler`. The scaler is fit on
the data once and reused at inference time so a new customer is placed in the
same scaled space the clusters were learned in.
"""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import config
from src.logger import get_logger

logger = get_logger(__name__)


class Preprocessor:
    """Selects the clustering features and standardises them."""

    def __init__(self) -> None:
        self.feature_columns: list[str] = list(config.FEATURE_COLUMNS)
        self.scaler: StandardScaler | None = None
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        logger.info("Fitting preprocessor on %d rows", len(df))
        self.feature_columns = [c for c in config.FEATURE_COLUMNS if c in df.columns]
        self.scaler = StandardScaler()
        self.scaler.fit(df[self.feature_columns])
        self._fitted = True
        logger.info("Preprocessor fitted on features: %s", self.feature_columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Preprocessor must be fitted before transform().")
        selected = df.reindex(columns=self.feature_columns, fill_value=0)
        scaled = self.scaler.transform(selected)
        return pd.DataFrame(scaled, columns=self.feature_columns, index=df.index)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
