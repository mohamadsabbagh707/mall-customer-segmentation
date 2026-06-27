"""Cluster evaluation utilities.

Implements the two standard methods for choosing the number of clusters used in
the original notebook:

* **Elbow method** — Within-Cluster Sum of Squares (WCSS / inertia) across a
  range of ``k`` values.
* **Silhouette method** — average silhouette score across the same range.
"""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src import config
from src.logger import get_logger

logger = get_logger(__name__)


def cluster_search(x: pd.DataFrame) -> pd.DataFrame:
    """Compute WCSS and silhouette scores for k in ``[K_MIN, K_MAX]``.

    Returns
    -------
    pandas.DataFrame
        Columns: ``k``, ``wcss``, ``silhouette``.
    """
    rows = []
    for k in range(config.K_MIN, config.K_MAX + 1):
        model = KMeans(n_clusters=k, **config.KMEANS_PARAMS)
        labels = model.fit_predict(x)
        wcss = model.inertia_
        sil = silhouette_score(x, labels) if k > 1 else float("nan")
        rows.append({"k": k, "wcss": wcss, "silhouette": sil})
        logger.info("k=%d | WCSS=%.1f | silhouette=%.4f", k, wcss, sil)

    return pd.DataFrame(rows)


def best_k_by_silhouette(search_df: pd.DataFrame) -> int:
    """Return the k with the highest average silhouette score."""
    best_row = search_df.loc[search_df["silhouette"].idxmax()]
    best = int(best_row["k"])
    logger.info("Best k by silhouette: %d (score %.4f)", best, best_row["silhouette"])
    return best
