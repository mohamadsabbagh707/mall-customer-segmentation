"""K-Means model training, persistence, profiling and inference.

Beyond fitting the clusters, this module builds a human-readable *profile* for
each segment (average age, income and spending) and derives a descriptive label,
so the app can tell a user not just *which* cluster they fall in but what that
segment means.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans

from src import config
from src.logger import get_logger
from src.preprocessing import Preprocessor

logger = get_logger(__name__)


@dataclass
class ModelArtifact:
    """Everything needed to assign and describe a customer segment."""

    model: KMeans
    preprocessor: Preprocessor
    feature_columns: list[str]
    n_clusters: int
    profiles: dict[int, dict] = field(default_factory=dict)


def train_model(x_scaled: pd.DataFrame, n_clusters: int = config.N_CLUSTERS) -> KMeans:
    """Fit a K-Means model on the scaled features."""
    logger.info("Training K-Means with k=%d", n_clusters)
    model = KMeans(n_clusters=n_clusters, **config.KMEANS_PARAMS)
    model.fit(x_scaled)
    logger.info("Training complete")
    return model


def build_profiles(raw_df: pd.DataFrame, labels) -> dict[int, dict]:
    """Summarise each cluster using the original (unscaled) feature values."""
    df = raw_df.copy()
    df["Cluster"] = labels
    profiles: dict[int, dict] = {}

    for cluster_id, group in df.groupby("Cluster"):
        profile = {
            "size": int(len(group)),
            "avg_age": round(float(group["Age"].mean()), 1),
            "avg_income": round(float(group["Annual_Income"].mean()), 1),
            "avg_spending": round(float(group["Spending_Score"].mean()), 1),
        }
        profile["label"] = _describe_segment(profile)
        profiles[int(cluster_id)] = profile
        logger.info("Cluster %d: %s", cluster_id, profile)

    return profiles


def _describe_segment(profile: dict) -> str:
    """Generate a short descriptive label from a cluster's averages."""
    income = profile["avg_income"]
    spending = profile["avg_spending"]

    income_level = "High income" if income >= 70 else "Low income" if income <= 40 else "Mid income"
    spend_level = (
        "high spender" if spending >= 60
        else "low spender" if spending <= 40
        else "moderate spender"
    )
    return f"{income_level}, {spend_level}"


def save_artifact(artifact: ModelArtifact, path: Path | str = config.MODEL_FILE) -> None:
    """Serialise a :class:`ModelArtifact` to disk with pickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "wb") as fh:
            pickle.dump(artifact, fh)
        logger.info("Saved model artifact to %s", path)
    except OSError as exc:
        logger.error("Could not save model artifact: %s", exc)
        raise


def load_artifact(path: Path | str = config.MODEL_FILE) -> ModelArtifact:
    """Load a previously saved :class:`ModelArtifact`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at '{path}'. Run 'python train.py' first."
        )
    with open(path, "rb") as fh:
        artifact = pickle.load(fh)
    logger.info("Loaded segmentation model (k=%d) from %s", artifact.n_clusters, path)
    return artifact


def predict(artifact: ModelArtifact, raw_df: pd.DataFrame) -> dict:
    """Assign a customer (or customers) to a segment and describe it."""
    features = artifact.preprocessor.transform(raw_df)
    cluster = int(artifact.model.predict(features)[0])
    profile = artifact.profiles.get(cluster, {})
    return {
        "cluster": cluster,
        "label": profile.get("label", "Unknown segment"),
        "profile": profile,
    }
