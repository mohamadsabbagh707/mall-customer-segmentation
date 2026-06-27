"""Training pipeline entry point for the customer segmentation model.

Run with::

    python train.py                  # uses N_CLUSTERS from config
    python train.py --auto-k         # pick k automatically via silhouette
    python train.py --clusters 5     # override the number of clusters

It loads the data, scales the features, optionally searches for the best k,
fits K-Means, profiles each segment, and saves a self-contained artifact.
"""

from __future__ import annotations

import argparse

from src import config
from src.data_loader import load_data
from src.evaluation import best_k_by_silhouette, cluster_search
from src.logger import get_logger
from src.model import ModelArtifact, build_profiles, save_artifact, train_model
from src.preprocessing import Preprocessor

logger = get_logger("train")


def run(n_clusters: int | None = None, auto_k: bool = False) -> ModelArtifact:
    """Execute the full clustering pipeline and return the saved artifact."""
    logger.info("=== Starting segmentation pipeline ===")

    # 1. Load
    df = load_data()

    # 2. Scale features
    preprocessor = Preprocessor()
    x_scaled = preprocessor.fit_transform(df)

    # 3. Choose k
    if auto_k:
        search = cluster_search(x_scaled)
        k = best_k_by_silhouette(search)
    else:
        k = n_clusters or config.N_CLUSTERS
        # Still run the search for logging/diagnostics.
        cluster_search(x_scaled)

    # 4. Train final model
    model = train_model(x_scaled, n_clusters=k)
    labels = model.labels_

    # 5. Profile clusters using the original (unscaled) values
    profiles = build_profiles(df, labels)

    # 6. Bundle and persist
    artifact = ModelArtifact(
        model=model,
        preprocessor=preprocessor,
        feature_columns=preprocessor.feature_columns,
        n_clusters=k,
        profiles=profiles,
    )
    save_artifact(artifact)
    logger.info("=== Pipeline finished. Segments: %d ===", k)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the customer segmentation model.")
    parser.add_argument("--clusters", type=int, default=None, help="Number of clusters (k).")
    parser.add_argument(
        "--auto-k", action="store_true", help="Pick k automatically via silhouette score."
    )
    args = parser.parse_args()

    try:
        run(n_clusters=args.clusters, auto_k=args.auto_k)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Training failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
