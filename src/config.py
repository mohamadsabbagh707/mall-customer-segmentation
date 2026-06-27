"""Project-wide configuration for the mall customer segmentation model."""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

DATA_FILE = DATA_DIR / "mall_customers.csv"
MODEL_FILE = MODELS_DIR / "segmentation_model.pkl"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Columns
# --------------------------------------------------------------------------- #
# Features used for clustering. This is an unsupervised task, so there is no
# target variable.
FEATURE_COLUMNS = ["Age", "Annual_Income", "Spending_Score"]

ID_COLUMN = "Customer_ID"

# --------------------------------------------------------------------------- #
# Clustering settings
# --------------------------------------------------------------------------- #
# Range of k values to evaluate with the Elbow and Silhouette methods.
K_MIN = 2
K_MAX = 10

# Number of clusters used for the final, deployed model. The Elbow and
# Silhouette analyses (see evaluation.py) support k=6 on the three-feature set.
N_CLUSTERS = 6

RANDOM_STATE = 42

KMEANS_PARAMS = {
    "init": "k-means++",
    "n_init": 10,
    "max_iter": 300,
    "random_state": RANDOM_STATE,
}
