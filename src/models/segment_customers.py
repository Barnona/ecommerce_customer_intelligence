from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.load_data import load_dataset, project_path

SEGMENT_FEATURES = [
    "total_purchases", "avg_order_value_usd", "days_since_last_purchase",
    "return_count", "complaint_count", "satisfaction_score",
    "email_open_rate", "click_through_rate", "conversion_rate",
    "tenure_months",
]


def train_kmeans(
    X: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> tuple[KMeans, Pipeline, pd.Series]:
    """Fit a reproducible, imputed and scaled K-Means segmentation model."""
    if n_clusters < 2 or n_clusters >= len(X):
        raise ValueError("n_clusters must be at least 2 and smaller than the row count")
    transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    scaled = transformer.fit_transform(X)
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = pd.Series(model.fit_predict(scaled), index=X.index, name="segment")
    return model, transformer, labels


def segment_customers(
    data: pd.DataFrame,
    n_clusters: int = 4,
    model_path: str | Path | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Segment customers using non-derived behavioral and value inputs."""
    missing = [column for column in SEGMENT_FEATURES if column not in data]
    if missing:
        raise ValueError(f"Missing segmentation columns: {missing}")
    X = data[SEGMENT_FEATURES].apply(pd.to_numeric, errors="coerce")
    model, transformer, labels = train_kmeans(X, n_clusters, random_state)
    score = silhouette_score(transformer.transform(X), labels)
    profiles = data.assign(segment=labels).groupby("segment")[SEGMENT_FEATURES].mean()
    artifact = {"model": model, "transformer": transformer,
                "feature_columns": SEGMENT_FEATURES}
    if model_path:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, model_path)
    return {"model": model, "transformer": transformer, "labels": labels,
            "silhouette_score": score, "profiles": profiles}


if __name__ == "__main__":
    result = segment_customers(
        load_dataset("data/raw/E-commerce_Customer_Segmentation_2026.csv"),
        model_path=project_path("models/customer_segmentation.joblib"),
    )
    print({"silhouette_score": result["silhouette_score"],
           "cluster_sizes": result["labels"].value_counts().sort_index().to_dict()})
