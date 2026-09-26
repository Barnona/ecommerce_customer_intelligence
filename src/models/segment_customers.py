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
    "email_open_rate", "click_through_rate", "conversion_rate", "tenure_months",
]


def _transformer():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def select_k(X: pd.DataFrame, k_values=range(2, 9), random_state: int = 42):
    transformer = _transformer()
    scaled = transformer.fit_transform(X)
    rows = []
    for k in k_values:
        if k >= len(X):
            continue
        model = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels = model.fit_predict(scaled)
        rows.append({
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette_score": float(silhouette_score(scaled, labels)),
        })
    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No valid cluster counts were supplied")
    best_k = int(results.loc[results["silhouette_score"].idxmax(), "k"])
    return best_k, results


def train_kmeans(X: pd.DataFrame, n_clusters: int, random_state: int = 42):
    transformer = _transformer()
    scaled = transformer.fit_transform(X)
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    labels = pd.Series(model.fit_predict(scaled), index=X.index, name="segment")
    return model, transformer, labels


def segment_customers(
    data: pd.DataFrame,
    n_clusters: int | None = None,
    model_path: str | Path | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    missing = [c for c in SEGMENT_FEATURES if c not in data]
    if missing:
        raise ValueError(f"Missing segmentation columns: {missing}")
    X = data[SEGMENT_FEATURES].apply(pd.to_numeric, errors="coerce")
    selected_k, selection = select_k(X, random_state=random_state)
    n_clusters = n_clusters or selected_k
    model, transformer, labels = train_kmeans(X, n_clusters, random_state)
    score = silhouette_score(transformer.transform(X), labels)
    profiles = data.assign(segment=labels).groupby("segment")[SEGMENT_FEATURES].mean()
    artifact = {
        "model": model, "transformer": transformer,
        "feature_columns": SEGMENT_FEATURES, "n_clusters": n_clusters,
        "selection": selection,
    }
    if model_path:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, model_path)
    return {
        "model": model, "transformer": transformer, "labels": labels,
        "silhouette_score": score, "profiles": profiles,
        "selection": selection, "n_clusters": n_clusters,
    }


if __name__ == "__main__":
    result = segment_customers(
        load_dataset("data/raw/E-commerce_Customer_Segmentation_2026.csv"),
        model_path=project_path("models/customer_segmentation.joblib"),
    )
    print({
        "selected_k": result["n_clusters"],
        "silhouette_score": result["silhouette_score"],
        "cluster_sizes": result["labels"].value_counts().sort_index().to_dict(),
    })
