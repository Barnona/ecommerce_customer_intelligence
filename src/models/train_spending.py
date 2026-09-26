"""Predict customer spending from independent customer attributes."""
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.load_data import load_dataset, project_path
from src.features.build_features import SPENDING_TARGET, get_spending_features


def _preprocessor(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])


def train_spending_model(
    data: pd.DataFrame,
    model_path=None,
    random_state=42,
) -> dict[str, Any]:
    y = pd.to_numeric(data[SPENDING_TARGET], errors="coerce")
    valid = y.notna()
    X = get_spending_features(data.loc[valid])
    y = y.loc[valid]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    candidates = {
        "ridge": Ridge(alpha=10.0),
        "random_forest": RandomForestRegressor(
            n_estimators=250, min_samples_leaf=3,
            random_state=random_state, n_jobs=-1
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=250, min_samples_leaf=3,
            random_state=random_state, n_jobs=-1
        ),
    }

    results = {}
    best_name, best_pipeline, best_rmse = None, None, float("inf")

    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", _preprocessor(X_train)),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = {
            "mae": mean_absolute_error(y_test, predictions),
            "rmse": mean_squared_error(y_test, predictions) ** 0.5,
            "r2": r2_score(y_test, predictions),
        }
        results[name] = metrics

        if metrics["rmse"] < best_rmse:
            best_name, best_pipeline, best_rmse = name, pipeline, metrics["rmse"]

    if model_path:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, model_path)

    return {
        "model": best_pipeline,
        "best_model": best_name,
        "metrics": results,
        "feature_columns": X.columns.tolist(),
    }


if __name__ == "__main__":
    result = train_spending_model(
        load_dataset("data/raw/E-commerce_Customer_Segmentation_2026.csv"),
        project_path("models/spending_model.joblib"),
    )
    print({
        "best_model": result["best_model"],
        "metrics": result["metrics"][result["best_model"]],
    })
