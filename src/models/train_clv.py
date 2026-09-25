"""Leakage-aware customer lifetime value regression."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.build_features import get_model_features
from src.data.load_data import load_dataset, project_path


def _preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])


def train_clv_model(
    data: pd.DataFrame,
    model_path: str | Path | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and compare regularized linear and random forest CLV regressors."""
    target = "customer_lifetime_value_usd"
    if target not in data:
        raise ValueError(f"Missing CLV target column: {target}")
    y = pd.to_numeric(data[target], errors="coerce")
    valid = y.notna()
    X = get_model_features(data.loc[valid], target)
    y = y.loc[valid]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    candidates = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=200, random_state=random_state, n_jobs=-1, min_samples_leaf=2
        ),
    }
    results = {}
    best_name, best_pipeline, best_rmse = "", None, float("inf")
    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocessor", _preprocessor(X_train)), ("model", estimator)])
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
        "model": best_pipeline, "best_model": best_name, "metrics": results,
        "feature_columns": X.columns.tolist(),
    }


if __name__ == "__main__":
    result = train_clv_model(
        load_dataset("data/raw/E-commerce_Customer_Segmentation_2026.csv"),
        project_path("models/clv_model.joblib"),
    )
    print({"best_model": result["best_model"], "metrics": result["metrics"][result["best_model"]]})
