"""Predict the dataset's engineered risk category without risk-score leakage.

This is behavioural risk-category prediction, not future churn prediction:
the supplied dataset has no future churn outcome or time horizon.
"""
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.load_data import load_dataset, project_path
from src.features.build_features import RISK_TARGET, get_risk_features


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


def train_risk_model(data: pd.DataFrame, model_path=None, random_state=42) -> dict[str, Any]:
    y = data[RISK_TARGET].astype(str)
    X = get_risk_features(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=3,
            class_weight="balanced", random_state=random_state, n_jobs=-1
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=250, min_samples_leaf=3,
            class_weight="balanced", random_state=random_state, n_jobs=-1
        ),
    }
    results = {}
    best_name, best_pipeline, best_f1 = None, None, -1
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", _preprocessor(X_train)),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = {
            "f1_weighted": f1_score(y_test, predictions, average="weighted"),
            "f1_macro": f1_score(y_test, predictions, average="macro"),
        }
        results[name] = metrics
        if metrics["f1_macro"] > best_f1:
            best_name, best_pipeline, best_f1 = name, pipeline, metrics["f1_macro"]
    final_predictions = best_pipeline.predict(X_test)
    if model_path:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, model_path)
    return {
        "model": best_pipeline,
        "best_model": best_name,
        "metrics": results,
        "classification_report": classification_report(
            y_test, final_predictions, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y_test, final_predictions).tolist(),
        "feature_columns": X.columns.tolist(),
        "classes": sorted(y.unique()),
    }


if __name__ == "__main__":
    result = train_risk_model(
        load_dataset("data/raw/E-commerce_Customer_Segmentation_2026.csv"),
        project_path("models/risk_model.joblib"),
    )
    print({
        "best_model": result["best_model"],
        "metrics": result["metrics"][result["best_model"]],
    })
