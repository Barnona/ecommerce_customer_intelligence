"""Leakage-aware churn classification training."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluation.evaluate_classification import evaluate_classifier
from src.features.build_features import get_model_features
from src.data.load_data import load_dataset, project_path


def make_churn_target(data: pd.DataFrame, target: str = "churn_risk_category") -> pd.Series:
    """Convert risk categories to a business-facing binary target."""
    if target not in data:
        raise ValueError(f"Missing churn target column: {target}")
    if target == "churn":
        return data[target].astype(int)
    return data[target].isin({"High", "Very High"}).astype(int)


def _preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])


def train_churn_model(
    data: pd.DataFrame,
    model_path: str | Path | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and evaluate logistic regression and random forest, selecting ROC-AUC."""
    y = make_churn_target(data)
    X = get_model_features(data, "churn_risk_category")
    if X.shape[1] == 0:
        raise ValueError("No usable churn predictors remain after leakage removal")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=250, random_state=random_state, class_weight="balanced", n_jobs=-1
        ),
    }
    results = {}
    best_name, best_pipeline, best_auc = "", None, -1.0
    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocessor", _preprocessor(X_train)), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        metrics = evaluate_classifier(y_test, predictions, probabilities)
        results[name] = metrics
        if metrics["roc_auc"] > best_auc:
            best_name, best_pipeline, best_auc = name, pipeline, metrics["roc_auc"]
    if model_path:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, model_path)
    final_probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    final_predictions = (final_probabilities >= 0.5).astype(int)
    return {
        "model": best_pipeline, "best_model": best_name, "metrics": results,
        "classification_report": classification_report(y_test, final_predictions, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, final_predictions).tolist(),
        "roc_auc": roc_auc_score(y_test, final_probabilities),
        "feature_columns": X.columns.tolist(),
    }


if __name__ == "__main__":
    result = train_churn_model(
        load_dataset("data/raw/E-commerce_Customer_Segmentation_2026.csv"),
        project_path("models/churn_model.joblib"),
    )
    print({"best_model": result["best_model"], "roc_auc": result["roc_auc"]})
