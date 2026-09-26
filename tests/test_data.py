import pandas as pd
import pytest

from src.features.build_features import get_risk_features, get_spending_features, get_value_category_features
from src.models.segment_customers import segment_customers


def test_spending_features_remove_mathematical_components():
    data = pd.DataFrame({"customer_id": ["a"], "total_spent_usd": [100.0], "total_purchases": [5], "avg_order_value_usd": [20.0], "age": [30], "country": ["India"]})
    features = get_spending_features(data)
    assert "total_spent_usd" not in features
    assert "total_purchases" not in features
    assert "avg_order_value_usd" not in features
    assert "age" in features


def test_value_features_remove_monetary_leakage():
    data = pd.DataFrame({"customer_id": ["a"], "customer_value_category": ["High"], "total_spent_usd": [100.0], "customer_lifetime_value_usd": [120.0], "age": [30]})
    features = get_value_category_features(data)
    assert "customer_value_category" not in features
    assert "total_spent_usd" not in features
    assert "customer_lifetime_value_usd" not in features


def test_risk_features_remove_risk_score():
    data = pd.DataFrame({"customer_id": ["a"], "churn_risk_category": ["High"], "churn_risk_score": [80], "days_since_last_purchase": [40], "age": [30]})
    features = get_risk_features(data)
    assert "churn_risk_category" not in features
    assert "churn_risk_score" not in features
    assert "days_since_last_purchase" in features


def test_segmentation_returns_profiles():
    rows = []
    for i in range(12):
        rows.append({"total_purchases": i + 1, "avg_order_value_usd": 10 + i, "days_since_last_purchase": 100 - i, "return_count": i % 2, "complaint_count": 0, "satisfaction_score": 3 + i % 3, "email_open_rate": 0.1 + i / 20, "click_through_rate": 0.1, "conversion_rate": 0.05, "tenure_months": i + 1})
    result = segment_customers(pd.DataFrame(rows), n_clusters=2)
    assert len(result["labels"]) == 12
    assert result["profiles"].shape[0] == 2
    assert -1 <= result["silhouette_score"] <= 1


def test_segmentation_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing segmentation columns"):
        segment_customers(pd.DataFrame({"total_purchases": [1, 2]}))
