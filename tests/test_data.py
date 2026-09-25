import pandas as pd
import pytest

from src.features.build_features import get_model_features
from src.models.segment_customers import segment_customers
from src.models.train_churn import make_churn_target


def test_churn_target_is_binary_and_derived_columns_are_removed():
    data = pd.DataFrame({
        "customer_id": ["a", "b", "c", "d"],
        "churn_risk_category": ["Very High", "Low", "High", "Medium"],
        "churn_risk_score": [90, 2, 80, 30],
        "total_purchases": [1, 2, 3, 4],
    })
    assert make_churn_target(data).tolist() == [1, 0, 1, 0]
    features = get_model_features(data, "churn_risk_category")
    assert "churn_risk_score" not in features
    assert "churn_risk_category" not in features


def test_segmentation_returns_profiles():
    rows = []
    for i in range(8):
        rows.append({
            "total_purchases": i + 1, "avg_order_value_usd": 10 + i,
            "days_since_last_purchase": 100 - i, "return_count": i % 2,
            "complaint_count": 0, "satisfaction_score": 3 + i % 3,
            "email_open_rate": 0.1 + i / 20, "click_through_rate": 0.1,
            "conversion_rate": 0.05, "tenure_months": i + 1,
        })
    result = segment_customers(pd.DataFrame(rows), n_clusters=2)
    assert len(result["labels"]) == 8
    assert result["profiles"].shape[0] == 2
    assert -1 <= result["silhouette_score"] <= 1


def test_segmentation_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing segmentation columns"):
        segment_customers(pd.DataFrame({"total_purchases": [1, 2]}))
