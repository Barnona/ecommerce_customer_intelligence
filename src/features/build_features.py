import pandas as pd


DERIVED_COLUMNS = {
    "customer_segment", "segment_category", "age_group", "satisfaction_level",
    "loyalty_tier", "customer_value_category", "activity_status", "health_status",
    "churn_risk_category", "rfm_category", "profitability_category",
    "engagement_level", "behavior_segment", "device_preference", "clv_category",
    "recency_score", "frequency_score", "monetary_score", "rfm_score",
    "churn_risk_score", "customer_health_score",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add stable, non-target features while retaining the original columns."""
    data = df.copy()
    if {"total_spent_usd", "total_purchases"}.issubset(data.columns):
        purchases = data["total_purchases"].replace(0, pd.NA)
        data["calculated_avg_order_value_usd"] = (
            data["total_spent_usd"] / purchases
        ).fillna(0)
    if {"return_count", "total_purchases"}.issubset(data.columns):
        purchases = data["total_purchases"].replace(0, pd.NA)
        data["return_rate"] = (data["return_count"] / purchases).fillna(0)
    if {"complaint_count", "total_purchases"}.issubset(data.columns):
        purchases = data["total_purchases"].replace(0, pd.NA)
        data["complaint_rate"] = (data["complaint_count"] / purchases).fillna(0)
    if {"email_open_rate", "click_through_rate", "conversion_rate"}.issubset(data.columns):
        data["engagement_rate"] = data[
            ["email_open_rate", "click_through_rate", "conversion_rate"]
        ].mean(axis=1)
    return data


def model_features(
    df: pd.DataFrame,
    target: str,
    extra_excluded: set[str] | None = None,
) -> pd.DataFrame:
    """Return predictors with identifiers, target, and known derived labels removed."""
    excluded = {"customer_id", target, *DERIVED_COLUMNS}
    if extra_excluded:
        excluded.update(extra_excluded)
    return df.drop(columns=[column for column in excluded if column in df], errors="ignore")


CHURN_LEAKAGE_COLUMNS = {
    "churn_risk_score", "churn_risk_category", "activity_status",
    "health_status", "customer_health_score",
}

CLV_LEAKAGE_COLUMNS = {
    "customer_lifetime_value_usd", "clv_category", "customer_value_category",
    "customer_profitability_usd", "profitability_category",
}


def get_model_features(
    df: pd.DataFrame,
    target: str,
    extra_excluded: set[str] | None = None,
) -> pd.DataFrame:
    """Build features and remove identifiers, labels, and target-specific leakage."""
    excluded = set(extra_excluded or set())
    if target in {"churn_risk_category", "churn"}:
        excluded.update(CHURN_LEAKAGE_COLUMNS)
    if target == "customer_lifetime_value_usd":
        excluded.update(CLV_LEAKAGE_COLUMNS)
    return model_features(build_features(df), target, excluded)
