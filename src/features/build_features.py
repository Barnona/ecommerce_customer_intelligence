import pandas as pd

DERIVED_COLUMNS = {
    "customer_segment", "segment_category", "age_group", "satisfaction_level",
    "loyalty_tier", "customer_value_category", "activity_status", "health_status",
    "churn_risk_category", "rfm_category", "profitability_category",
    "engagement_level", "behavior_segment", "device_preference", "clv_category",
    "recency_score", "frequency_score", "monetary_score", "rfm_score",
    "churn_risk_score", "customer_health_score",
}

SPENDING_TARGET = "total_spent_usd"
VALUE_TARGET = "customer_value_category"
RISK_TARGET = "churn_risk_category"

SPENDING_LEAKAGE_COLUMNS = {
    SPENDING_TARGET, "total_purchases", "avg_order_value_usd",
    "customer_lifetime_value_usd", "customer_profitability_usd",
    "customer_value_category", "customer_acquisition_cost_usd",
    "monetary_score", "rfm_score", "rfm_category", "clv_category",
    "profitability_category", "customer_segment", "segment_category",
}

VALUE_LEAKAGE_COLUMNS = {
    VALUE_TARGET, "total_spent_usd", "total_purchases", "avg_order_value_usd",
    "customer_lifetime_value_usd", "customer_profitability_usd",
    "customer_acquisition_cost_usd", "monetary_score", "rfm_score",
    "rfm_category", "clv_category", "profitability_category",
    "customer_segment", "segment_category",
}

RISK_LEAKAGE_COLUMNS = {
    RISK_TARGET, "churn_risk_score", "customer_health_score",
    "activity_status", "health_status", "segment_category",
    "customer_segment", "customer_value_category", "customer_lifetime_value_usd",
    "customer_profitability_usd", "profitability_category", "clv_category",
    "rfm_score", "rfm_category", "monetary_score", "frequency_score",
    "recency_score",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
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


def model_features(df: pd.DataFrame, target: str, extra_excluded=None) -> pd.DataFrame:
    data = build_features(df)
    excluded = {"customer_id", target, *DERIVED_COLUMNS}
    if extra_excluded:
        excluded.update(extra_excluded)
    return data.drop(columns=[c for c in excluded if c in data.columns], errors="ignore")


def get_spending_features(df: pd.DataFrame) -> pd.DataFrame:
    return model_features(df, SPENDING_TARGET, SPENDING_LEAKAGE_COLUMNS)


def get_value_category_features(df: pd.DataFrame) -> pd.DataFrame:
    return model_features(df, VALUE_TARGET, VALUE_LEAKAGE_COLUMNS)


def get_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    return model_features(df, RISK_TARGET, RISK_LEAKAGE_COLUMNS)


def get_segmentation_features(df: pd.DataFrame, feature_columns) -> pd.DataFrame:
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing segmentation columns: {missing}")
    return df[feature_columns].copy()
