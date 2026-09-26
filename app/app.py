"""Streamlit dashboard for customer intelligence and behavioural analytics."""
from pathlib import Path
import sys
import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_dataset, project_path
from src.features.build_features import get_risk_features, get_spending_features, get_value_category_features

DATA_PATH = project_path("data/raw/E-commerce_Customer_Segmentation_2026.csv")
MODEL_PATHS = {
    "Segmentation": project_path("models/customer_segmentation.joblib"),
    "Risk": project_path("models/risk_model.joblib"),
    "Spending": project_path("models/spending_model.joblib"),
    "Value": project_path("models/value_category_model.joblib"),
}

@st.cache_data
def load_customer_data():
    return load_dataset(DATA_PATH)

@st.cache_resource
def load_models():
    missing = [str(p) for p in MODEL_PATHS.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing trained model files. Run the four training commands first:\n" + "\n".join(missing))
    return {name: joblib.load(path) for name, path in MODEL_PATHS.items()}

def score_customers(data, models):
    scored = data.copy()
    risk_model = models["Risk"]
    risk_X = get_risk_features(scored)
    scored["predicted_risk_category"] = risk_model.predict(risk_X)
    risk_probs = risk_model.predict_proba(risk_X)
    risk_classes = list(risk_model.classes_)
    high_indices = [i for i, c in enumerate(risk_classes) if c in {"High", "Very High"}]
    scored["predicted_high_risk_probability"] = risk_probs[:, high_indices].sum(axis=1) if high_indices else 0.0

    spending_X = get_spending_features(scored)
    scored["predicted_spending_usd"] = pd.Series(models["Spending"].predict(spending_X), index=scored.index).clip(lower=0)

    value_X = get_value_category_features(scored)
    scored["predicted_value_category"] = models["Value"].predict(value_X)
    value_probs = models["Value"].predict_proba(value_X)
    scored["value_prediction_confidence"] = value_probs.max(axis=1)

    segmentation = models["Segmentation"]
    seg_input = scored[segmentation["feature_columns"]].apply(pd.to_numeric, errors="coerce")
    scored["predicted_segment"] = segmentation["model"].predict(segmentation["transformer"].transform(seg_input))
    return scored

def render_overview(data):
    st.subheader("Customer overview")
    cols = st.columns(4)
    cols[0].metric("Customers", f"{len(data):,}")
    cols[1].metric("Actual total spend", f"${data['total_spent_usd'].sum():,.0f}")
    cols[2].metric("Predicted spend", f"${data['predicted_spending_usd'].sum():,.0f}")
    cols[3].metric("High-risk probability >= 50%", f"{(data['predicted_high_risk_probability'] >= .5).sum():,}")

def render_segments(data):
    st.subheader("Exploratory customer segments")
    st.bar_chart(data["predicted_segment"].value_counts().sort_index())
    cols = ["predicted_segment", "total_purchases", "avg_order_value_usd", "days_since_last_purchase", "satisfaction_score", "predicted_spending_usd"]
    st.dataframe(data[cols].groupby("predicted_segment").mean().round(2), width="stretch")

def render_risk(data):
    st.subheader("Predicted behavioural risk category")
    st.caption("This predicts the dataset's engineered risk category; it is not future churn prediction.")
    st.bar_chart(data["predicted_risk_category"].value_counts())
    threshold = st.slider("High-risk probability threshold", 0.0, 1.0, 0.5, 0.05)
    high = data[data["predicted_high_risk_probability"] >= threshold].sort_values("predicted_high_risk_probability", ascending=False)
    st.metric("Customers above threshold", f"{len(high):,}")
    st.dataframe(high[["customer_id", "predicted_risk_category", "predicted_high_risk_probability", "days_since_last_purchase", "satisfaction_score"]].head(100), width="stretch")

def render_spending(data):
    st.subheader("Customer spending estimation")
    cols = st.columns(3)
    cols[0].metric("Actual average spend", f"${data['total_spent_usd'].mean():,.2f}")
    cols[1].metric("Predicted average spend", f"${data['predicted_spending_usd'].mean():,.2f}")
    cols[2].metric("Mean absolute error", f"${(data['predicted_spending_usd'] - data['total_spent_usd']).abs().mean():,.2f}")
    st.scatter_chart(data[["total_spent_usd", "predicted_spending_usd"]])

def render_value(data):
    st.subheader("Customer value-category classification")
    st.bar_chart(data["predicted_value_category"].value_counts())
    st.metric("Average prediction confidence", f"{data['value_prediction_confidence'].mean():.1%}")
    st.dataframe(data[["customer_id", "customer_value_category", "predicted_value_category", "value_prediction_confidence"]].head(100), width="stretch")

def render_lookup(data):
    st.subheader("Customer lookup")
    customer_id = st.selectbox("Customer ID", data["customer_id"].tolist())
    customer = data.loc[data["customer_id"].eq(customer_id)].iloc[0]
    cols = st.columns(4)
    cols[0].metric("Predicted spending", f"${customer['predicted_spending_usd']:,.2f}")
    cols[1].metric("Predicted value", str(customer["predicted_value_category"]))
    cols[2].metric("Risk category", str(customer["predicted_risk_category"]))
    cols[3].metric("Segment", str(customer["predicted_segment"]))
    profile = customer.to_frame("value").astype({"value": "string"})
    st.dataframe(profile, width="stretch")

def main():
    st.set_page_config(page_title="E-Commerce Customer Intelligence", layout="wide")
    st.title("E-Commerce Customer Intelligence")
    st.caption("Segmentation, spending prediction, value-category prediction, and behavioural risk modelling")
    try:
        data = load_customer_data()
        models = load_models()
        scored = score_customers(data, models)
    except (FileNotFoundError, ValueError, KeyError) as error:
        st.error(str(error))
        st.stop()
    with st.sidebar:
        st.header("Filters")
        countries = st.multiselect("Country", sorted(data["country"].dropna().unique()), default=[])
        if countries:
            scored = scored[scored["country"].isin(countries)]
        st.download_button("Download scored customers", scored.to_csv(index=False).encode("utf-8"), "scored_customers.csv", "text/csv")
    render_overview(scored)
    overview, segments, risk, spending, value, lookup = st.tabs(["Overview", "Segments", "Risk", "Spending", "Value", "Customer lookup"])
    with overview:
        st.dataframe(scored.head(100), width="stretch")
    with segments:
        render_segments(scored)
    with risk:
        render_risk(scored)
    with spending:
        render_spending(scored)
    with value:
        render_value(scored)
    with lookup:
        render_lookup(scored)

if __name__ == "__main__":
    main()
