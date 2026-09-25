"""Streamlit dashboard for the trained customer intelligence models."""

from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_dataset, project_path
from src.features.build_features import get_model_features

DATA_PATH = project_path("data/raw/E-commerce_Customer_Segmentation_2026.csv")
MODEL_PATHS = {
    "Segmentation": project_path("models/customer_segmentation.joblib"),
    "Churn": project_path("models/churn_model.joblib"),
    "CLV": project_path("models/clv_model.joblib"),
}


@st.cache_data
def load_customer_data() -> pd.DataFrame:
    return load_dataset(DATA_PATH)


@st.cache_resource
def load_models() -> dict:
    missing = [str(path) for path in MODEL_PATHS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing trained model files. Generate these files first:\n"
            + "\n".join(missing)
        )
    return {name: joblib.load(path) for name, path in MODEL_PATHS.items()}


def score_customers(data: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Return the source data with predictions from all three artifacts."""
    scored = data.copy()
    churn_features = get_model_features(scored, "churn_risk_category")
    churn_model = models["Churn"]
    scored["predicted_churn_probability"] = churn_model.predict_proba(churn_features)[:, 1]
    scored["predicted_churn_risk"] = pd.cut(
        scored["predicted_churn_probability"],
        bins=[-0.01, 0.25, 0.50, 0.75, 1.0],
        labels=["Low", "Moderate", "High", "Very High"],
    )

    clv_features = get_model_features(scored, "customer_lifetime_value_usd")
    scored["predicted_clv_usd"] = models["CLV"].predict(clv_features).clip(min=0)

    segmentation = models["Segmentation"]
    segment_input = scored[segmentation["feature_columns"]].apply(pd.to_numeric, errors="coerce")
    transformed = segmentation["transformer"].transform(segment_input)
    scored["predicted_segment"] = segmentation["model"].predict(transformed)
    return scored


def render_overview(data: pd.DataFrame) -> None:
    st.subheader("Customer overview")
    columns = st.columns(4)
    columns[0].metric("Customers", f"{len(data):,}")
    columns[1].metric("Total spend", f"${data['total_spent_usd'].sum():,.0f}")
    columns[2].metric("Average CLV", f"${data['customer_lifetime_value_usd'].mean():,.0f}")
    columns[3].metric("Average satisfaction", f"{data['satisfaction_score'].mean():.2f}/5")

    left, right = st.columns(2)
    with left:
        st.caption("Existing churn-risk category")
        st.bar_chart(data["churn_risk_category"].value_counts())
    with right:
        st.caption("Customer value category")
        st.bar_chart(data["customer_value_category"].value_counts())


def render_segments(scored: pd.DataFrame) -> None:
    st.subheader("Predicted customer segments")
    counts = scored["predicted_segment"].value_counts().sort_index()
    st.bar_chart(counts)
    profile_columns = [
        "predicted_segment", "total_purchases", "avg_order_value_usd",
        "days_since_last_purchase", "customer_lifetime_value_usd",
        "satisfaction_score", "predicted_churn_probability",
    ]
    st.dataframe(
        scored[profile_columns].groupby("predicted_segment").mean().round(2),
        use_container_width=True,
    )


def render_risk(scored: pd.DataFrame) -> None:
    st.subheader("Churn-risk alerts")
    threshold = st.slider("Alert threshold", 0.0, 1.0, 0.75, 0.05)
    high_risk = scored[scored["predicted_churn_probability"] >= threshold].sort_values(
        "predicted_churn_probability", ascending=False
    )
    st.metric("Customers above threshold", f"{len(high_risk):,}")
    display_columns = [
        "customer_id", "predicted_churn_probability", "predicted_churn_risk",
        "days_since_last_purchase", "total_purchases", "customer_lifetime_value_usd",
        "satisfaction_score",
    ]
    st.dataframe(high_risk[display_columns].head(100), use_container_width=True)


def render_clv(scored: pd.DataFrame) -> None:
    st.subheader("Predicted customer lifetime value")
    columns = st.columns(3)
    columns[0].metric("Predicted total CLV", f"${scored['predicted_clv_usd'].sum():,.0f}")
    columns[1].metric("Predicted average CLV", f"${scored['predicted_clv_usd'].mean():,.0f}")
    columns[2].metric("Top 10% average", f"${scored['predicted_clv_usd'].quantile(.9):,.0f}")
    clv_values = scored["predicted_clv_usd"].dropna()
    if clv_values.empty:
        st.info("No CLV predictions are available for the selected customers.")
        return
    bucket_count = min(10, clv_values.nunique())
    if bucket_count < 2:
        st.info("At least two distinct CLV values are required to show the distribution.")
        return
    clv_distribution = (
        scored.assign(
            clv_bucket=pd.qcut(
                scored["predicted_clv_usd"],
                bucket_count,
                duplicates="drop",
            ).astype("string")
        )
        .dropna(subset=["clv_bucket"])
        .groupby("clv_bucket", observed=True)["predicted_clv_usd"]
        .mean()
        .rename("average_predicted_clv_usd")
        .to_frame()
    )
    st.bar_chart(clv_distribution)


def render_lookup(scored: pd.DataFrame) -> None:
    st.subheader("Customer lookup")
    customer_id = st.selectbox("Customer ID", scored["customer_id"].tolist())
    customer = scored.loc[scored["customer_id"].eq(customer_id)].iloc[0]
    columns = st.columns(3)
    columns[0].metric("Predicted churn probability", f"{customer['predicted_churn_probability']:.1%}")
    columns[1].metric("Predicted CLV", f"${customer['predicted_clv_usd']:,.2f}")
    columns[2].metric("Predicted segment", str(customer["predicted_segment"]))
    st.dataframe(customer.to_frame("value"), use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="E-Commerce Customer Intelligence", layout="wide")
    st.title("E-Commerce Customer Intelligence")
    st.caption("Segmentation, churn-risk prediction, and customer lifetime value")
    try:
        data = load_customer_data()
        models = load_models()
        scored = score_customers(data, models)
    except (FileNotFoundError, ValueError, KeyError) as error:
        st.error(str(error))
        st.info("Run the three training commands from the project root, then refresh this page.")
        st.stop()

    with st.sidebar:
        st.header("Filters")
        countries = st.multiselect(
            "Country", sorted(data["country"].dropna().unique()), default=[]
        )
        if countries:
            scored = scored[scored["country"].isin(countries)]
        st.download_button(
            "Download scored customers",
            scored.to_csv(index=False).encode("utf-8"),
            "scored_customers.csv",
            "text/csv",
        )

    render_overview(scored)
    overview, segments, risk, clv, lookup = st.tabs(
        ["Overview", "Segments", "Churn risk", "CLV", "Customer lookup"]
    )
    with overview:
        st.dataframe(scored.head(100), use_container_width=True)
    with segments:
        render_segments(scored)
    with risk:
        render_risk(scored)
    with clv:
        render_clv(scored)
    with lookup:
        render_lookup(scored)


if __name__ == "__main__":
    main()
