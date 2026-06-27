"""Streamlit web app for mall customer segmentation.

Run locally with::

    streamlit run app.py

Collects a customer's age, income and spending score, assigns them to a segment
using the trained K-Means model, and visualises where they fall among all
customer segments.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import DATA_FILE, MODEL_FILE
from src.logger import get_logger
from src.model import load_artifact, predict

logger = get_logger("app")

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️", layout="centered")


@st.cache_resource
def get_artifact():
    """Load the trained model once and cache it for the session."""
    return load_artifact()


@st.cache_data
def get_data():
    """Load the customer dataset for the background scatter plot."""
    return pd.read_csv(DATA_FILE)


def main() -> None:
    st.title("🛍️ Mall Customer Segmentation")
    st.write(
        "Enter a customer's details to see which spending segment they belong to."
    )

    if not MODEL_FILE.exists():
        st.error(
            "No trained model found. Please run `python train.py` first to "
            "create the model artifact."
        )
        st.stop()

    try:
        artifact = get_artifact()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to load the model: {exc}")
        logger.exception("Model load failed in Streamlit app")
        st.stop()

    # ------------------------------------------------------------------ #
    # Input form
    # ------------------------------------------------------------------ #
    with st.form("customer_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
        with col2:
            income = st.number_input(
                "Annual income (in $1000s)", min_value=0, max_value=200, value=60, step=1
            )
        with col3:
            spending = st.number_input(
                "Spending score (1-100)", min_value=1, max_value=100, value=50, step=1
            )
        submitted = st.form_submit_button("Find Segment")

    if not submitted:
        return

    customer = pd.DataFrame([{
        "Age": age,
        "Annual_Income": income,
        "Spending_Score": spending,
    }])

    try:
        result = predict(artifact, customer)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Prediction failed: {exc}")
        logger.exception("Prediction failed in Streamlit app")
        st.stop()

    st.divider()
    st.success(f"This customer belongs to **Segment {result['cluster']}**")
    st.subheader(result["label"])

    profile = result["profile"]
    if profile:
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg age in segment", profile["avg_age"])
        c2.metric("Avg income ($1000s)", profile["avg_income"])
        c3.metric("Avg spending score", profile["avg_spending"])
        st.caption(f"Segment size: {profile['size']} customers")

    # ------------------------------------------------------------------ #
    # Visualisation: income vs spending, coloured by segment
    # ------------------------------------------------------------------ #
    st.divider()
    st.write("**Where this customer falls (income vs spending):**")

    df = get_data().copy()
    all_features = df[artifact.feature_columns]
    df["Segment"] = artifact.model.predict(
        artifact.preprocessor.transform(all_features)
    )

    try:
        import altair as alt

        base = alt.Chart(df).mark_circle(size=60, opacity=0.5).encode(
            x=alt.X("Annual_Income", title="Annual income ($1000s)"),
            y=alt.Y("Spending_Score", title="Spending score"),
            color=alt.Color("Segment:N", title="Segment"),
            tooltip=["Age", "Annual_Income", "Spending_Score", "Segment"],
        )
        point = alt.Chart(customer.assign(Spending_Score=spending)).mark_point(
            size=400, color="red", shape="diamond", filled=True
        ).encode(x="Annual_Income", y="Spending_Score")

        st.altair_chart(base + point, use_container_width=True)
        st.caption("The red diamond is the customer you entered.")
    except Exception:  # noqa: BLE001 - charting is a nice-to-have, never fatal
        st.scatter_chart(df, x="Annual_Income", y="Spending_Score", color="Segment")


if __name__ == "__main__":
    main()
