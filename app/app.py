import os
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# file paths
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "app_data")
MODEL_PATH = os.path.join(BASE, "..", "models", "final_model.pkl")

st.set_page_config(page_title="Hidden Stockouts", layout="wide")


# caching data
@st.cache_data
def load_csv(name, **kwargs):
    return pd.read_csv(os.path.join(DATA, name), **kwargs)


# loading the model once
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


bundle = load_model()
model = bundle["model"]
scored = load_csv("test_scored.csv", parse_dates=["snapshot_date"])
features = bundle["num_features"] + bundle["cat_features"]

# sidebar menu
page = st.sidebar.radio(
    "Page",
    ["Overview", "Data exploration", "Data preparation", "Model training and evaluation", "Recount dashboard", "Predict"],
)
st.sidebar.caption("Data: Retail Transactions and Stocks Data, Mendeley Data (2026), CC BY 4.0")

if page == "Overview":
    st.title("Hidden stockouts: predicting inventory record errors")
    st.write(
        "A store's system can show an item as in stock when it is not. Automatic reorders and stockout alerts "
        "trust that number, so the item silently runs out. This app scores every low-stock store-product each week "
        "and ranks which stock records are most likely to be wrong within the next 14 days, so staff can recount them first."
    )
    steps = load_csv("prep_steps.csv")
    results = load_csv("test_results.csv", index_col=0)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sales records", f"{int(steps.loc[0, 'value']):,}")
    c2.metric("Stock records", f"{int(steps.loc[1, 'value']):,}")
    c3.metric("Modelling rows", f"{int(steps.loc[6, 'value']):,}")
    c4.metric("Positive cases", f"{int(steps.loc[7, 'value']):,}")
    st.subheader("Final model")
    st.write(f"**{bundle['name']}**, decision threshold {bundle['threshold']:.4f} (flags the top 5% riskiest positions).")
    st.dataframe(results.round(4), width="stretch")

elif page == "Data exploration":
    st.title("Data exploration")
    source = st.selectbox("File", ["Sales", "Stock"])
    sample = load_csv("sales_sample.csv" if source == "Sales" else "stock_sample.csv")
    st.caption("Random sample of 20,000 rows from the original file")
    st.dataframe(sample.head(100), width="stretch")
    st.subheader("Statistical summary")
    st.dataframe(sample.describe().T, width="stretch")
    st.subheader("Distribution")
    column = st.selectbox("Column", sample.columns)
    st.plotly_chart(px.histogram(sample, x=column, nbins=50), width="stretch")

    st.subheader("Missing and zero values in the full files")
    st.dataframe(load_csv("missing_overview.csv", index_col=0), width="stretch")

    weekly = load_csv("weekly_units.csv", parse_dates=["date"])
    st.subheader("Weekly units sold and returned")
    st.plotly_chart(px.line(weekly, x="date", y=["units", "returns"]), width="stretch")

    monthly = load_csv("monthly_negative.csv")
    st.subheader("Stock records turning negative per month")
    st.plotly_chart(px.bar(monthly, x="month", y="negative_records"), width="stretch")

    corr = load_csv("feature_corr.csv", index_col=0)
    st.subheader("Correlation matrix of engineered features")
    st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, height=800), width="stretch")

elif page == "Data preparation":
    st.title("Data preparation")
    st.dataframe(load_csv("prep_steps.csv"), width="stretch", hide_index=True)
    st.markdown(
        """
- Dropped the fully empty column *Reason of Return*, the constant columns *Store Type* and *Sales Channel*, and redundant columns.
- Removed impossible sales records: zero quantity, or quantity with a zero amount.
- Stock prices recorded as 0 when stock was 0 were treated as missing and filled with the product's last known price.
- The placeholder end date 9999-12-31 was replaced with the last date in the data.
- Each sale was matched to the stock record valid on its date (as-of join on store, product and date).
- Weekly snapshots of low-stock items with recent sales were built; the target is whether the stock record becomes negative within 14 days.
- Remaining missing values were imputed with the median (with a missing indicator), numeric features were standardised and categories one-hot encoded inside a pipeline.
- Train and test were split by time with a two-week gap, so the model never sees the future.
"""
    )
    st.subheader("Train and test split")
    st.dataframe(load_csv("split_summary.csv", index_col=0), width="stretch")

elif page == "Model training and evaluation":
    st.title("Model training and evaluation")
    st.subheader("Hyperparameter tuning (cross-validated PR-AUC)")
    st.dataframe(load_csv("tuning_results.csv").round(4), width="stretch", hide_index=True)

    st.subheader("Class imbalance strategies")
    strat = load_csv("strategy_results.csv")
    st.plotly_chart(px.bar(strat, x="model", y="cv_pr_auc_mean", color="strategy", barmode="group", error_y="cv_pr_auc_std"), width="stretch")

    st.subheader("Test results (February to April 2026)")
    st.dataframe(load_csv("test_results.csv", index_col=0).round(4), width="stretch")

    curves = load_csv("pr_curves.csv")
    st.subheader("Precision-Recall curves on the test period")
    st.plotly_chart(px.line(curves, x="recall", y="precision", color="model"), width="stretch")

    imp = load_csv("feature_importance.csv", index_col=0).head(15).iloc[::-1].reset_index()
    imp.columns = ["feature", "importance"]
    st.subheader(f"Top features: {bundle['name']}")
    st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h", height=500), width="stretch")

elif page == "Recount dashboard":
    st.title("Weekly recount list")
    weeks = sorted(scored["snapshot_date"].dt.date.unique())
    c1, c2, c3 = st.columns(3)
    week = c1.selectbox("Week", weeks, index=len(weeks) - 1)
    stores = ["All stores"] + sorted(scored["Store"].unique())
    store = c2.selectbox("Store", stores)
    capacity = c3.slider("Items to recount", 10, 200, 50, step=10)

    # chosen week
    view = scored[scored["snapshot_date"].dt.date == week]
    if store != "All stores":
        view = view[view["Store"] == store]
    # riskiest items first
    top = view.sort_values("risk", ascending=False).head(capacity)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Positions scored", f"{len(view):,}")
    k2.metric("Items on recount list", f"{len(top):,}")
    k3.metric("Actual errors in the list", int(top["target"].sum()))
    k4.metric("Actual errors this week", int(view["target"].sum()))

    st.dataframe(
        top[["Store", "Product No", "category", "stock_status", "stock_on_hand", "units_28d", "store_errors_90d", "risk", "target"]]
        .rename(columns={"target": "record went negative"}),
        width="stretch", hide_index=True,
    )
    left, right = st.columns(2)
    by_store = view.groupby("Store")["risk"].mean().sort_values(ascending=False).head(15).reset_index()
    left.plotly_chart(px.bar(by_store, x="Store", y="risk", title="Average risk by store (top 15)"), width="stretch")
    right.plotly_chart(px.histogram(view, x="risk", nbins=50, title="Risk score distribution"), width="stretch")

else:
    st.title("Predict the risk for one position")
    st.write("Pick a scored position from the test period, change the inputs and see how the risk changes.")
    c1, c2, c3 = st.columns(3)
    week = c1.selectbox("Week", sorted(scored["snapshot_date"].dt.date.unique()))
    subset = scored[scored["snapshot_date"].dt.date == week]
    store = c2.selectbox("Store", sorted(subset["Store"].unique()))
    product = c3.selectbox("Product", sorted(subset[subset["Store"] == store]["Product No"].unique()))
    row = subset[(subset["Store"] == store) & (subset["Product No"] == product)].iloc[[0]].copy()

    c1, c2 = st.columns(2)
    row["stock_on_hand"] = c1.selectbox("Recorded stock on hand", [0, 1, 2], index=int(row["stock_on_hand"].iloc[0]))
    row["units_28d"] = c2.number_input("Units sold in last 28 days", 0.0, 100.0, float(row["units_28d"].iloc[0]))
    row["sales_without_record_56d"] = c1.number_input("Sales without a stock record (56 days)", 0.0, 50.0, float(row["sales_without_record_56d"].iloc[0]))
    row["store_errors_90d"] = c2.number_input("Store errors in last 90 days", 0.0, 200.0, float(row["store_errors_90d"].iloc[0]))
    # updating this feature
    row["units_per_stock"] = row["units_28d"] / (row["stock_on_hand"] + 1)

    if st.button("Predict"):
        # predicting risk
        risk = float(model.predict_proba(row[features])[:, 1][0])
        flagged = risk >= bundle["threshold"]
        st.metric("Risk score", f"{risk:.4f}")
        if flagged:
            st.error("Flagged for recount: this stock record is in the riskiest 5%.")
        else:
            st.success("Not flagged: risk below the recount threshold.")
        st.caption(f"Base rate in the test period: {scored['target'].mean():.3%}. Actual outcome for this position: {'record went negative' if row['target'].iloc[0] == 1 else 'no error'}.")
