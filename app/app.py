"""Customer Intelligence Platform - Streamlit dashboard.

Launch with:  streamlit run app/app.py
Reads the pipeline's outputs in data/processed and data/outputs, so run
`python pipeline/run_pipeline.py` once first.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import modeling  # noqa: E402

sns.set_theme(style="whitegrid")
PALETTE = sns.color_palette("tab10")


@st.cache_data(show_spinner=False)
def load_config() -> dict:
    with open(PROJECT_ROOT / "pipeline" / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data(show_spinner=False)
def load_table(path: str) -> pd.DataFrame | None:
    p = PROJECT_ROOT / path
    if not p.exists():
        return None
    if p.suffix == ".csv":
        return pd.read_csv(p)
    return pd.read_parquet(p)


CFG = load_config()

FINAL = load_table(CFG["paths"]["final_table"])
ENRICHED = load_table(CFG["paths"]["enriched_table"])
CUSTOMER = load_table(CFG["paths"]["customer_features"])
ORDER = load_table(CFG["paths"]["order_features"])
PROFILES = load_table(CFG["paths"]["cluster_profiles"])
MODEL_SUMMARY = load_table("data/outputs/predictions/model_summary.csv")
REVIEW_PREDS = load_table("data/outputs/sentiment/review_predictions.csv")
INTEGRATION = load_table(CFG["paths"]["integration_report"])

st.set_page_config(page_title="Customer Intelligence Platform", layout="wide")

st.sidebar.title("Customer Intelligence")
st.sidebar.caption("Olist Brazilian E-Commerce")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Customers & Segments", "Delivery Risk", "Sentiment", "Integration Story"],
)

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Regenerate data"):
    with st.spinner("Running pipeline — this can take several minutes..."):
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "pipeline" / "run_pipeline.py")],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True,
        )
    st.sidebar.code(proc.stdout[-2500:])
    if proc.returncode == 0:
        st.cache_data.clear()
        st.success("Pipeline finished. Reloading data...")
        st.rerun()
    else:
        st.error("Pipeline failed — see log above.")

if FINAL is None:
    st.warning("No outputs found yet. Run `python pipeline/run_pipeline.py` first, "
               "or click **🔄 Regenerate data** in the sidebar.")
    st.stop()


def kpi_row(kpis: list[tuple[str, str]]) -> None:
    cols = st.columns(len(kpis))
    for col, (label, value) in zip(cols, kpis):
        col.metric(label, value)


def fig_note(fig) -> None:
    st.pyplot(fig)


# ---------------------------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------------------------
if page == "Overview":
    st.title("Overview — Business at a glance")
    st.write("The golden customer table produced by **Module 1** after cleaning, outlier capping, "
             "and RFM + delivery feature engineering.")

    n_cust = len(FINAL)
    n_orders = len(ORDER)
    gmv = FINAL["monetary"].sum()
    late_rate = ORDER["is_late"].mean()
    cancel_rate = ORDER["is_cancelled"].mean()
    avg_review = ORDER["review_score"].dropna().mean()

    kpi_row([
        ("Customers", f"{n_cust:,}"),
        ("Orders", f"{n_orders:,}"),
        ("GMV", f"R$ {gmv:,.0f}"),
        ("Late rate", f"{late_rate:.1%}"),
        ("Cancellation rate", f"{cancel_rate:.2%}"),
        ("Avg review score", f"{avg_review:.2f}"),
    ])

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Review score distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        counts = ORDER.dropna(subset=["review_score"])["review_score"].value_counts().sort_index()
        sns.barplot(x=counts.index, y=counts.values, ax=ax, palette="viridis")
        ax.set_xlabel("Review score"); ax.set_ylabel("count")
        fig_note(fig)
    with c2:
        st.subheader("Delivery delay (days)")
        fig, ax = plt.subplots(figsize=(7, 4))
        delay = ORDER[ORDER["order_delivered_customer_date"].notna()]["delivery_delay_days"]
        lo, hi = delay.quantile(0.01), delay.quantile(0.99)
        sns.histplot(delay.clip(lower=lo, upper=hi), ax=ax, bins=60, color="steelblue")
        ax.axvline(0, color="red", ls="--", label="on-time threshold")
        ax.set_xlabel("delivery delay (days)"); ax.legend()
        fig_note(fig)

    st.subheader("RFM distributions")
    c1, c2, c3 = st.columns(3)
    for col, feat, title in [(c1, "recency_days", "Recency (days)"),
                             (c2, "frequency", "Frequency (orders)"),
                             (c3, "monetary", "Monetary (R$)")]:
        with col:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            s = FINAL[feat]
            sns.histplot(s.clip(upper=s.quantile(0.98)), ax=ax, bins=40)
            ax.set_title(title)
            fig_note(fig)


# ---------------------------------------------------------------------------
# CUSTOMERS & SEGMENTS
# ---------------------------------------------------------------------------
elif page == "Customers & Segments":
    st.title("Customers & Segments — Module 3")
    st.write("PCA (95% variance) + K-Means on the RFM/behavioral features and Module 2 risk scores. "
             "Elbow + Silhouette justify the cluster count; each cluster maps to a business persona.")

    prof = PROFILES.copy()
    prof["share_pct"] = prof["share_pct"].round(2)
    kpi_row([
        ("Segments", f"{len(prof)}"),
        ("Customers", f"{FINAL['cluster_id'].value_counts().sum():,}"),
        ("Largest segment", prof.loc[prof["share_pct"].idxmax(), "persona"]),
        ("Smallest segment", prof.loc[prof["share_pct"].idxmin(), "persona"]),
    ])

    st.subheader("Segment profiles")
    cols = [c for c in ["cluster_id", "persona", "size", "share_pct", "monetary", "frequency",
                        "recency_days", "avg_review_score", "late_order_rate", "risk_is_late"]
            if c in prof.columns]
    st.dataframe(prof[cols].round(3), width="stretch")

    st.subheader("Customers in PCA space (colored by cluster)")
    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(ENRICHED["pc1"], ENRICHED["pc2"], c=ENRICHED["cluster_id"],
                    cmap="tab10", s=6, alpha=0.55)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.colorbar(sc, ax=ax, label="cluster_id")
    fig_note(fig)

    st.subheader("Persona vs. key KPIs")
    fig, ax = plt.subplots(figsize=(10, 5))
    agg = FINAL.groupby("persona").agg(
        customers=("customer_id", "count"),
        avg_monetary=("monetary", "mean"),
        late_rate=("late_order_rate", "mean"),
        avg_review=("avg_review_score", "mean"),
    ).reset_index()
    sns.barplot(data=agg, x="persona", y="avg_monetary", ax=ax, palette="viridis")
    ax.set_ylabel("avg monetary (R$)"); plt.xticks(rotation=15)
    fig_note(fig)


# ---------------------------------------------------------------------------
# DELIVERY RISK
# ---------------------------------------------------------------------------
elif page == "Delivery Risk":
    st.title("Delivery Risk — Module 2")
    st.write("SMOTE + Logistic Regression / Random Forest for two imbalanced tasks: "
             "**late deliveries** (6.6%) and **order cancellations** (0.6%). "
             "Evaluated with precision / recall / F1 / ROC-AUC, never accuracy.")

    if MODEL_SUMMARY is None:
        st.warning("No model summary found.")
    else:
        ms = MODEL_SUMMARY.set_index("target")
        show = [c for c in ["best_model", "precision", "recall", "f1", "roc_auc", "pr_auc", "threshold"]
                if c in ms.columns]
        st.subheader("Best model per task (test set)")
        st.dataframe(ms[show].round(3), width="stretch")

        kpi_row([
            ("Late: F1", f"{ms.loc['is_late', 'f1']:.3f}"),
            ("Late: ROC-AUC", f"{ms.loc['is_late', 'roc_auc']:.3f}"),
            ("Cancel: F1", f"{ms.loc['is_cancelled', 'f1']:.3f}"),
            ("Cancel: ROC-AUC", f"{ms.loc['is_cancelled', 'roc_auc']:.3f}"),
        ])

    st.subheader("Top predictive signals (late-delivery model)")
    try:
        import joblib
        pipe = joblib.load(PROJECT_ROOT / CFG["paths"]["models_dir"] / "is_late_best_model.joblib")
        rf = pipe.named_steps["clf"]
        cat_names = pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out()
        feat_names = list(modeling.NUMERIC_FEATURES) + list(cat_names)
        imp = pd.Series(rf.feature_importances_, index=feat_names).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(9, 6))
        imp.tail(15).plot.barh(ax=ax, color="steelblue")
        ax.set_title("Random Forest feature importance")
        fig_note(fig)
    except Exception:
        st.caption("Feature-importance plot unavailable (model artifact not found).")

    st.subheader("Where is predicted risk concentrated?")
    fig, ax = plt.subplots(figsize=(9, 5))
    pred_late = FINAL.sort_values("risk_is_late")
    x = np.arange(len(pred_late)) / len(pred_late)
    ax.plot(x, pred_late["risk_is_late"].values, lw=1.5)
    ax.set_xlabel("customers (sorted by risk)")
    ax.set_ylabel("predicted late-delivery probability")
    ax.set_title("Late-delivery risk curve")
    fig_note(fig)


# ---------------------------------------------------------------------------
# SENTIMENT
# ---------------------------------------------------------------------------
elif page == "Sentiment":
    st.title("Sentiment — Module 4")
    st.write("TF-IDF + Naive Bayes / Logistic Regression classify the **actual review comments** "
             "(review_score >= 4 positive, <= 2 negative). The better model is kept.")

    review_raw = load_table("data/raw/olist_order_reviews_dataset.csv")
    st.subheader("Labelled comment distribution")
    kpi_row([
        ("Comments analysed", f"{len(REVIEW_PREDS):,}" if REVIEW_PREDS is not None else "n/a"),
        ("Avg review score", f"{ORDER['review_score'].dropna().mean():.2f}"),
        ("Predicted positive", f"{REVIEW_PREDS['pred_sentiment'].mean():.1%}" if REVIEW_PREDS is not None else "n/a"),
    ])

    st.subheader("Sentiment by persona")
    order_map = ORDER[["order_id", "customer_unique_id"]].drop_duplicates()
    if REVIEW_PREDS is not None:
        rp = REVIEW_PREDS.merge(order_map, on="order_id", how="left")
        rp = rp.merge(FINAL[["customer_id", "persona"]], left_on="customer_unique_id",
                      right_on="customer_id", how="left")
        by_persona = rp.groupby("persona")["pred_sentiment"].agg(["mean", "count"]).round(3).sort_values("mean")
        fig, ax = plt.subplots(figsize=(9, 4.5))
        by_persona["mean"].plot.bar(ax=ax, color=["tomato" if v < 0.5 else "seagreen" for v in by_persona["mean"]])
        ax.set_ylabel("avg predicted positive sentiment")
        ax.set_title("Avg predicted positive sentiment by segment")
        fig_note(fig)
        st.dataframe(by_persona, width="stretch")

    st.subheader("Sentiment vs. actual late delivery")
    late = load_table("data/outputs/predictions/predictions_is_late.parquet")[
        ["order_id", "is_late", "pred_is_late"]
    ].rename(columns={"is_late": "actual_late", "pred_is_late": "pred_late_prob"})
    merged = REVIEW_PREDS.merge(late, on="order_id", how="inner")
    pos_late = merged[merged["actual_late"] == 1]["pred_sentiment"].mean()
    pos_ontime = merged[merged["actual_late"] == 0]["pred_sentiment"].mean()
    kpi_row([
        ("Positive reviews on-time", f"{pos_ontime:.1%}"),
        ("Positive reviews late", f"{pos_late:.1%}"),
        ("Negative review rate, late", f"{1 - pos_late:.1%}"),
    ])
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Contingency: actual late × predicted sentiment")
        table = pd.crosstab(
            merged["actual_late"].map({1: "late", 0: "on_time"}),
            merged["pred_sentiment"].map({1: "positive", 0: "negative"}),
        )
        st.dataframe(table, width="stretch")
    with c2:
        st.write("""
**Takeaway:** late orders produce dramatically fewer positive reviews.
This is the link that connects Modules 2 and 4 — and it drives the
churn-risk segment in Module 3.
""")


# ---------------------------------------------------------------------------
# INTEGRATION
# ---------------------------------------------------------------------------
else:
    st.title("Integration Story — One project, one narrative")
    st.markdown(
        "> **late deliveries → negative reviews → churn-risk segment**\n\n"
        "Each module feeds the next: Module 1 features → Module 2 risk probabilities → "
        "Module 3 segments → Module 4 sentiment, closing the loop."
    )

    if INTEGRATION is not None:
        st.subheader("Segment-level integration report")
        st.dataframe(INTEGRATION.round(3), width="stretch")

        st.subheader("Persona scorecards")
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        metric_sets = [
            ("late_order_rate", "Late-order rate", "Reds_r"),
            ("avg_pred_sentiment", "Avg predicted sentiment", "RdYlGn"),
            ("negative_review_rate", "Negative-review rate", "Reds"),
        ]
        for ax, (col, title, cmap) in zip(axes, metric_sets):
            s = INTEGRATION.sort_values(col)
            bars = ax.bar(s["persona"], s[col], color=sns.color_palette(cmap, len(s)))
            ax.set_title(title); ax.tick_params(axis="x", rotation=15)
        fig_note(fig)

    st.subheader("End-to-end summary")
    victims = FINAL[FINAL["persona"] == "Late-Delivery Victims"]
    hv = FINAL[FINAL["persona"] == "High-Value Shoppers"]
    kpi_row([
        ("Victim share of customers", f"{len(victims) / len(FINAL):.1%}"),
        ("Victim late rate", f"{victims['late_order_rate'].mean():.1%}"),
        ("Victim negative review rate", f"{(victims['n_negative_reviews'] > 0).mean():.1%}"),
        ("High-value avg basket", f"R$ {hv['monetary'].mean():,.0f}"),
    ])

    st.info(
        "**Business actions suggested by the model:**\n"
        "1. Proactively flag high-risk orders before checkout and adjust delivery estimates.\n"
        "2. Follow up on Late-Delivery Victims with compensation + recovery offers.\n"
        "3. Upsell High-Value Shoppers (6x basket) with loyalty incentives.\n"
        "4. Monitor sentiment as an early-warning signal for churn within segments."
    )