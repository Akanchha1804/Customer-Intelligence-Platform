"""Module 1 - data cleaning and feature engineering.

Produces two tables from the raw Olist CSVs:

* ``order_features`` : order-level table with delivery / cancellation targets
  plus at-order-time and prior-behavior features (no leakage for Module 2).
* ``customer_transactions`` : one row per customer with RFM, behavioral and
  delivery-summary features (the foundation table for Modules 2-4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DATE_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

DROP_COLS = [
    "order_item_id",
    "shipping_limit_date",
    "customer_city",
    "customer_zip_code_prefix",
    "seller_city",
    "seller_zip_code_prefix",
    "review_comment_title",
    "review_creation_date",
    "review_answer_timestamp",
]

TARGET_COLS = ["is_late", "is_cancelled"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _parse_dates(orders: pd.DataFrame) -> pd.DataFrame:
    for col in DATE_COLS:
        if col in orders.columns:
            orders[col] = pd.to_datetime(orders[col], errors="coerce")
    return orders


def _cap_outliers(series: pd.Series, q: float = 0.99) -> pd.Series:
    """Cap values above the q-th quantile (IQR-style robust capping)."""
    cap = series.quantile(q)
    return series.clip(upper=cap)


def _impute_missing_deliveries(orders: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Statistical imputation of missing delivery dates.

    Uses the median delivery duration (purchase -> delivered) per seller to
    reconstruct undelivered/unknown delivery dates for orders that were in fact
    shipped, so delivery-based features can be built without dropping data.
    """
    sold = items[["order_id", "seller_id", "price", "freight_value"]]
    delivery_time = orders[["order_id", "order_purchase_timestamp", "order_delivered_customer_date"]].copy()
    delivery_time["delivery_duration"] = (
        delivery_time["order_delivered_customer_date"] - delivery_time["order_purchase_timestamp"]
    ).dt.days
    with_seller = delivery_time.merge(sold[["order_id", "seller_id"]], on="order_id", how="left")
    seller_median = (
        with_seller.groupby("seller_id")["delivery_duration"].median().rename("seller_median_duration")
    )

    orders["delivery_duration"] = (
        orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]
    ).dt.days
    orders = orders.merge(seller_median, on="seller_id", how="left")
    orders["delivery_duration"] = orders["delivery_duration"].fillna(orders["seller_median_duration"])
    missing = orders["order_delivered_customer_date"].isna() & orders["delivery_duration"].notna()
    orders.loc[missing, "order_delivered_customer_date"] = (
        orders.loc[missing, "order_purchase_timestamp"] + pd.to_timedelta(orders.loc[missing, "delivery_duration"], unit="D")
    )
    orders = orders.drop(columns=["delivery_duration", "seller_median_duration"])
    return orders


# ---------------------------------------------------------------------------
# order-level table
# ---------------------------------------------------------------------------
def build_order_table(raw: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    orders = raw["orders"].copy()
    items = raw["order_items"].copy()
    payments = raw["order_payments"].copy()
    reviews = raw["order_reviews"].copy()
    customers = raw["customers"].copy()
    sellers = raw["sellers"].copy()
    products = raw["products"].copy()
    category = raw["category"].copy()

    orders = _parse_dates(orders)

    # ---- per-order aggregates from items ----------------------------------
    items_sorted = items.sort_values(["order_id", "order_item_id"])
    unique_product_orders = items.drop_duplicates(["order_id", "product_id"])
    n_cat_map = unique_product_orders.groupby("order_id", sort=False).size()
    item_agg = (
        items_sorted.groupby("order_id", sort=False)
        .agg(
            n_items=("order_item_id", "count"),
            price=("price", "sum"),
            freight_value=("freight_value", "sum"),
            primary_seller_id=("seller_id", "first"),
            primary_product_id=("product_id", "first"),
        )
        .reset_index()
    )
    item_agg["n_categories"] = item_agg["order_id"].map(n_cat_map).fillna(0).astype("int64")

    # ---- per-order payment aggregates -------------------------------------
    payments_sorted = payments.sort_values(["order_id", "payment_sequential"])
    payment_agg = (
        payments_sorted.groupby("order_id", sort=False)
        .agg(
            payment_value=("payment_value", "sum"),
            payment_installments=("payment_installments", "max"),
            primary_payment_type=("payment_type", "first"),
        )
        .reset_index()
    )

    # ---- review aggregates per order --------------------------------------
    review_agg = (
        reviews.groupby("order_id", sort=False)
        .agg(
            review_score=("review_score", "mean"),
            review_count=("review_score", "count"),
            has_review_text=("review_comment_message", "count"),
        )
        .reset_index()
    )

    # ---- product category mapping -----------------------------------------
    products = products.merge(category, on="product_category_name", how="left")
    product_cat = (
        products[["product_id", "product_category_name_english"]]
        .dropna(subset=["product_category_name_english"])
        .rename(columns={"product_category_name_english": "category"})
    )

    # ---- seller state ------------------------------------------------------
    seller_state = sellers[["seller_id", "seller_state"]]

    # ---- assemble ----------------------------------------------------------
    order_df = (
        orders.merge(item_agg, on="order_id", how="left")
        .merge(payment_agg, on="order_id", how="left")
        .merge(review_agg, on="order_id", how="left")
        .merge(customers[["customer_id", "customer_state", "customer_unique_id"]], on="customer_id", how="left")
        .merge(seller_state, left_on="primary_seller_id", right_on="seller_id", how="left", suffixes=("", "_s"))
        .drop(columns=["seller_id"])
        .merge(product_cat, left_on="primary_product_id", right_on="product_id", how="left")
        .drop(columns=["product_id"])
    )
    order_df = order_df.drop(columns=[c for c in DROP_COLS if c in order_df.columns])

    # ---- delivery / cancellation targets ----------------------------------
    order_df["delivery_delay_days"] = (
        order_df["order_delivered_customer_date"] - order_df["order_estimated_delivery_date"]
    ).dt.days
    order_df["estimated_delivery_days"] = (
        order_df["order_estimated_delivery_date"] - order_df["order_purchase_timestamp"]
    ).dt.days
    order_df["is_late"] = (order_df["delivery_delay_days"] > 0).astype("int8")
    order_df["is_cancelled"] = (order_df["order_status"] == "canceled").astype("int8")

    # price/freight outlier capping
    cap_q = cfg["feature_engineering"]["outlier_cap_quantile"]
    order_df["price"] = _cap_outliers(order_df["price"].fillna(0), cap_q)
    order_df["freight_value"] = _cap_outliers(order_df["freight_value"].fillna(0), cap_q)

    # ---- date-derived features (available at order time) -------------------
    order_df["purchase_month"] = order_df["order_purchase_timestamp"].dt.month
    order_df["purchase_dow"] = order_df["order_purchase_timestamp"].dt.dayofweek
    order_df["purchase_hour"] = order_df["order_purchase_timestamp"].dt.hour
    order_df["is_weekend"] = (order_df["purchase_dow"] >= 5).astype("int8")

    # ---- prior behavior features (no leakage: only earlier orders) ---------
    order_df = _add_prior_behavior(order_df, orders)

    # clean review text flag
    order_df["has_review_text"] = order_df["has_review_text"].fillna(0).astype("int8")
    return order_df


def _add_prior_behavior(order_df: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """Customer/seller historical features computed strictly BEFORE each order."""
    hist = order_df.sort_values("order_purchase_timestamp").copy()

    # customer-level running aggregates
    hist["prev_order_count"] = hist.groupby("customer_unique_id").cumcount()
    hist["prev_total_spend"] = (
        hist.groupby("customer_unique_id")["payment_value"].cumsum().shift(1).fillna(0)
    )
    hist["prev_avg_spend"] = np.where(
        hist["prev_order_count"] > 0,
        hist["prev_total_spend"] / hist["prev_order_count"],
        0.0,
    )
    hist["prev_late_count"] = (
        hist.groupby("customer_unique_id")["is_late"].cumsum().shift(1).fillna(0)
    )
    hist["prev_cancel_count"] = (
        hist.groupby("customer_unique_id")["is_cancelled"].cumsum().shift(1).fillna(0)
    )
    prev_orders = hist["prev_order_count"].clip(lower=1)
    hist["prev_late_rate"] = hist["prev_late_count"] / prev_orders
    hist["prev_cancel_rate"] = hist["prev_cancel_count"] / prev_orders

    hist["prev_order_ts"] = hist.groupby("customer_unique_id")["order_purchase_timestamp"].shift(1)
    hist["days_since_prev_order"] = (
        hist["order_purchase_timestamp"] - hist["prev_order_ts"]
    ).dt.days.fillna(hist["estimated_delivery_days"]).clip(lower=0)

    # seller-level running aggregates
    hist["seller_prev_count"] = hist.groupby("primary_seller_id").cumcount()
    hist["seller_prev_late_rate"] = (
        hist.groupby("primary_seller_id")["is_late"].cumsum().shift(1)
        / hist.groupby("primary_seller_id").cumcount().clip(lower=1)
    ).fillna(0)

    drop_cols = [c for c in ["prev_order_ts", "primary_seller_id"] if c in hist.columns]
    return hist.drop(columns=drop_cols).reset_index(drop=True)


# ---------------------------------------------------------------------------
# customer-level table (RFM + behavior)
# ---------------------------------------------------------------------------
def build_customer_features(raw: dict[str, pd.DataFrame], order_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    cust = raw["customers"][["customer_unique_id", "customer_state"]].drop_duplicates(
        subset=["customer_unique_id"]
    )

    ref_date = order_df["order_purchase_timestamp"].max()
    valid = order_df[order_df["order_status"].isin(["delivered", "shipped", "invoiced"])].copy()
    valid["order_purchase_timestamp"] = valid["order_purchase_timestamp"].fillna(ref_date)

    grp = valid.groupby("customer_unique_id", sort=False)
    ref = ref_date
    agg_dict = {
        "recency_days": ("order_purchase_timestamp", lambda s: (ref - s.max()).days),
        "frequency": ("order_id", "count"),
        "monetary": ("payment_value", "sum"),
        "avg_order_value": ("payment_value", "mean"),
        "n_late_orders": ("is_late", "sum"),
        "late_order_rate": ("is_late", "mean"),
        "n_cancelled_orders": ("is_cancelled", "sum"),
        "cancel_order_rate": ("is_cancelled", "mean"),
        "avg_delivery_delay_days": ("delivery_delay_days", "mean"),
        "max_delivery_delay_days": ("delivery_delay_days", "max"),
        "avg_estimated_delivery_days": ("estimated_delivery_days", "mean"),
        "avg_price": ("price", "mean"),
        "avg_freight": ("freight_value", "mean"),
        "avg_items_per_order": ("n_items", "mean"),
        "avg_categories_per_order": ("n_categories", "mean"),
        "avg_review_score": ("review_score", "mean"),
        "n_reviews": ("review_count", "sum"),
        "n_reviews_with_text": ("has_review_text", "sum"),
        "has_late_delivery": ("is_late", lambda s: (s.sum() > 0).astype("int8")),
        "has_cancelled_order": ("is_cancelled", lambda s: (s.sum() > 0).astype("int8")),
        "primary_payment_type": ("primary_payment_type", "first"),
        "avg_installments": ("payment_installments", "mean"),
        "purchase_month_mode": ("purchase_month", "first"),
    }
    rfm = grp.agg(**agg_dict).reset_index()

    # product category preference (most ordered category)
    cat_pref = (
        valid[["customer_unique_id", "category"]]
        .dropna(subset=["category"])
        .sort_values("category")
        .groupby("customer_unique_id", sort=False)["category"]
        .first()
        .rename("preferred_category")
        .reset_index()
    )

    cust = cust.merge(rfm, on="customer_unique_id", how="left").merge(cat_pref, on="customer_unique_id", how="left")
    cust = cust.rename(columns={"customer_unique_id": "customer_id"})

    # fill customers with no valid orders
    num_cols = cust.select_dtypes(include=np.number).columns
    cust[num_cols] = cust[num_cols].fillna(0)

    for col in ["recency_days", "avg_delivery_delay_days", "max_delivery_delay_days", "avg_review_score"]:
        cust[col] = _cap_outliers(cust[col], cfg["feature_engineering"]["outlier_cap_quantile"])
    return cust
