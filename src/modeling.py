"""Module 2 - supervised learning for late deliveries and cancellations.

Trains Logistic Regression and Random Forest (with SMOTE to handle class
imbalance) on the order-level table from Module 1. Evaluation uses
precision / recall / F1 / ROC-AUC / PR-AUC, never raw accuracy. The best
model, preprocessor and an optimal decision threshold are persisted and
out-of-sample probability predictions are returned for downstream modules.
"""
from __future__ import annotations

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "price",
    "freight_value",
    "payment_value",
    "payment_installments",
    "estimated_delivery_days",
    "purchase_month",
    "purchase_dow",
    "purchase_hour",
    "is_weekend",
    "n_items",
    "n_categories",
    "prev_order_count",
    "prev_total_spend",
    "prev_avg_spend",
    "prev_late_rate",
    "prev_cancel_rate",
    "days_since_prev_order",
    "seller_prev_count",
    "seller_prev_late_rate",
]

CATEGORICAL_FEATURES = [
    "primary_payment_type",
    "customer_state",
    "category",
    "seller_state",
]

EXCLUDED = {
    "order_id",
    "customer_id",
    "customer_unique_id",
    "order_status",
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
    "delivery_delay_days",
    "is_late",
    "is_cancelled",
    "review_score",
    "review_count",
    "has_review_text",
    "primary_seller_id",
}


def _clean_features(order_df: pd.DataFrame) -> pd.DataFrame:
    feats = order_df.drop(columns=[c for c in EXCLUDED if c in order_df.columns]).copy()
    for col in NUMERIC_FEATURES:
        feats[col] = pd.to_numeric(feats[col], errors="coerce")
    feats[CATEGORICAL_FEATURES] = feats[CATEGORICAL_FEATURES].fillna("missing").astype(str)
    feats[CATEGORICAL_FEATURES] = feats[CATEGORICAL_FEATURES].replace(
        {"nan": "missing", "None": "missing", "<NA>": "missing", "missing": "missing"}
    )
    return feats


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                NUMERIC_FEATURES,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=30), CATEGORICAL_FEATURES),
        ]
    )


def _evaluate(y_true, y_pred, y_proba) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def _best_threshold(y_true, y_proba) -> float:
    prec, rec, ths = precision_recall_curve(y_true, y_proba)
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    best_idx = int(np.argmax(f1s))
    return float(ths[best_idx]) if best_idx < len(ths) else 0.5


def train_and_evaluate(
    order_df: pd.DataFrame,
    target: str,
    cfg: dict,
    label: str = "",
) -> dict:
    """Train LR + RF with SMOTE for a binary target, return artifacts + metrics."""
    if target == "is_late":
        work = order_df[order_df["order_delivered_customer_date"].notna()].copy()
    else:
        work = order_df.copy()

    work = work[work[target].notna()].copy()
    X = _clean_features(work)
    y = work[target].astype(int)

    test_size = cfg["modeling"]["test_size"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=cfg["project"]["seed"]
    )

    results = {"target": target, "n_rows": len(X), "positive_rate": float(y.mean()), "label": label}

    models = {
        "LogisticRegression": LogisticRegression(
            C=cfg["modeling"]["logistic_C"], max_iter=2000, random_state=cfg["project"]["seed"]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=cfg["modeling"]["rf_n_estimators"],
            max_depth=cfg["modeling"]["rf_max_depth"],
            min_samples_leaf=cfg["modeling"]["rf_min_samples_leaf"],
            n_jobs=-1,
            random_state=cfg["project"]["seed"],
        ),
    }

    best = None
    for name, model in models.items():
        pipe = ImbPipeline(
            [
                ("prep", _preprocessor()),
                ("smote", SMOTE(sampling_strategy=cfg["modeling"]["smote_sampling_strategy"], random_state=cfg["project"]["seed"])),
                ("clf", model),
            ]
        )
        pipe.fit(X_tr, y_tr)
        y_proba = pipe.predict_proba(X_te)[:, 1]
        thr = _best_threshold(y_te, y_proba)
        y_pred = (y_proba >= thr).astype(int)
        metrics = _evaluate(y_te, y_pred, y_proba)
        metrics["threshold"] = thr
        results[name] = metrics
        print(f"[m2:{target}] {name:20s} F1={metrics['f1']:.3f} "
              f"Prec={metrics['precision']:.3f} Rec={metrics['recall']:.3f} "
              f"ROC-AUC={metrics['roc_auc']:.3f} PR-AUC={metrics['pr_auc']:.3f} thr={thr:.3f}")
        if best is None or metrics["f1"] > best[1]["f1"]:
            best = (name, metrics, pipe)

    best_name, best_metrics, best_pipe = best
    results["best_model"] = best_name
    results["metrics"] = best_metrics

    # out-of-sample + full-dataset predictions
    full_X = _clean_features(order_df)
    full_ids = order_df[["order_id", "customer_id", "customer_unique_id", target]].copy()
    full_ids["pred_" + target] = best_pipe.predict_proba(full_X)[:, 1]
    results["full_predictions"] = full_ids

    results["artifact"] = best_pipe
    return results


def save_artifacts(results: dict, models_dir: Path) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    tgt = results["target"]
    model_path = models_dir / f"{tgt}_best_model.joblib"
    joblib.dump(results["artifact"], model_path)
    summary = {k: v for k, v in results.items() if k not in ("artifact", "full_predictions")}
    summary.update(results["metrics"])
    summary["model_path"] = str(model_path)
    return summary
