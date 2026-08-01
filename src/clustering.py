"""Module 3 - unsupervised customer segmentation (PCA + K-Means).

Uses the RFM/behavioral features from Module 1 together with the Module 2
predicted risk probabilities, reduces dimensionality with PCA, and clusters
customers with K-Means. Elbow + Silhouette justify the cluster count, and
each cluster is translated into a business persona.
"""
from __future__ import annotations

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_order_value",
    "late_order_rate",
    "cancel_order_rate",
    "avg_delivery_delay_days",
    "avg_price",
    "avg_freight",
    "avg_items_per_order",
    "avg_categories_per_order",
    "avg_review_score",
    "n_reviews",
]

PERSONA_RULES = []  # kept for reference; persona logic uses z-scores in fit_clustering


def prepare_cluster_matrix(customer_df: pd.DataFrame, order_predictions: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    """Merge Module-2 risk scores into the customer table and build the matrix."""
    cust = customer_df.copy()
    for target, preds in order_predictions.items():
        col = "pred_" + target
        if "customer_unique_id" not in preds.columns:
            preds = preds.copy()
            preds["customer_unique_id"] = preds["customer_id"]
        agg = preds.groupby("customer_unique_id")[col].mean().rename(f"risk_{target}").reset_index()
        cust = cust.merge(agg, left_on="customer_id", right_on="customer_unique_id", how="left")
        cust = cust.drop(columns=["customer_unique_id"])
    cust[["risk_is_late", "risk_is_cancelled"]] = cust[["risk_is_late", "risk_is_cancelled"]].fillna(0.5)
    for c in CLUSTER_FEATURES:
        if c not in cust.columns:
            cust[c] = 0.0
    return cust


def select_k(matrix: np.ndarray, cfg: dict, seed: int) -> tuple[int, pd.DataFrame]:
    """Elbow (inertia) + Silhouette scan over k; returns best k and a results table.

    Silhouette is computed on a random subsample (it is O(n^2)) to keep the
    scan tractable on large customer bases. The chosen k must be >= 3 and must
    not produce degenerate (tiny) clusters, otherwise we fall back to the
    highest-silhouette k.
    """
    k_min, k_max = cfg["clustering"]["k_min"], cfg["clustering"]["k_max"]
    rng = np.random.default_rng(seed)
    sil_sample = matrix[rng.choice(len(matrix), size=min(8000, len(matrix)), replace=False)]

    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=5, random_state=seed)
        labels = km.fit_predict(matrix)
        sil = silhouette_score(sil_sample, km.predict(sil_sample)) if k < len(matrix) else 0.0
        sizes = np.bincount(labels, minlength=k) / len(labels)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil, "min_cluster_share": sizes.min()})
    df = pd.DataFrame(rows)

    candidates = df[(df["k"] >= 3) & (df["silhouette"] > 0.2) & (df["min_cluster_share"] >= 0.01)]
    if len(candidates) == 0:
        candidates = df[df["k"] >= 3]
    best_k = int(candidates.loc[candidates["silhouette"].idxmax(), "k"])

    if cfg["clustering"].get("n_clusters"):
        best_k = int(cfg["clustering"]["n_clusters"])
    df["is_chosen"] = df["k"] == best_k
    return best_k, df


def fit_clustering(
    customer_df: pd.DataFrame,
    matrix: pd.DataFrame,
    n_clusters: int,
    seed: int,
    cfg: dict | None = None,
) -> dict:
    """Fit scaler + PCA + KMeans, attach labels, and build cluster profiles."""
    cfg = cfg or {}
    scaler = StandardScaler()
    X = scaler.fit_transform(matrix.values)

    pca_ratio = cfg.get("clustering", {}).get("pca_variance_ratio", 0.95)
    pca = PCA(n_components=pca_ratio, random_state=seed)
    X_pca = pca.fit_transform(X)

    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    labels = km.fit_predict(X_pca)

    customer_df["cluster_id"] = labels

    profiles = (
        customer_df.groupby("cluster_id")[matrix.columns.tolist()]
        .mean()
        .reset_index()
    )
    profiles["size"] = customer_df.groupby("cluster_id").size().values
    profiles["share_pct"] = profiles["size"] / len(customer_df) * 100

    # persona assignment based on z-scores of cluster means vs. the population
    pop = customer_df[matrix.columns.tolist()]
    pop_mean = pop.mean()
    pop_std = pop.std().replace(0, 1.0)
    z = (profiles[matrix.columns.tolist()] - pop_mean) / pop_std

    def _persona(row: pd.Series, zr: pd.Series) -> str:
        if zr["monetary"] >= 1.0 and zr["frequency"] >= 0.5 and zr["recency_days"] <= 0:
            return "High-Value Loyal"
        if zr["recency_days"] >= 1.0 and zr["frequency"] <= -0.3:
            return "At-Risk Churners"
        if zr["late_order_rate"] >= 0.7 or zr["avg_delivery_delay_days"] >= 1.0:
            return "Late-Delivery Victims"
        if zr["cancel_order_rate"] >= 0.7:
            return "Frequent Cancellers"
        if zr["monetary"] >= 1.0:
            return "High-Value Shoppers"
        if zr["frequency"] >= 1.0:
            return "Frequent Shoppers"
        if zr["monetary"] <= -0.5 and zr["frequency"] >= 0.3:
            return "Price-Sensitive Frequent"
        return "Occasional Shoppers"

    profiles["persona"] = [
        _persona(row, z.iloc[i]) for i, row in profiles.iterrows()
    ]
    customer_df["persona"] = customer_df["cluster_id"].map(profiles.set_index("cluster_id")["persona"])

    return {
        "scaler": scaler,
        "pca": pca,
        "kmeans": km,
        "n_clusters": n_clusters,
        "labels": labels,
        "profiles": profiles,
        "variance_explained": float(pca.explained_variance_ratio_.sum()),
    }


def save_artifacts(cluster_res: dict, artifacts_dir: Path) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cluster_res["profiles"].to_csv(artifacts_dir / "cluster_profiles.csv", index=False)
    joblib.dump(cluster_res["scaler"], artifacts_dir / "scaler.pkl")
    joblib.dump(cluster_res["pca"], artifacts_dir / "pca.pkl")
    joblib.dump(cluster_res["kmeans"], artifacts_dir / "kmeans.pkl")
