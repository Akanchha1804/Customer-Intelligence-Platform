"""Plotting helpers that persist PNG figures for reports and the dashboard."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def eda_plots(customer_df: pd.DataFrame, order_df: pd.DataFrame, eda_dir: Path) -> None:
    eda_dir = Path(eda_dir)
    eda_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, title in zip(
        axes,
        ["recency_days", "frequency", "monetary"],
        ["Recency (days since last order)", "Frequency (orders)", "Monetary (total R$)"],
    ):
        sns.histplot(customer_df[col].clip(lower=0, upper=customer_df[col].quantile(0.98)), ax=ax, bins=40)
        ax.set_title(title)
    _save(fig, eda_dir / "rfm_distributions.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    delay = order_df[order_df["order_delivered_customer_date"].notna()]["delivery_delay_days"]
    sns.histplot(delay.clip(lower=delay.quantile(0.01), upper=delay.quantile(0.99)), ax=ax, bins=60)
    ax.axvline(0, color="red", linestyle="--", label="on-time threshold")
    ax.set_title("Delivery delay distribution (days)")
    ax.legend()
    _save(fig, eda_dir / "delivery_delay.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    reviews = order_df.dropna(subset=["review_score"])
    counts = reviews["review_score"].value_counts().sort_index()
    sns.barplot(x=counts.index, y=counts.values, ax=ax)
    ax.set_title("Review score distribution")
    ax.set_xlabel("Review score")
    ax.set_ylabel("count")
    _save(fig, eda_dir / "review_scores.png")

    fig, ax = plt.subplots(figsize=(10, 8))
    num = customer_df.select_dtypes(include=np.number)
    corr = num.corr()
    sns.heatmap(corr, cmap="RdBu_r", center=0, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation heatmap - customer features")
    _save(fig, eda_dir / "correlation_heatmap.png")


def elbow_silhouette_plot(k_selection: pd.DataFrame, eda_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(k_selection["k"], k_selection["inertia"], marker="o")
    axes[0].set_title("Elbow method (inertia)")
    axes[0].set_xlabel("k"); axes[0].set_ylabel("inertia")
    chosen = k_selection[k_selection["is_chosen"]]["k"]
    if len(chosen):
        axes[0].axvline(chosen.iloc[0], color="red", linestyle="--")
    axes[1].plot(k_selection["k"], k_selection["silhouette"], marker="o")
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("silhouette")
    if len(chosen):
        axes[1].axvline(chosen.iloc[0], color="red", linestyle="--")
    _save(fig, eda_dir / "elbow_silhouette.png")


def pca_scatter_plot(pca_coords: np.ndarray, labels: np.ndarray, eda_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(pca_coords[:, 0], pca_coords[:, 1], c=labels, cmap="tab10", s=8, alpha=0.6)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("Customers projected on first two PCs, colored by cluster")
    fig.colorbar(scatter, ax=ax, label="cluster_id")
    _save(fig, eda_dir / "pca_clusters.png")


def confusion_plot(metrics: dict, title: str, eda_dir: Path) -> None:
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["neg", "pos"], yticklabels=["neg", "pos"])
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(title)
    _save(fig, eda_dir / f"confusion_{title.lower().replace(' ', '_')}.png")
