"""End-to-end pipeline: data -> Module 1 -> Module 2 -> Module 3 -> Module 4.

Run with:  python pipeline/run_pipeline.py
The same functions are reused by the notebooks and the Streamlit dashboard.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import clustering as clustering_mod  # noqa: E402
from src import data_loader, feature_engineering, modeling, nlp, viz  # noqa: E402

CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_module1(cfg: dict, raw: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== Module 1: EDA & Feature Engineering ===")
    order_path, customer_path = cfg["paths"]["order_features"], cfg["paths"]["customer_features"]
    if Path(order_path).exists() and Path(customer_path).exists():
        print("[cache] loading existing Module 1 outputs")
        return pd.read_parquet(order_path), pd.read_parquet(customer_path)

    order_df = feature_engineering.build_order_table(raw, cfg)
    customer_df = feature_engineering.build_customer_features(raw, order_df, cfg)

    order_df.to_parquet(order_path, index=False)
    customer_df.to_parquet(customer_path, index=False)
    viz.eda_plots(customer_df, order_df, Path(cfg["paths"]["eda_dir"]))

    print(f"order rows={len(order_df):,} | customer rows={len(customer_df):,}")
    print(f"saved -> {order_path}, {customer_path}")
    return order_df, customer_df


def run_module2(order_df: pd.DataFrame, cfg: dict) -> dict:
    print("\n=== Module 2: Supervised Learning ===")
    models_dir = Path(cfg["paths"]["models_dir"])
    pred_dir = Path(cfg["paths"]["predictions_dir"])
    pred_dir.mkdir(parents=True, exist_ok=True)

    order_predictions: dict[str, pd.DataFrame] = {}
    summary_path = pred_dir / "model_summary.csv"
    summaries = []
    if summary_path.exists():
        existing = pd.read_csv(summary_path)
        summaries = existing.to_dict("records")
        trained = {s.get("target") for s in summaries}

    for target, label in [("is_late", "Late Delivery"), ("is_cancelled", "Order Cancellation")]:
        pred_path = pred_dir / f"predictions_{target}.parquet"
        if pred_path.exists() and target in trained:
            print(f"[cache] loading existing predictions for {target}")
            order_predictions[target] = pd.read_parquet(pred_path)
            continue
        res = modeling.train_and_evaluate(order_df, target, cfg, label=label)
        modeling.save_artifacts(res, models_dir)
        res["full_predictions"].to_parquet(pred_path, index=False)
        order_predictions[target] = res["full_predictions"]
        summaries.append(modeling.save_artifacts(res, models_dir))

    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    return order_predictions


def run_module3(customer_df: pd.DataFrame, order_predictions: dict[str, pd.DataFrame], cfg: dict) -> tuple[pd.DataFrame, dict]:
    print("\n=== Module 3: Unsupervised Learning (PCA + K-Means) ===")
    enriched_path = cfg["paths"]["enriched_table"]
    if Path(enriched_path).exists():
        print("[cache] loading existing clustering outputs")
        return pd.read_parquet(enriched_path), {}

    cust = clustering_mod.prepare_cluster_matrix(customer_df, order_predictions, cfg)
    matrix = cust[clustering_mod.CLUSTER_FEATURES + ["risk_is_late", "risk_is_cancelled"]]

    seed = cfg["project"]["seed"]
    best_k, k_selection = clustering_mod.select_k(matrix.values, cfg, seed)
    viz.elbow_silhouette_plot(k_selection, Path(cfg["paths"]["eda_dir"]))

    res = clustering_mod.fit_clustering(cust, matrix, best_k, seed, cfg)
    clustering_mod.save_artifacts(res, Path(cfg["paths"]["cluster_profiles"]).parent)

    # PCA coordinates for the dashboard scatter
    X = res["scaler"].transform(matrix.values)
    coords = res["pca"].transform(X)
    cust["pc1"] = coords[:, 0]
    cust["pc2"] = coords[:, 1]
    viz.pca_scatter_plot(coords, res["labels"], Path(cfg["paths"]["eda_dir"]))

    cust.to_parquet(cfg["paths"]["enriched_table"], index=False)
    print(f"chosen k={best_k} (variance explained={res['variance_explained']:.2%})")
    print(res["profiles"][["cluster_id", "persona", "size", "share_pct"]].to_string(index=False))
    return cust, res


def run_module4(raw: dict[str, pd.DataFrame], order_df: pd.DataFrame, customer_df: pd.DataFrame, order_predictions: dict, cfg: dict) -> tuple[pd.DataFrame, dict]:
    print("\n=== Module 4: NLP & Sentiment Analysis ===")
    final_path = cfg["paths"]["final_table"]
    if Path(final_path).exists():
        print("[cache] loading existing Module 4 outputs")
        return pd.read_parquet(final_path), {}

    review_df = nlp.prepare_reviews(raw, cfg)
    results, vec_model = nlp.train_sentiment(review_df, cfg, label="review sentiment")
    nlp.save_artifacts(results, vec_model, Path(cfg["paths"]["sentiment_dir"]))

    delivery_tb = nlp.tie_back_sentiment_delivery(results["review_predictions"], order_predictions)
    print(f"[m4] sentiment vs actual late: r={delivery_tb.get('pointbiserial_sentiment_actual_late', float('nan')):.3f} "
          f"p={delivery_tb.get('p_value', float('nan')):.2e}")

    final = nlp.build_customer_sentiment_features(
        results["review_predictions"], order_df, customer_df
    )
    final.to_parquet(cfg["paths"]["final_table"], index=False)
    return final, {"delivery_tieback": delivery_tb, "sentiment": results["metrics"]}


def generate_integration_report(final: pd.DataFrame, cluster_res: dict, tieback: dict, cfg: dict) -> pd.DataFrame:
    print("\n=== Integration Report ===")
    rows = []
    for persona, g in final.groupby("persona"):
        rows.append({
            "persona": persona,
            "customers": len(g),
            "avg_monetary": float(g["monetary"].mean()),
            "late_order_rate": float(g["late_order_rate"].mean()),
            "cancel_order_rate": float(g["cancel_order_rate"].mean()),
            "avg_review_score": float(g["avg_review_score"].mean()),
            "avg_pred_sentiment": float(g["avg_pred_sentiment"].mean()),
            "negative_review_rate": float((g["n_negative_reviews"] > 0).mean()),
            "risk_is_late": float(g["risk_is_late"].mean()),
        })
    report = pd.DataFrame(rows).sort_values("avg_monetary", ascending=False)
    report.to_csv(cfg["paths"]["integration_report"], index=False)
    print(report.to_string(index=False))
    return report


def run_pipeline() -> None:
    cfg = load_config()
    raw = data_loader.load_all(cfg)

    order_df, customer_df = run_module1(cfg, raw)
    order_predictions = run_module2(order_df, cfg)
    customer_df, cluster_res = run_module3(customer_df, order_predictions, cfg)
    final, m4_results = run_module4(raw, order_df, customer_df, order_predictions, cfg)
    report = generate_integration_report(final, cluster_res, m4_results.get("delivery_tieback", {}), cfg)

    print("\n=== DONE ===")
    print(f"golden table -> {cfg['paths']['final_table']}")
    print(f"integration report -> {cfg['paths']['integration_report']}")


if __name__ == "__main__":
    run_pipeline()
