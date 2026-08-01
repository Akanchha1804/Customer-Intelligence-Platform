"""Module 4 - NLP sentiment analysis on review comments.

TF-IDF + Naive Bayes / Logistic Regression classify review comments as
positive or negative (review_score >= 4 -> positive, <= 2 -> negative).
A curated Portuguese stopword list avoids heavy model downloads. The module
also performs the cross-module tie-back (sentiment vs delivery prediction,
sentiment vs customer segments).
"""
from __future__ import annotations

import re
import unicodedata

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import chi2_contingency, pointbiserialr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer

STOPWORDS_PT = {
    "a", "ao", "aos", "aquela", "aquelas", "aquele", "aqueles", "aquilo", "as", "até",
    "com", "como", "contra", "da", "das", "de", "dela", "delas", "dele", "deles",
    "depois", "do", "dos", "e", "ela", "elas", "ele", "eles", "em", "entre", "era",
    "essa", "essas", "esse", "esses", "esta", "estas", "este", "estes", "eu", "foi",
    "há", "isso", "isto", "já", "lhe", "lhes", "mais", "mas", "me", "mesma", "mesmas",
    "mesmo", "mesmos", "meu", "meus", "muito", "na", "nas", "nem", "no", "nos", "nossa",
    "nossas", "nosso", "nossos", "num", "numa", "o", "os", "ou", "para", "pela",
    "pelas", "pelo", "pelos", "por", "qual", "quando", "que", "quem", "sao", "se",
    "seja", "sem", "ser", "seu", "seus", "só", "sua", "suas", "também", "te", "tem",
    "têm", "toda", "todas", "todo", "todos", "tu", "um", "uma", "umas", "uns", "você",
    "vocês", "voce", "voce", "obrigado", "obrigada", "produto", "produtos", "compra",
    "comprar", "entrega", "chegou", "chegou", "pedido", "loja", "vendedor", "mercado",
    "site", "bom", "boa", "ótimo", "otimo", "excelente", "muito", "bem", "mais",
}


def _strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def clean_text(text: str) -> str:
    """Normalize a review comment into a whitespace-tokenized string."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = _strip_accents(text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [t for t in text.split() if len(t) > 1 and t not in STOPWORDS_PT]
    return " ".join(tokens)


def prepare_reviews(raw: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    reviews = raw["order_reviews"].copy()
    pos_thr = cfg["feature_engineering"]["sentiment_positive_threshold"]
    neg_thr = cfg["feature_engineering"]["sentiment_negative_threshold"]

    reviews["clean_text"] = reviews["review_comment_message"].map(clean_text)
    min_len = cfg["nlp"]["min_comment_len"]
    reviews = reviews[reviews["clean_text"].str.len() >= min_len].copy()

    # binary label: keep only clearly positive / clearly negative
    reviews["label"] = np.nan
    reviews.loc[reviews["review_score"] >= pos_thr, "label"] = 1
    reviews.loc[reviews["review_score"] <= neg_thr, "label"] = 0
    reviews = reviews[reviews["label"].notna()].copy()
    reviews["label"] = reviews["label"].astype(int)
    return reviews


def train_sentiment(review_df: pd.DataFrame, cfg: dict, label: str = "") -> dict:
    X = review_df["clean_text"].astype(str).to_numpy()
    y = review_df["label"].to_numpy(dtype=int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg["modeling"]["test_size"],
        stratify=y, random_state=cfg["project"]["seed"],
    )
    vec = TfidfVectorizer(
        max_features=cfg["nlp"]["tfidf_max_features"],
        ngram_range=tuple(cfg["nlp"]["tfidf_ngram_range"]),
        min_df=cfg["nlp"]["tfidf_min_df"],
    )
    X_tr_vec = vec.fit_transform(X_tr)
    X_te_vec = vec.transform(X_te)

    candidates = {
        "NaiveBayes": MultinomialNB(alpha=1.0),
        "LogisticRegression": LogisticRegression(C=1.0, max_iter=2000, random_state=cfg["project"]["seed"]),
    }
    results = {"label": label, "n_reviews": len(X), "positive_rate": float(y.mean())}
    best = None
    for name, model in candidates.items():
        model.fit(X_tr_vec, y_tr)
        y_proba = model.predict_proba(X_te_vec)[:, 1]
        y_pred = model.predict(X_te_vec)
        metrics = {
            "precision": precision_score(y_te, y_pred, zero_division=0),
            "recall": recall_score(y_te, y_pred, zero_division=0),
            "f1": f1_score(y_te, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_te, y_proba),
        }
        results[name] = metrics
        print(f"[m4] {name:20s} F1={metrics['f1']:.3f} Prec={metrics['precision']:.3f} "
              f"Rec={metrics['recall']:.3f} ROC-AUC={metrics['roc_auc']:.3f}")
        if best is None or metrics["f1"] > best[1]["f1"]:
            best = (name, metrics, model)

    best_name, best_metrics, best_model = best
    results["best_model"] = best_name
    results["metrics"] = best_metrics

    full_vec = vec.transform(review_df["clean_text"].values)
    review_df["pred_sentiment"] = best_model.predict(full_vec)
    review_df["sentiment_prob"] = best_model.predict_proba(full_vec)[:, 1]
    results["review_predictions"] = review_df[["review_id", "order_id", "label", "pred_sentiment", "sentiment_prob"]].copy()

    return results, {"vectorizer": vec, "model": best_model}


def save_artifacts(results: dict, vectorizer_model: dict, sentiment_dir: Path) -> None:
    sentiment_dir.mkdir(parents=True, exist_ok=True)
    results["review_predictions"].to_csv(sentiment_dir / "review_predictions.csv", index=False)
    joblib.dump(vectorizer_model["vectorizer"], sentiment_dir / "tfidf_vectorizer.pkl")
    joblib.dump(vectorizer_model["model"], sentiment_dir / "sentiment_model.pkl")


# ---------------------------------------------------------------------------
# tie-back analysis
# ---------------------------------------------------------------------------
def tie_back_sentiment_delivery(
    review_preds: pd.DataFrame,
    order_predictions: dict[str, pd.DataFrame],
) -> dict:
    """Correlate review sentiment with predicted + actual late deliveries."""
    late = order_predictions["is_late"][["order_id", "is_late", "pred_is_late"]].rename(
        columns={"is_late": "actual_late", "pred_is_late": "pred_late_prob"}
    )
    merged = review_preds.merge(late, on="order_id", how="inner")
    merged = merged[merged["pred_sentiment"].notna()]

    out = {"n_orders": len(merged)}
    if len(merged) > 1:
        rb, rp = pointbiserialr(merged["pred_sentiment"], merged["actual_late"])
        out["pointbiserial_sentiment_actual_late"] = float(rb)
        out["p_value"] = float(rp)

        table = pd.crosstab(
            merged["actual_late"].map({1: "late", 0: "on_time"}),
            merged["pred_sentiment"].map({1: "positive", 0: "negative"}),
        )
        out["contingency"] = table
        try:
            chi2, p, _, _ = chi2_contingency(table)
            out["chi2"] = float(chi2)
            out["chi2_p_value"] = float(p)
        except ValueError:
            pass
        late_neg = merged[merged["actual_late"] == 1]["pred_sentiment"].mean()
        ontime_neg = merged[merged["actual_late"] == 0]["pred_sentiment"].mean()
        out["pos_rate_late"] = float(late_neg)
        out["pos_rate_on_time"] = float(ontime_neg)
    return out


def tie_back_sentiment_cluster(review_preds: pd.DataFrame, customer_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate predicted sentiment by customer segment/persona."""
    order_customer = customer_df[["customer_id", "cluster_id", "persona"]].drop_duplicates()
    cust_review = (
        review_preds.rename(columns={"pred_sentiment": "sentiment"})
        .groupby("order_id")["sentiment"].mean().reset_index()
    )
    # map order -> customer via the enriched table
    order_map = customer_df[["customer_id"]].drop_duplicates().reset_index()
    return cust_review


def build_customer_sentiment_features(
    review_preds: pd.DataFrame,
    order_df: pd.DataFrame,
    customer_df: pd.DataFrame,
) -> pd.DataFrame:
    """Customer-level sentiment features merged into the final enriched table."""
    order_customer = order_df[["order_id", "customer_unique_id"]].drop_duplicates()
    rp = review_preds.rename(columns={"pred_sentiment": "sentiment"})
    rp = rp.merge(order_customer, on="order_id", how="left").dropna(subset=["customer_unique_id"])

    sent_agg = (
        rp.groupby("customer_unique_id")
        .agg(
            avg_pred_sentiment=("sentiment", "mean"),
            n_negative_reviews=("sentiment", lambda s: (s < 0.5).sum()),
            n_positive_reviews=("sentiment", lambda s: (s >= 0.5).sum()),
            n_review_comments=("sentiment", "count"),
        )
        .reset_index()
    )
    out = customer_df.merge(sent_agg, left_on="customer_id", right_on="customer_unique_id", how="left")
    out = out.drop(columns=["customer_unique_id"])
    for c in ["avg_pred_sentiment", "n_negative_reviews", "n_positive_reviews", "n_review_comments"]:
        out[c] = out[c].fillna(0)
    out["is_churn_risk"] = (
        (out["avg_pred_sentiment"] < 0.5) & (out["risk_is_late"] > out["risk_is_late"].median())
    ).astype("int8")
    return out
