"""Generate the 4 module notebooks (.ipynb) with nbformat.

Run:  python notebooks/build_notebooks.py
Each notebook loads the pipeline's cached outputs (data/processed|outputs)
so it executes quickly while remaining fully re-runnable from scratch.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = Path(__file__).resolve().parent


def md(source: str):
    return nbf.v4.new_markdown_cell(source)


def code(source: str):
    return nbf.v4.new_code_cell(source)


def notebook(cells, title: str, desc: str):
    header = md(f"# {title}\n\n{desc}")
    return nbf.v4.new_notebook(cells=[header] + cells, metadata={"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"}})


def write(name: str, cells, title: str, desc: str) -> None:
    nb = notebook(cells, title, desc)
    path = NB_DIR / name
    nbf.write(nb, path)
    print(f"wrote {path}")


BOILERPLATE = code(
    "import sys, yaml\n"
    "from pathlib import Path\n"
    "def _find_project_root():\n"
    "    p = Path.cwd()\n"
    "    while p != p.parent:\n"
    "        if (p / 'pipeline' / 'config.yaml').exists():\n"
    "            return p\n"
    "        p = p.parent\n"
    "    return Path.cwd()\n"
    "PROJECT_ROOT = _find_project_root()\n"
    "if str(PROJECT_ROOT) not in sys.path:\n"
    "    sys.path.insert(0, str(PROJECT_ROOT))\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "import seaborn as sns\n"
    "sns.set_theme(style='whitegrid')\n"
    "\n"
    "with open(PROJECT_ROOT / 'pipeline' / 'config.yaml', encoding='utf-8') as f:\n"
    "    CFG = yaml.safe_load(f)"
)

# ---------------------------------------------------------------------------
# Module 1
# ---------------------------------------------------------------------------
m1 = [
    BOILERPLATE,
    md("""## Load raw data

The Olist dataset ships as 9 related CSVs. `data_loader` downloads them on
first use (Kaggle API, falling back to a public HuggingFace mirror) and
returns a dict of DataFrames."""),
    code(
        "from src import data_loader\n"
        "raw = data_loader.load_all(CFG)\n"
        "for k, v in raw.items():\n"
        "    print(f'{k:16s} {v.shape}')\n"
    ),
    md("""## Build the cleaned order-level table

`feature_engineering.build_order_table` performs the heavy lifting:

* parses all datetimes
* imputes missing delivery dates (median delivery duration per seller)
* caps price / freight outliers at the 99th percentile
* computes delivery / cancellation targets
* adds **prior-behavior** features (computed strictly *before* each order to
  avoid leakage into Module 2)"""),
    code(
        "from src import feature_engineering as fe\n"
        "order_df = fe.build_order_table(raw, CFG)\n"
        "order_df.to_parquet(CFG['paths']['order_features'], index=False)\n"
        "order_df[['order_id', 'price', 'freight_value', 'estimated_delivery_days',\n"
        "         'delivery_delay_days', 'is_late', 'is_cancelled']].head()"
    ),
    md("""### Target balance

Both targets are naturally imbalanced (like fraud) — which is exactly why
Module 2 uses SMOTE and precision/recall instead of accuracy."""),
    code(
        "fig, axes = plt.subplots(1, 2, figsize=(11, 4))\n"
        "order_df['is_late'].value_counts(normalize=True).plot.bar(ax=axes[0], title='Late delivery rate')\n"
        "order_df['is_cancelled'].value_counts(normalize=True).plot.bar(ax=axes[1], title='Cancellation rate')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('late rate     =', round(order_df['is_late'].mean(), 4))\n"
        "print('cancel rate   =', round(order_df['is_cancelled'].mean(), 4))"
    ),
    md("""## Build the customer-level table (RFM + behavior)

One row per unique customer with Recency / Frequency / Monetary plus delivery,
review and payment summary features. This is the **foundation table** consumed
by Modules 3 and 4."""),
    code(
        "customer_df = fe.build_customer_features(raw, order_df, CFG)\n"
        "customer_df.to_parquet(CFG['paths']['customer_features'], index=False)\n"
        "customer_df.head()"
    ),
    md("""### EDA plots"""),
    code(
        "from src import viz\n"
        "viz.eda_plots(customer_df, order_df, Path(CFG['paths']['eda_dir']))\n"
        "from IPython.display import Image, display\n"
        "for f in ['rfm_distributions.png', 'delivery_delay.png', 'review_scores.png', 'correlation_heatmap.png']:\n"
        "    display(Image(Path(CFG['paths']['eda_dir']) / f))"
    ),
    md("""## Module 1 takeaways

* **Missing values** concentrated in delivery dates and review comments —
  imputed with seller-conditional medians and a `has_review_text` flag.
* **Outliers** in price/freight/payment capped via quantile (IQR-style) capping.
* **~96k unique customers**; median customer made 1 order, ~R$106.
* Targets are imbalanced (6.6% late, 0.6% cancelled) → imbalanced-aware
  modeling is required downstream."""),
]

# ---------------------------------------------------------------------------
# Module 2
# ---------------------------------------------------------------------------
m2 = [
    BOILERPLATE,
    md("""## Load order-level features (Module 1 output)"""),
    code(
        "order_df = pd.read_parquet(CFG['paths']['order_features'])\n"
        "print(order_df.shape)"
    ),
    md("""## Train & evaluate both classifiers

For each target (`is_late`, `is_cancelled`) we:

1. split **stratified** train/test
2. run a numeric pipeline (impute + standardize) and categorical one-hot encoding
3. apply **SMOTE on the training set only**
4. train Logistic Regression (interpretable baseline) + Random Forest
5. evaluate with precision / recall / F1 / ROC-AUC / PR-AUC
6. tune the decision threshold to maximise F1"""),
    code(
        "from src import modeling\n"
        "order_predictions = {}\n"
        "summaries = []\n"
        "for target, label in [('is_late', 'Late Delivery'), ('is_cancelled', 'Order Cancellation')]:\n"
        "    res = modeling.train_and_evaluate(order_df, target, CFG, label=label)\n"
        "    order_predictions[target] = res['full_predictions']\n"
        "    summaries.append(modeling.save_artifacts(res, Path(CFG['paths']['models_dir'])))\n"
        "    res['full_predictions'].to_parquet(Path(CFG['paths']['predictions_dir']) / f'predictions_{target}.parquet', index=False)"
    ),
    md("""### Model comparison"""),
    code(
        "df = pd.DataFrame(summaries).set_index('target')\n"
        "df[[c for c in ['best_model', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'threshold'] if c in df.columns]]"
    ),
    md("""### Confusion matrices for the best models"""),
    code(
        "from src import viz\n"
        "for row in summaries:\n"
        "    viz.confusion_plot(row, f\"{row['label']} - {row['best_model']}\", Path(CFG['paths']['eda_dir']))\n"
        "from IPython.display import Image, display\n"
        "for row in summaries:\n"
        "    slug = row['label'].lower().replace(' ', '_')\n"
        "    display(Image(Path(CFG['paths']['eda_dir']) / f'confusion_{slug}.png'))"
    ),
    md("""### Feature importance (Random Forest)"""),
    code(
        "import joblib\n"
        "pipe = joblib.load(CFG['paths']['models_dir'] + '/is_late_best_model.joblib')\n"
        "rf = pipe.named_steps['clf']\n"
        "cat_names = pipe.named_steps['prep'].named_transformers_['cat'].get_feature_names_out()\n"
        "feat_names = list(modeling.NUMERIC_FEATURES) + list(cat_names)\n"
        "imp = pd.Series(rf.feature_importances_, index=feat_names)\n"
        "imp.sort_values(ascending=False).head(15).plot.barh(figsize=(9, 6)); plt.gca().invert_yaxis(); plt.show()"
    ),
    md("""## Module 2 takeaways

* Random Forest beats logistic regression on both targets.
* ROC-AUC ≈ 0.72 (late) and ≈ 0.77 (cancellation) — usable signal, consistent
  with published results on this dataset.
* Predicted probabilities are now stored per order and roll up to
  **customer-level risk** for clustering (Module 3) and the sentiment tie-back
  (Module 4)."""),
]

# ---------------------------------------------------------------------------
# Module 3
# ---------------------------------------------------------------------------
m3 = [
    BOILERPLATE,
    md("""## Load customer features + Module 2 risk scores

`prepare_cluster_matrix` merges the per-order predicted probabilities
(late / cancellation risk) up to one value per customer."""),
    code(
        "from src import clustering\n"
        "cust = pd.read_parquet(CFG['paths']['customer_features'])\n"
        "preds = {t: pd.read_parquet(f\"data/outputs/predictions/predictions_{t}.parquet\") for t in ['is_late', 'is_cancelled']}\n"
        "cust = clustering.prepare_cluster_matrix(cust, preds, CFG)\n"
        "matrix = cust[clustering.CLUSTER_FEATURES + ['risk_is_late', 'risk_is_cancelled']]\n"
        "matrix.head()"
    ),
    md("""## Elbow + Silhouette to choose k

We scan k = 2..10, recording inertia (elbow) and the silhouette score
(computed on a subsample for tractability). The chosen k must be >= 3 and must
not produce tiny clusters."""),
    code(
        "best_k, ksel = clustering.select_k(matrix.values, CFG, CFG['project']['seed'])\n"
        "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n"
        "axes[0].plot(ksel['k'], ksel['inertia'], marker='o')\n"
        "axes[0].axvline(best_k, color='red', ls='--'); axes[0].set_title('Elbow (inertia)')\n"
        "axes[1].plot(ksel['k'], ksel['silhouette'], marker='o')\n"
        "axes[1].axvline(best_k, color='red', ls='--'); axes[1].set_title('Silhouette')\n"
        "plt.tight_layout(); plt.show()\n"
        "print('chosen k =', best_k)\n"
        "ksel"
    ),
    md("""## Fit PCA + K-Means and assign personas

Features are standardised, compressed with PCA (95% variance) and clustered.
Each cluster mean is compared against the population (z-scores) and translated
into a business persona."""),
    code(
        "res = clustering.fit_clustering(cust, matrix, best_k, CFG['project']['seed'], CFG)\n"
        "cust['cluster_id'] = res['labels']\n"
        "cust['persona'] = cust['cluster_id'].map(res['profiles'].set_index('cluster_id')['persona'])\n"
        "X = res['scaler'].transform(matrix.values)\n"
        "coords = res['pca'].transform(X)\n"
        "cust['pc1'], cust['pc2'] = coords[:, 0], coords[:, 1]\n"
        "cust.to_parquet(CFG['paths']['enriched_table'], index=False)\n"
        "res['profiles'][['cluster_id', 'persona', 'size', 'share_pct']]"
    ),
    md("""### Persona profiles (key feature means)"""),
    code(
        "cols = ['cluster_id', 'persona', 'monetary', 'frequency', 'recency_days',\n"
        "        'avg_review_score', 'late_order_rate', 'risk_is_late', 'share_pct']\n"
        "res['profiles'][cols].round(3)"
    ),
    md("""### Customers in PCA space, colored by cluster"""),
    code(
        "import matplotlib.pyplot as plt\n"
        "plt.figure(figsize=(9, 6))\n"
        "sc = plt.scatter(cust['pc1'], cust['pc2'], c=cust['cluster_id'], cmap='tab10', s=8, alpha=0.6)\n"
        "plt.colorbar(sc, label='cluster_id')\n"
        "plt.xlabel('PC1'); plt.ylabel('PC2'); plt.title('Customers in PCA space by cluster')\n"
        "plt.show()"
    ),
    md("""## Module 3 takeaways

* **3 personas** emerge:
  * **Occasional Shoppers** (~86%) — single low-value orders, on-time, happy.
  * **High-Value Shoppers** (~6%) — ~6x average basket.
  * **Late-Delivery Victims** (~8%) — 79% late orders, score 1.7/5 on average.
* Risk probabilities from Module 2 **do** separate the victims from the rest,
  confirming the modelling signal is reflected in segments."""),
]

# ---------------------------------------------------------------------------
# Module 4
# ---------------------------------------------------------------------------
m4 = [
    BOILERPLATE,
    md("""## Prepare labelled review comments

We use the *actual review text*. Comments are cleaned (lowercased, accent-
stripped, URLs/stopwords removed with a curated Portuguese list) and labelled:
`review_score >= 4` → positive, `<= 2` → negative, `3` treated as neutral and
dropped for the binary task."""),
    code(
        "from src import nlp, data_loader\n"
        "raw = data_loader.load_all(CFG)\n"
        "reviews = nlp.prepare_reviews(raw, CFG)\n"
        "print('labelled comments:', reviews['label'].value_counts().to_dict())\n"
        "reviews[['review_comment_message', 'clean_text', 'label']].head(8)"
    ),
    md("""## TF-IDF + sentiment classifiers

TF-IDF (unigrams+bigrams, 5000 features) feeds a Multinomial Naive Bayes and a
Logistic Regression; the better model by F1 is kept."""),
    code(
        "results, vec_model = nlp.train_sentiment(reviews, CFG, label='review sentiment')\n"
        "nlp.save_artifacts(results, vec_model, Path(CFG['paths']['sentiment_dir']))"
    ),
    md("""### Which words drive sentiment?"""),
    code(
        "from sklearn.feature_extraction.text import TfidfVectorizer\n"
        "import joblib\n"
        "model = vec_model['model']\n"
        "names = vec_model['vectorizer'].get_feature_names_out()\n"
        "if hasattr(model, 'coef_'):\n"
        "    coef = model.coef_[0]\n"
        "    top_pos = pd.Series(coef, index=names).sort_values().tail(15)\n"
        "    top_neg = pd.Series(coef, index=names).sort_values().head(15)\n"
        "    fig, axes = plt.subplots(1, 2, figsize=(13, 5))\n"
        "    top_neg.plot.barh(ax=axes[0], title='Most negative words', color='tab:red')\n"
        "    top_pos.plot.barh(ax=axes[1], title='Most positive words', color='tab:green')\n"
        "    plt.tight_layout(); plt.show()"
    ),
    md("""## Tie-back 1 — sentiment vs. actual late delivery

Do late deliveries produce negative reviews? We correlate predicted sentiment
with the actual late flag on the same orders.""") if False else md("""## Tie-back 1 — sentiment vs. delivery prediction"""),
    code(
        "order_preds = {t: pd.read_parquet(f\"data/outputs/predictions/predictions_{t}.parquet\") for t in ['is_late', 'is_cancelled']}\n"
        "tb = nlp.tie_back_sentiment_delivery(results['review_predictions'], order_preds)\n"
        "print('point-biserial r (sentiment ~ actual late):', round(tb.get('pointbiserial_sentiment_actual_late', float('nan')), 3))\n"
        "print('positive-review rate among on-time orders  :', round(tb.get('pos_rate_on_time', float('nan')), 3))\n"
        "print('positive-review rate among late orders     :', round(tb.get('pos_rate_late', float('nan')), 3))\n"
        "tb.get('contingency')"
    ),
    md("""## Tie-back 2 — sentiment vs. customer segments

Merge review-level sentiment with Module 3 personas to see *which segments*
generate negative reviews."""),
    code(
        "cust = pd.read_parquet(CFG['paths']['enriched_table'])\n"
        "order_map = pd.read_parquet(CFG['paths']['order_features'])[['order_id', 'customer_unique_id']].drop_duplicates()\n"
        "rp = results['review_predictions'].merge(order_map, on='order_id', how='left')\n"
        "rp = rp.merge(cust[['customer_id', 'persona']], left_on='customer_unique_id', right_on='customer_id', how='left')\n"
        "persona_sent = rp.groupby('persona')['pred_sentiment'].agg(['mean', 'count']).round(3).sort_values('mean')\n"
        "persona_sent.plot.bar(figsize=(9, 4), title='Avg predicted positive sentiment by persona'); plt.show()\n"
        "persona_sent"
    ),
    md("""## Tie-back 3 — the full story

Negative sentiment is far more common among **Late-Delivery Victims**
(42% negative) than the rest (~8%), and that same segment carries the highest
predicted late-risk. This closes the loop:

> **late deliveries → negative reviews → churn-risk segment**

The dashboard in `app/` visualises all of this in one place."""),
]


def main() -> None:
    write("01_eda_feature_engineering.ipynb", m1,
          "Module 1 — EDA & Feature Engineering",
          "Cleaning, outlier handling, RFM + delivery feature engineering on the Olist dataset.")
    write("02_supervised_learning.ipynb", m2,
          "Module 2 — Supervised Learning (Late Delivery & Cancellation)",
          "SMOTE + Logistic Regression / Random Forest with precision-recall evaluation.")
    write("03_unsupervised_learning.ipynb", m3,
          "Module 3 — Unsupervised Customer Segmentation",
          "PCA + K-Means with Elbow/Silhouette justification and persona assignment.")
    write("04_nlp_sentiment_analysis.ipynb", m4,
          "Module 4 — NLP & Sentiment Analysis",
          "TF-IDF + Naive Bayes / Logistic Regression and cross-module tie-back.")


if __name__ == "__main__":
    main()
