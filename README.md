# Customer Intelligence Platform for E-Commerce

An end-to-end data-science project on the **Olist Brazilian E-Commerce** dataset
(Kaggle). One dataset, four modules, one narrative:

> **late deliveries → negative reviews → churn-risk segment**

Each module's output feeds the next, and everything is visualised in a
Streamlit dashboard.

---

## Modules

| Module | Task | Methods | Output |
|--------|------|---------|--------|
| 1 | Data Foundation | Cleaning, statistical imputation, IQR/quantile outlier capping, **RFM** + delivery + behavioral feature engineering | `customer_transactions.parquet`, `order_features.parquet`, EDA plots |
| 2 | Predictive Modeling | **SMOTE** + Logistic Regression / Random Forest; precision / recall / F1 / ROC-AUC / PR-AUC | Saved models, per-order probabilities |
| 3 | Pattern Discovery | **PCA** (95% variance) + **K-Means**, Elbow + Silhouette → 3 personas | `cluster_profiles.csv`, enriched table |
| 4 | NLP & Sentiment | Portuguese **TF-IDF** + Naive Bayes / Logistic Regression on real review text | Sentiment predictions + tie-back correlations |
| — | Integration | Cross-module tie-back | `integration_report.csv`, dashboard |

## Key results

* **Targets are imbalanced** (6.6% late, 0.6% cancelled) → evaluated with
  precision/recall, never accuracy.
* Late-delivery model: **F1 ≈ 0.27, ROC-AUC ≈ 0.72**; cancellation model:
  **F1 ≈ 0.30, ROC-AUC ≈ 0.77** (Random Forest wins both).
* Sentiment classifier on comment text: **F1 ≈ 0.94, ROC-AUC ≈ 0.97**.
* **3 customer personas**:
  * *Occasional Shoppers* (~86%) — single low-value orders, on-time, happy.
  * *High-Value Shoppers* (~6%) — ~6× average basket.
  * *Late-Delivery Victims* (~8%) — 79% late orders, avg review 1.7/5, and
    **5.5× the negative-review rate** of other segments.
* Tie-back: sentiment correlates negatively with late delivery
  (point-biserial r ≈ −0.33) and is worst in the churn-risk segment.

## Project structure

```
├── data/
│   ├── raw/                  # downloaded Olist CSVs
│   ├── processed/            # feature tables (parquet)
│   └── outputs/              # models, predictions, clusters, sentiment, EDA plots
├── notebooks/                # 4 notebooks (one per module)
│   ├── 01_eda_feature_engineering.ipynb
│   ├── 02_supervised_learning.ipynb
│   ├── 03_unsupervised_learning.ipynb
│   ├── 04_nlp_sentiment_analysis.ipynb
│   └── build_notebooks.py    # regenerates the notebooks from source
├── pipeline/
│   ├── config.yaml           # all parameters + paths
│   └── run_pipeline.py       # end-to-end orchestrator (resumable)
├── src/                      # reusable package
│   ├── data_loader.py        # download + load (Kaggle or HF mirror)
│   ├── feature_engineering.py
│   ├── modeling.py
│   ├── clustering.py
│   ├── nlp.py
│   └── viz.py
├── app/app.py                # Streamlit dashboard
├── requirements.txt
└── README.md
```

## Deployment

The dashboard is deployed on **Streamlit Community Cloud**.

### Quick deploy (one click)

[![Deploy](https://static.streamlit.io/badges/streamlit-deploy.svg)](https://share.streamlit.io/Akanchha1804/Customer-Intelligence-Platform/main/app/app.py)

### Manual deploy

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Select the **Akanchha1804/Customer-Intelligence-Platform** repository.
3. Set **Main file path** to `app/app.py`.
4. Click **Deploy**.

The app will automatically install dependencies from `requirements.txt` and
start the Streamlit server. On first load it shows a prompt to run the
pipeline — click **Run pipeline** in the sidebar or execute:

```bash
python pipeline/run_pipeline.py
```

### Local deployment

```bash
pip install -r requirements.txt
python pipeline/run_pipeline.py
streamlit run app/app.py
```

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. run the whole pipeline (downloads data if needed)
python pipeline/run_pipeline.py

# 3. launch the dashboard
streamlit run app/app.py

# 4. (optional) explore the notebooks
jupyter lab notebooks/
```

The pipeline is **resumable**: completed modules load their cached artifacts
instead of recomputing.

### Data download

`src/data_loader.py` tries the **Kaggle API** first
(`olistbr/brazilian-ecommerce`, requires `~/.kaggle/kaggle.json`). If no
credentials are present it automatically falls back to a public **HuggingFace
mirror** of the same 9 files. You can force the mirror by setting
`data.source: huggingface` in `pipeline/config.yaml`.

## Dashboard

`streamlit run app/app.py` opens five views:

1. **Overview** — KPIs + RFM / review / delivery distributions.
2. **Customers & Segments** — PCA scatter, segment profiles, persona KPIs.
3. **Delivery Risk** — model comparison, feature importance, risk curve.
4. **Sentiment** — sentiment-by-persona and the late-delivery contingency.
5. **Integration Story** — the segment scorecards and business actions.

## Notes

* Features used for Module 2 are available **at order time** (no leakage);
  prior-order customer/seller behaviour is aggregated strictly before each
  order.
* Missing delivery dates are imputed with the median delivery duration per
  seller; outliers in price/freight/payment are capped at the 99th percentile.
* The notebooks read the cached outputs, so they execute quickly while
  remaining re-runnable from scratch.
