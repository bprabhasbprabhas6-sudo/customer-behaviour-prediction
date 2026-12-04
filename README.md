# Beacon — Customer Behaviour Prediction with Web Usage Mining

Beacon is an end-to-end web usage mining project: it cleans raw clickstream
logs, mines navigation patterns and customer segments, trains a calibrated
purchase-propensity model, and serves everything through a six-page Streamlit
dashboard that can score a live session and explain the result.

It is built as a portfolio / academic submission project, so every stage is
reproducible from the command line and every result in the dashboard traces
back to an artifact on disk rather than a notebook cell.

---

## What it does

1. **Generates or loads traffic.** A realistic offline clickstream simulator
   (event-level logs, 180 days, bots, 404s, returning customers) plus an
   adapter for the public UCI *Online Shoppers Purchasing Intention* dataset.
2. **Cleans and sessionises.** Removes bots, failed requests and static assets,
   classifies URLs into a page taxonomy, and groups hits into 30-minute
   sessions.
3. **Engineers leakage-free features.** Builds engagement, navigation, context
   and causal customer-history features from a **pre-cart snapshot**, so the
   model never sees the checkout it is trying to predict.
4. **Mines behaviour.** Apriori association rules, frequent navigation paths, a
   first-order Markov next-page model, K-Means session segments and RFM customer
   segments — implemented in-house, no `mlxtend` required.
5. **Models purchase intent.** Logistic regression, random forest, histogram
   gradient boosting and XGBoost compete under grouped cross-validation; the
   winner is isotonic-calibrated, threshold-tuned and explained with SHAP.
6. **Serves a dashboard.** Filters, charts, rule browsers, a threshold
   simulator, interactive SHAP and a live scoring form.

## Highlights

- **Leakage-aware framing.** Synthetic scores are made *before the first cart
  or checkout event*; cart and checkout completion are excluded from features.
- **Honest evaluation.** Temporal holdout for the synthetic log, stratified
  holdout for UCI, customer-grouped CV, calibration and PR-AUC as the selection
  metric.
- **Two very different datasets.** One event-level log with paths and customer
  ids, one aggregate session table with no paths — the app adapts.
- **Zero external mining libraries.** Apriori, n-gram paths, Markov chains,
  clustering and RFM segmentation are implemented directly on top of pandas and
  scikit-learn.
- **Reproducible artifacts.** A single CLI run writes processed tables, a model
  bundle, metrics JSON, mining JSON and report figures. The app is a pure
  reader, so page loads are fast and results are stable.
- **Tested.** 36 unit tests cover cleaning, sessionisation, classification,
  leakage, mining, metrics and bundle round-trips.

## Datasets

| Workspace | Source | Rows | Target rate | What it supports |
| --- | --- | --- | --- | --- |
| **Synthetic clickstream** | Local generator (`webmining.generate`) | ~36,000 visits over 180 days | ~5% | Event paths, funnels, Markov, associations, customer RFM |
| **UCI online shoppers** | [UCI ML Repository #468](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) | 12,330 sessions | 15.47% | Aggregate session features, benchmark model, clustering |

The synthetic log is the primary workspace because it contains ordered page
views and persistent visitor ids. The UCI extract is already session-level and
has no paths, timestamps or customer id, so path mining and retention analysis
are intentionally unavailable there.

## Results at a glance

<!-- RESULTS:START -->

| Workspace | Sessions | Buyers | Best model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Brier | Lift @10% |
| --- | --: | --: | --- | --: | --: | --: | --: | --: | --: | --: |
| **Synthetic clickstream** | 35,810 | 1,907 | Logistic Regression | 0.918 | 0.425 | 0.450 | 0.426 | 0.476 | 0.046 | 4.20× |
| **UCI online shoppers** | 12,330 | 1,908 | XGBoost | 0.931 | 0.734 | 0.676 | 0.647 | 0.707 | 0.070 | 3.94× |

- **Ranking:** the synthetic model reaches **0.918 ROC-AUC** and **0.425 PR-AUC** at a **5.3%** base rate — 8.0× the random baseline — while scoring visitors *before* the first cart event.
- **Targeting:** the top 10% of pre-cart sessions contain **81%** of all buyers (4.20× lift); the UCI model captures **76%** (3.94×).
- **Models:** Logistic Regression wins the synthetic workspace; XGBoost wins the UCI benchmark. Both beat the other three candidates on cross-validated average precision and are isotonic-calibrated before threshold tuning.
- **Mining:** navigation patterns are discovered in-house — association rules, frequent 2–4 page paths, a first-order Markov chain, K-Means session segments and RFM customer segments — and surfaced directly in the dashboard.
- **Reproducibility:** one CLI run regenerates every table, metric, model and figure; 36 unit tests cover cleaning, sessionisation, leakage, mining and model round-trips.

<!-- RESULTS:END -->

## Figures

| Synthetic clickstream | |
| --- | --- |
| ![ROC and precision-recall curves](reports/figures/synthetic/roc_pr.png) | ![Calibration and decile lift](reports/figures/synthetic/calibration_lift.png) |
| *ROC / PR on the temporal holdout.* | *Calibration and decile lift.* |
| ![Session funnel](reports/figures/synthetic/funnel.png) | ![K-Means session clusters](reports/figures/synthetic/clusters.png) |
| *Session funnel.* | *K-Means session segments in PCA space.* |
| ![Permutation importance](reports/figures/synthetic/feature_importance.png) | ![SHAP importance](reports/figures/synthetic/shap_importance.png) |
| *Permutation importance.* | *Mean absolute SHAP contribution.* |

The full set of ten synthetic and seven UCI figures lives in `reports/figures/`.

## Quickstart

```bash
# 1. Environment
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

python -m pip install -r requirements.txt
python -m pip install -e .          # installs the `webmining` package + CLI

# 2. Build both workspaces (downloads UCI on first run, ~15 min with tuning)
python -m webmining.pipeline --dataset all

# 3. Launch the dashboard
python -m streamlit run streamlit_app.py

# 4. Run the tests
python -m pytest
```

> On locked-down Windows machines, use `python -m pip` and
> `python -m streamlit` instead of the bare executables.

### Faster iteration

```bash
# small synthetic sample, no hyper-parameter search, skip static figures
python -m webmining.pipeline --dataset synthetic --sessions 8000 --days 120 --quick --no-tune --force-generate

# only the public benchmark
python -m webmining.pipeline --dataset uci --quick --no-tune --skip-figures

# force a clean regeneration and full tuning run
python -m webmining.pipeline --dataset all --force-generate
```

## Dashboard tour

| Page | What you can do |
| --- | --- |
| **Overview** | KPI strip, traffic/conversion trend, model signal, funnel, conversion breakdown, automated highlights |
| **Explore sessions** | Filter by source, device, outcome and date; compare engagement distributions; inspect categorical lift and numeric gradients; download the filtered rows |
| **Pattern mining** | Funnel and frequent paths, browsable association rules, Markov transition heatmap and flow diagram, K-Means segment map, RFM customer segments |
| **Model lab** | Cross-validated leaderboard, ROC / PR curves, calibration and lift, an interactive threshold simulator with confusion matrix, permutation and SHAP importance |
| **Score a session** | Describe a pre-cart visit, get a calibrated probability, intent band, SHAP drivers, expected order value and a next-best-action |
| **Methodology** | Pipeline diagram, cleaning rules, algorithms, validation protocol and an explicit limitations section |

The sidebar switches between the synthetic and UCI workspaces and shows whether
artifacts are present.

## Project structure

```
Customer Behaviour Prediction/
├── streamlit_app.py            # dashboard entrypoint + navigation + theme
├── app_pages/                  # six dashboard pages
│   ├── overview.py
│   ├── explore.py
│   ├── mining.py
│   ├── model_lab.py
│   ├── score.py
│   └── methodology.py
├── src/webmining/
│   ├── config.py               # paths, page taxonomy, feature specs
│   ├── generate.py             # event-level synthetic web-log simulator
│   ├── datasets.py             # UCI download / extraction
│   ├── cleaning.py             # bot filtering, classification, sessionisation
│   ├── features.py             # full / pre-cart snapshots, causal history, UCI adapter
│   ├── mining.py               # Apriori, n-grams, Markov, clustering, RFM
│   ├── modeling.py             # model zoo, tuning, calibration, metrics, SHAP
│   ├── plots.py                # static matplotlib report figures
│   ├── pipeline.py             # CLI orchestration
│   └── app_utils.py            # cached loaders and chart helpers
├── tests/                      # 36 pytest tests
├── data/
│   ├── raw/                    # generated log + UCI CSV
│   └── processed/<dataset>/    # events, sessions, model_features
├── artifacts/<dataset>/        # model.joblib, metrics.json, mining.json
├── reports/figures/<dataset>/  # PNG figures for the written report
├── docs/project_report.md      # long-form report
├── .streamlit/config.toml      # native theme
├── pyproject.toml
└── requirements.txt
```

## Methodology summary

### Cleaning and sessionisation

- Bots are detected from the user agent; 4xx/5xx responses and static assets are
  dropped; duplicate event ids are removed; missing cookies fall back to an
  IP + user-agent fingerprint.
- A session ends after 30 minutes of inactivity, an external referrer, a
  campaign change or a completed purchase.
- URLs are mapped to `home`, `search`, `category`, `product`, `wishlist`,
  `content`, `account`, `support`, `cart`, `checkout`, `purchase` and `other`.

### Leakage-free feature snapshot

The synthetic model is scored from the pages that occurred **before the first
cart or checkout event**. Target and revenue still come from the full visit.
This removes the two most damaging leaks (`cart_adds`, `reached_checkout`) and
makes the score actionable while the visitor is still browsing. Customer
history features are strictly causal: a session only sees earlier sessions.

### Mining

- **Apriori** over page-type baskets with support, confidence, lift, leverage
  and conviction.
- **Frequent paths** as contiguous 2–4 page n-grams, counted once per session,
  with conversion lift versus the site average.
- **Markov chain** over page types with Laplace smoothing, evaluated on the most
  recent 20% of sessions against a majority-class baseline.
- **K-Means** on scaled engagement/funnel features, with the cluster count
  chosen by silhouette score and a PCA projection for the dashboard.
- **RFM segmentation** for customers with a persistent id.

### Modelling and validation

- Four candidate pipelines share the same preprocessing: median/most-frequent
  imputation, standard scaling for numerics, infrequent-category one-hot
  encoding for categoricals.
- **Synthetic:** temporal holdout (last 20% of sessions) and
  `StratifiedGroupKFold` by customer. **UCI:** stratified 80/20 holdout and
  `StratifiedKFold`.
- The winner is chosen by **cross-validated PR-AUC**, then calibrated with
  isotonic regression fitted on out-of-fold predictions. The decision threshold
  maximises F1 on the calibrated out-of-fold scores.
- The holdout set is used only for reporting. Explainability uses permutation
  importance and SHAP, aggregated back to the original input columns.

## Reproducibility notes

- Seeds are fixed (`SEED = 42`) for generation, splitting, tuning, clustering
  and sampling.
- Processed data is written as CSV because the Parquet/Arrow DLL is blocked in
  some locked-down Windows environments; the loaders still prefer Parquet when
  present.
- Artifacts include the fitted preprocessing pipeline, calibrator, decision
  threshold, feature defaults and a SHAP background sample, so the dashboard can
  score and explain a row without retraining.
- `metrics.json` stores curve coordinates (ROC, PR, calibration, threshold and
  lift) so the dashboard can redraw them without re-running scikit-learn.

## Limitations

- The synthetic generator encodes assumptions; its effect sizes are chosen, not
  measured. Use it to demonstrate method, not to claim market truth.
- Association rules and clusters are descriptive, not causal.
- The UCI extract has no paths or customer ids; path mining and retention
  analysis are out of scope there.
- A production deployment needs drift monitoring, consent management, hashed
  identifiers and periodic recalibration.

## License

MIT. See `LICENSE`.
