# Customer Behaviour Prediction Using Web Usage Mining

**Beacon: an end-to-end clickstream mining and purchase-propensity system**

---

## Abstract

E-commerce teams sit on a rich but noisy record of how visitors browse: web
server logs. Turning that record into a usable purchase-intent signal requires
more than fitting a classifier. The logs must be cleaned, split into sessions,
mapped to a page taxonomy, enriched with behavioural and customer-history
features, and mined for interpretable patterns before a model is trained. This
report describes **Beacon**, a complete web usage mining system that performs
those steps on two datasets: a purpose-built event-level synthetic clickstream
and the public UCI *Online Shoppers Purchasing Intention* dataset.

The central methodological choice is **leakage-aware framing**. A naive model
trained on full-session features can read cart and checkout completion and
report near-perfect accuracy that is useless in production. Beacon instead
freezes each synthetic session before the first cart or checkout event, keeps
the outcome label from the full visit, and excludes post-intent columns from the
feature set. The resulting model ranks visitors early enough to intervene, while
remaining honest about what it can know.

Four classifiers compete under customer-grouped or stratified cross-validation.
The winner is selected by cross-validated average precision, calibrated with
isotonic regression, threshold-tuned on out-of-fold predictions and explained
with SHAP. Web usage mining is implemented in-house — Apriori association rules,
frequent navigation paths, a first-order Markov next-page model, K-Means session
segments and RFM customer segments — so the project has no dependency on
`mlxtend` or `seaborn`. A six-page Streamlit dashboard exposes the results,
including a live scoring form that returns a calibrated probability, the
drivers behind it and a next-best action.

**Keywords:** web usage mining, clickstream, purchase intention, association
rules, Markov chain, customer segmentation, calibrated classification, SHAP.

---

## 1. Introduction

### 1.1 Problem

A visitor's path through an online store is a sequence of weak signals: a search
query, two product pages, a pause, a return to the category page. Individually
none of these implies a purchase. Together they often do. The practical question
is not *"will this visit convert?"* in hindsight, but *"is this visit worth
intervening in now?"* — before the visitor reaches the cart, while a nudge can
still change the outcome.

Answering that question requires three things that are usually handled
separately:

1. **Data engineering** — logs must be cleaned and sessionised before any
   behaviour can be measured.
2. **Descriptive mining** — funnels, paths, associations and segments explain
   what visitors do and provide the vocabulary for interventions.
3. **Predictive modelling** — a calibrated probability turns behaviour into a
   ranked queue that a marketing or UX team can act on.

Beacon integrates all three in one reproducible pipeline.

### 1.2 Objectives

- Build a realistic, offline, event-level web log so the project demonstrates
  real cleaning and sessionisation rather than starting from a tidy table.
- Provide a second, external benchmark (UCI) to show that the pipeline
  generalises beyond the synthetic assumptions.
- Engineer features that are available **at scoring time**, and prove the
  absence of cart/checkout leakage with tests.
- Implement the core web-mining algorithms directly, so their assumptions and
  outputs are transparent.
- Evaluate models with metrics appropriate to rare events, calibrate the chosen
  model, and explain individual predictions.
- Deliver an interactive dashboard that a non-specialist can explore without
  running code.

### 1.3 Contributions

- A leakage-aware **pre-cart snapshot** for clickstream propensity modelling.
- A compact **in-house web usage mining toolkit**: Apriori, association rules,
  n-gram paths, Markov chains, K-Means and RFM segmentation.
- A **dual-dataset** design that makes the limits of each data source explicit
  (paths and customer ids exist only in the synthetic log).
- A **reproducible artifact contract**: one CLI run produces every table,
  metric, model and figure the dashboard consumes.
- A **tested** implementation (36 unit tests) with specific regression tests for
  sessionisation and feature leakage.

---

## 2. Background

### 2.1 Web usage mining

Web usage mining is the application of data-mining techniques to web access
records. Classical work divides it into preprocessing (cleaning, user and
session identification, path completion), pattern discovery (statistics,
association rules, sequential patterns, clustering) and pattern analysis
(filtering and interpretation). Beacon follows this structure directly.

Two families of pattern are especially useful for e-commerce:

- **Association rules** describe co-occurrence. If a visitor who sees
  *Category* and *Product* very often also sees *Cart*, that is a rule with high
  confidence. Rules are easy to communicate but are not causal.
- **Sequential patterns and Markov chains** describe order. A first-order
  Markov chain estimates the distribution of the next page given the current
  page. It is a strong, interpretable baseline for next-page prediction and a
  convenient way to visualise navigation flow.

### 2.2 Purchase intention prediction

The UCI *Online Shoppers Purchasing Intention* dataset is a standard benchmark
for session-level purchase prediction. Published baselines typically report
ROC-AUC in the low-to-mid 0.90s and F1 around 0.6–0.7, with performance driven
by page values, exit rate, product-page engagement and visitor type. Beacon
reproduces that regime and adds the parts the UCI data cannot support: paths,
customer history and live scoring.

The synthetic workspace is designed to make the prediction problem *hard but
learnable*. Purchase probability depends on a latent visitor propensity, traffic
source, device, recency, loyalty and seasonality. Browsing depth and engagement
are themselves driven by propensity, so pre-cart behaviour carries real signal
without any direct outcome leak.

### 2.3 Evaluation under class imbalance

Purchases are rare. Accuracy is misleading because a model that predicts "no
purchase" everywhere can score above 95%. Beacon therefore reports:

- **ROC-AUC** for ranking quality across all thresholds.
- **PR-AUC / average precision** as the primary selection metric, because it
  focuses on the positive class.
- **Precision, recall and F1** at a tuned threshold.
- **Brier score** for probability calibration.
- **Lift and capture** at the top decile, which translate ranking quality into a
  targeting decision.

---

## 3. Data

### 3.1 Synthetic event-level clickstream

The generator simulates a mid-sized store over 180 days. Each human visit draws
a latent propensity and a loyalty level, then samples a page path from a
transition matrix with funnel-aware adjustments. Purchases follow a separate
probabilistic process whose logit depends on returning status, traffic source,
device, holiday period, weekend, session ordinal and latent propensity. Buying
visits are built with a discovery-only prefix followed by a reserved
`cart → checkout → purchase` tail. Non-buying visits may still reach the cart or
checkout and abandon.

The resulting raw log is deliberately messy:

- bot traffic from crawler user agents,
- 404 and 500 responses,
- static asset requests,
- duplicate event ids,
- external referrers and campaign changes,
- customers with multiple visits across the period,
- new and returning visitors.

The raw log has no session id and no `converted` column. Both are derived by the
pipeline, which is what a real deployment would do. The default run generates
36,000 human sessions plus bots; the final artefacts in this repository use that
scale.

### 3.2 UCI Online Shoppers Purchasing Intention

The UCI extract contains 12,330 sessions and 17 predictors: administrative,
informational and product-related page counts and durations, bounce and exit
rates, page value, special-day closeness, month, operating system, browser,
region, traffic type, visitor type and weekend flag. The target `Revenue` is
true for 15.47% of sessions.

It is already session-level. There are no page paths, timestamps or customer
identifiers, so association rules, Markov chains, retention analysis and truly
temporal validation are unavailable. Beacon uses it as an external benchmark for
the modelling stage and for session clustering.

### 3.3 Target definition and schema

For the synthetic data the target is defined by the presence of a
`/checkout/success` page view. Revenue is the order value attached to that
event. The processed session table contains identifiers, timing, engagement
counts, funnel depth, context, causal history, the target and revenue. The
modelling table is the same rows viewed through the pre-cart snapshot.

### 3.4 Ethics and privacy

The synthetic log contains no real people. The UCI data is public and
anonymised. A production version of this pipeline would need consent-aware
collection, hashed identifiers, retention limits and a review of whether
behavioural targeting is appropriate for the population being scored. The
report treats the model as decision support, not an autonomous decision-maker.

---

## 4. Methodology

### 4.1 Cleaning

The cleaning stage applies, in order:

1. Timestamp parsing and invalid-row removal.
2. Duplicate event-id removal.
3. Bot removal via user-agent pattern matching.
4. Failed-request removal (status ≥ 400 or missing).
5. URL normalisation (lower-case, strip query, fragment and trailing slash).
6. Static-asset removal by extension.
7. Cookie fallback to an IP + user-agent fingerprint when the cookie is absent.
8. Page-type and product-category classification.

Every step records a count, and the pipeline writes a cleaning report. This makes
the data loss auditable rather than silent.

### 4.2 Sessionisation

Events are sorted by user, timestamp and event id. A new session starts when:

- the user changes,
- the gap since the previous event exceeds 30 minutes,
- the request has an external referrer,
- the campaign changes,
- the previous page was a purchase.

Sessions receive stable ids of the form `<user>-S<number>`. The 30-minute
inactivity window is the de-facto analytics convention and is exposed as a
configuration constant.

### 4.3 Page taxonomy and funnel

URLs are mapped to twelve page types: home, search, category, product, wishlist,
content, account, support, cart, checkout, purchase and other. A separate funnel
map assigns stages 0–6. The funnel is used for features (`max_funnel_stage`) and
for the funnel chart; the terminal purchase stage is excluded from feature
calculation.

### 4.4 Feature engineering and leakage control

Features fall into four groups:

| Group | Examples |
| --- | --- |
| Engagement | pageviews, distinct pages, duration, pages per minute, bounce |
| Navigation | product/category/search/wishlist counts, deepest funnel stage, entry and exit page |
| Context | traffic source, device, browser, OS, country, campaign, hour, day, month |
| History | previous sessions, days since last visit, historical conversion rate, lifetime index |

Two design decisions matter most.

**Pre-cart snapshot.** For the synthetic model, events at or after the first
cart/checkout event are removed before aggregation. The target and revenue are
computed from the full visit *before* truncation. As a result, the model never
sees `cart_adds`, `checkout_starts`, `reached_cart` or `reached_checkout` for
ordinary sessions, and `max_funnel_stage` is capped at the product stage. A
session that lands directly on `/cart` keeps its landing event so it does not
disappear; this edge case is tested explicitly.

**Causal customer history.** A session's history features use only earlier
sessions from the same user. Cumulative sums include the current row, so the
current session's target, pageviews and duration are subtracted. Recency is the
gap to the previous session, clipped to 365 days, with 365 used for first-time
visitors.

### 4.5 Web usage mining

- **Apriori.** Candidate generation with subset pruning, support counted over
  session baskets. `association_rules` keeps single-consequent rules above
  confidence and lift floors and reports support, confidence, lift, leverage and
  conviction.
- **Frequent paths.** Contiguous 2–4 page n-grams, counted once per session,
  ranked by count and annotated with conversion rate and lift versus the site
  average.
- **Markov chain.** First-order transition counts with Laplace smoothing,
  evaluated on the most recent 20% of sessions. Top-1 and top-3 next-page
  accuracy are compared with a majority-class baseline.
- **Session clustering.** K-Means over scaled engagement and funnel features;
  the number of clusters is chosen by silhouette score over a small grid. A PCA
  projection supplies the two-dimensional map in the dashboard.
- **Customer RFM.** Recency, frequency and monetary value per customer, clustered
  and ranked into named segments.

### 4.6 Predictive modelling

All models share a preprocessing pipeline: median imputation with a missing
indicator for numerics, most-frequent imputation and infrequent-category
one-hot encoding for categoricals. Numerics are standard-scaled. The candidate
zoo is:

1. Logistic regression with balanced class weights (interpretable baseline).
2. Random forest with balanced subsampling.
3. Histogram gradient boosting.
4. XGBoost, optionally tuned with a small randomized search.

The synthetic split is temporal: the last 20% of sessions by start time form the
holdout, and cross-validation groups by customer so the same visitor cannot
appear in both folds. UCI uses a stratified 80/20 holdout and stratified folds.
Model selection uses mean cross-validated average precision, not the holdout.

### 4.7 Calibration and threshold selection

Out-of-fold probabilities from the selected model are used to fit an isotonic
calibrator. A threshold is chosen to maximise F1 on the calibrated out-of-fold
scores. The holdout set is then scored once with the calibrator and threshold.
This separation is important: tuning the threshold on the holdout would inflate
the reported F1.

### 4.8 Explainability

Global importance is measured two ways: permutation importance on holdout
average precision, and mean absolute SHAP contribution aggregated back to the
original input columns. For individual predictions, the dashboard shows the
signed SHAP contributions in log-odds. Tree models use `TreeExplainer`; logistic
regression uses a linear explainer with a stored transformed background sample.

---

## 5. Implementation

The codebase is a `src`-layout Python package with a CLI and a Streamlit app.

- `webmining.pipeline` orchestrates generation/loading, cleaning, feature
  building, mining, training and figure rendering. It supports `--dataset`,
  `--sessions`, `--days`, `--quick`, `--no-tune`, `--force-generate`,
  `--skip-figures` and `--download-uci`.
- `webmining.modeling` persists a bundle containing the fitted pipeline,
  calibrator, threshold, feature lists, defaults and SHAP background. The app
  loads that bundle with `joblib`.
- `webmining.app_utils` centralises cached loaders and chart styling. Heavy
  objects use `st.cache_data` / `st.cache_resource` so navigation is fast.
- The dashboard uses `st.navigation` and `st.Page`, native theming via
  `.streamlit/config.toml`, `st.echarts_chart` for interactive charts and
  `width="stretch"` layout conventions.

Processed data is stored as CSV. Parquet is preferred by the loaders when
present, but the pipeline writes CSV because the Arrow Parquet DLL is blocked in
some locked-down Windows environments. This is a deployment constraint, not a
modelling choice.

---

## 6. Results

<!-- RESULTS:START -->

### 6.1 Dataset summary

| Workspace | Sessions | Buyers | Positive rate | Customers | Train rows | Holdout rows |
| --- | --: | --: | --: | --: | --: | --: |
| **Synthetic clickstream** | 35,810 | 1,907 | 5.3% | 22,265 | 28,648 | 7,162 |
| **UCI online shoppers** | 12,330 | 1,908 | 15.5% | — | 9,864 | 2,466 |

### 6.2 Cross-validated model comparison

**Synthetic clickstream** — 3-fold StratifiedGroupKFold (customer groups), scored on average_precision.

| Model | CV ROC-AUC | CV PR-AUC | CV F1 |
| --- | --: | --: | --: |
| **Logistic Regression** | 0.924 ± 0.004 | 0.432 ± 0.013 | 0.330 |
| XGBoost | 0.925 ± 0.004 | 0.430 ± 0.018 | 0.340 |
| Hist Gradient Boosting | 0.923 ± 0.005 | 0.418 ± 0.018 | 0.348 |
| Random Forest | 0.922 ± 0.004 | 0.413 ± 0.021 | 0.427 |

**UCI online shoppers** — 3-fold StratifiedKFold, scored on average_precision.

| Model | CV ROC-AUC | CV PR-AUC | CV F1 |
| --- | --: | --: | --: |
| **XGBoost** | 0.934 ± 0.004 | 0.752 ± 0.015 | 0.667 |
| Hist Gradient Boosting | 0.933 ± 0.004 | 0.746 ± 0.015 | 0.665 |
| Random Forest | 0.927 ± 0.004 | 0.727 ± 0.019 | 0.686 |
| Logistic Regression | 0.903 ± 0.005 | 0.655 ± 0.017 | 0.616 |

### 6.3 Holdout performance of the selected models

Metrics are reported on the untouched holdout at the threshold that maximises F1 on calibrated out-of-fold predictions. Lift and capture use the top decile of scored sessions.

| Metric | Synthetic clickstream | UCI online shoppers |
| --- | --: | --: |
| ROC-AUC | 0.918 | 0.931 |
| PR-AUC (average precision) | 0.425 | 0.734 |
| Precision | 0.426 | 0.647 |
| Recall | 0.476 | 0.707 |
| F1 | 0.450 | 0.676 |
| Brier score | 0.046 | 0.070 |
| Decision threshold | 0.22 | 0.40 |
| Lift @ 10% | 4.20× | 3.94× |
| Buyers captured @ 10% | 80.6% | 75.6% |
| Calibration MAE | 0.006 | 0.007 |
| Confusion (TN / FP / FN / TP) | 6394 / 300 / 245 / 223 | 1937 / 147 / 112 / 270 |

The XGBoost search selected `colsample_bytree=0.8`, `learning_rate=0.03`, `max_depth=4`, `min_child_weight=1`, `n_estimators=350`, `subsample=0.8` (best CV PR-AUC 0.430).

### 6.4 What the models listen to

| Workspace | Top SHAP features (mean |SHAP|) | Top permutation features (drop in AP) |
| --- | --- | --- |
| **Synthetic clickstream** | max_funnel_stage (2.26), bounce (1.55), n_pageviews (0.98), pages_per_min (0.45) | n_pageviews (0.259), max_funnel_stage (0.124), bounce (0.105), product_views (0.080) |
| **UCI online shoppers** | page_values (1.90), month (0.91), exit_rates (0.26), traffic_type (0.17) | page_values (0.539), month (0.058), exit_rates (0.034), bounce_rates (0.024) |

### 6.5 Web usage mining findings

| Finding | Synthetic clickstream | UCI online shoppers |
| --- | --: | --: |
| Association rules | 60 | — (no ordered baskets) |
| Frequent navigation paths | 25 | — |
| Markov next-page top-1 | 55.9% | — |
| Markov next-page top-3 | 80.7% | — |
| Majority-class baseline | 20.2% | — |
| Session clusters | 3 (silhouette 0.51) | 4 (silhouette 0.40) |
| Customer RFM segments | 4 (silhouette 0.53) | — (no customer id) |

**Strongest association rules (synthetic).** Rules with a `purchase` consequent are excluded from the dashboard's action list, but remain informative about funnel completion. The table shows the highest-lift rules overall.

| Antecedent pages | Consequent | Support | Confidence | Lift |
| --- | --- | --: | --: | --: |
| checkout + support | purchase | 1.8% | 59.6% | 7.25 |
| checkout + wishlist | purchase | 2.2% | 50.5% | 6.14 |
| checkout + search | purchase | 4.7% | 38.3% | 4.66 |
| cart + support | purchase | 1.8% | 37.0% | 4.50 |
| cart + wishlist | purchase | 2.2% | 32.4% | 3.94 |

**Frequent navigation paths (synthetic).** Counted once per session; conversion is the share of sessions containing the path that purchased, and lift compares it with the site-wide conversion rate.

| Path | Sessions | Support | Conversion | Lift vs. average |
| --- | --: | --: | --: | --: |
| Category -> Product | 10,130 | 28.3% | 12.4% | 2.34× |
| Product -> Cart | 8,839 | 24.7% | 12.9% | 2.43× |
| Cart -> Checkout | 7,465 | 20.8% | 25.1% | 4.70× |
| Product -> Product | 6,846 | 19.1% | 15.8% | 2.97× |
| Product -> Cart -> Checkout | 5,004 | 14.0% | 22.5% | 4.23× |
| Search -> Product | 4,777 | 13.3% | 12.8% | 2.40× |

**Session segments (synthetic).** K-Means on scaled engagement and funnel features, with `k` selected by silhouette score.

| Segment | Sessions | Share | Conversion | Pages | Duration (min) |
| --- | --: | --: | --: | --: | --: |
| High-intent converters | 8,862 | 24.8% | 21.4% | 6.0 | 4.8 |
| Cart / checkout abandoners | 14,004 | 39.1% | 0.1% | 4.9 | 3.8 |
| Quick bouncers | 12,944 | 36.1% | 0.0% | 1.0 | 0.0 |

**Customer RFM segments (synthetic).** Recency, frequency and monetary value per customer, clustered and named by rank.

| RFM segment | Customers | Share | Recency (days) | Frequency | Monetary | Conversion |
| --- | --: | --: | --: | --: | --: | --: |
| Champions | 1,772 | 8.0% | 53 | 2.39 | $79.07 | 59.4% |
| Slipping away | 6,753 | 30.3% | 132 | 1.11 | $0.00 | 0.0% |
| Loyal visitors | 6,547 | 29.4% | 37 | 2.58 | $0.00 | 0.0% |
| Recent browsers | 7,193 | 32.3% | 40 | 1.00 | $0.00 | 0.0% |

### 6.6 Interpretation

The synthetic model separates buyers from browsers before any cart event, with 0.918 ROC-AUC and 0.425 PR-AUC against a 5.3% base rate. The top decile contains 81% of buyers, so a team with capacity for 10% of sessions reaches roughly 4.2× more buyers than random targeting. Engagement depth (`n_pageviews`, `max_funnel_stage`, `bounce`) dominates, which is consistent with the generator's design: browsing depth is an early expression of latent intent rather than a consequence of checkout.

The UCI benchmark reaches 0.931 ROC-AUC and 0.734 PR-AUC, in line with published baselines. Page values, exit/bounce rates and product engagement carry the signal. The higher PR-AUC mainly reflects a less imbalanced target (15.5% versus 5.3%) and a feature table purpose-built for purchase prediction.

Descriptive mining adds the *why*. The Markov chain predicts the next page with 55.9% top-1 accuracy versus a 20.2% majority baseline, the clusters recover interpretable quick-bounce, browse-only and high-intent profiles, and the RFM segments concentrate revenue in a small champion group. None of these are causal claims, but they are actionable hypotheses for experimentation.

<!-- RESULTS:END -->

### 6.7 Figures

**Synthetic clickstream.**

| | |
| --- | --- |
| ![](../reports/figures/synthetic/roc_pr.png) | ![](../reports/figures/synthetic/calibration_lift.png) |
| *ROC and PR curves on the temporal holdout.* | *Calibration curve and decile lift.* |
| ![](../reports/figures/synthetic/funnel.png) | ![](../reports/figures/synthetic/conversion_breakdown.png) |
| *Session funnel.* | *Conversion by traffic source, device and visitor type.* |
| ![](../reports/figures/synthetic/clusters.png) | ![](../reports/figures/synthetic/customer_segments.png) |
| *K-Means session segments in PCA space.* | *RFM customer segments.* |
| ![](../reports/figures/synthetic/feature_importance.png) | ![](../reports/figures/synthetic/shap_importance.png) |
| *Permutation importance on holdout average precision.* | *Mean absolute SHAP contribution.* |

**UCI online shoppers.**

| | |
| --- | --- |
| ![](../reports/figures/uci/roc_pr.png) | ![](../reports/figures/uci/calibration_lift.png) |
| *ROC and PR curves on the stratified holdout.* | *Calibration curve and decile lift.* |
| ![](../reports/figures/uci/model_comparison.png) | ![](../reports/figures/uci/clusters.png) |
| *Cross-validated model comparison.* | *Session segments in PCA space.* |
| ![](../reports/figures/uci/feature_importance.png) | ![](../reports/figures/uci/shap_importance.png) |
| *Permutation importance.* | *Mean absolute SHAP contribution.* |

---

## 7. Discussion

The results support three practical conclusions.

**Pre-cart behaviour is genuinely predictive.** The synthetic model ranks
visitors well before any cart event. That is the useful regime: a score that
only rises after checkout has started is a report, not an intervention.

**Calibration changes the conversation.** A ranking metric answers "who is
first?"; a calibrated probability answers "what is this visit worth?" and
"which threshold matches our outreach capacity?" The dashboard's threshold
simulator makes that trade-off explicit with live precision, recall, flagged
volume and captured buyers.

**Mining provides the *why*.** The model says a session is high intent; the
paths, rules and Markov chain suggest what the visitor is doing and where the
journey usually goes next. Segment profiles add a customer-level view for
retention and lifecycle marketing. None of these are causal claims, but they are
useful hypotheses for experiments.

---

## 8. Limitations and future work

- **Synthetic assumptions.** The generator's effect sizes are designed, not
  estimated. Synthetic metrics validate the method, not the market.
- **Descriptive mining is not causal.** High-lift paths may simply reflect
  pre-existing intent.
- **UCI has no paths or customer ids.** Path mining and retention analysis are
  impossible there.
- **Single holdout.** A rolling-origin evaluation over several time windows
  would give a more stable estimate of temporal performance.
- **No drift monitoring.** A production system should track feature drift,
  calibration drift and conversion rate by segment, and retrain on a schedule.
- **No uplift modelling.** The next step beyond propensity is estimating the
  *incremental* effect of an intervention, which requires experimental or
  quasi-experimental data.
- **Privacy and governance.** Real deployments need consent, minimisation and
  human oversight.

---

## 9. Conclusion

Beacon shows that customer behaviour prediction is a pipeline problem before it
is a model problem. Cleaning and sessionisation make the data meaningful;
leakage-aware feature engineering makes the score honest; mining makes it
interpretable; calibration makes it usable; and a well-designed dashboard makes
it accessible. The project delivers all of these in a reproducible, tested
package with two datasets, a CLI, a model bundle and an interactive application.

---

## References

1. Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association
   rules. *Proceedings of VLDB*.
2. Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time
   prediction of online shoppers' purchasing intention using multilayer
   perceptron and LSTM recurrent neural networks. *Neural Computing and
   Applications*, 31, 6893–6908.
3. UCI Machine Learning Repository. *Online Shoppers Purchasing Intention
   Dataset* (ID 468).
4. Srivastava, J., Cooley, R., Deshpande, M., & Tan, P.-N. (2000). Web usage
   mining: Discovery and applications of usage patterns from web data. *ACM
   SIGKDD Explorations*, 1(2), 12–23.
5. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting
   model predictions. *NeurIPS*.
6. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with
   supervised learning. *ICML*.

---

## Appendix A — Commands

```bash
# full rebuild, both datasets, tuning enabled
python -m webmining.pipeline --dataset all --force-generate

# inspect artifacts and launch the dashboard
python -m streamlit run streamlit_app.py

# tests
python -m pytest
```

## Appendix B — Metric definitions

- **ROC-AUC** — probability that a random buyer is ranked above a random
  non-buyer.
- **PR-AUC / average precision** — area under the precision-recall curve;
  sensitive to the positive class and preferred under imbalance.
- **F1** — harmonic mean of precision and recall at a chosen threshold.
- **Brier score** — mean squared error of predicted probabilities; lower is
  better.
- **Lift @ k%** — share of all buyers captured in the top k% of scored sessions,
  divided by k%.
- **Silhouette** — mean separation of clusters, from −1 (wrong cluster) to 1
  (dense, well-separated clusters).
