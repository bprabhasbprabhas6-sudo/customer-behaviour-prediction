from __future__ import annotations

import streamlit as st

from webmining.app_utils import (
    dataset_label,
    fmt_int,
    fmt_pct,
    load_metrics,
    page_header,
    section_header,
)
from webmining.config import SESSION_TIMEOUT_MINUTES

dataset = st.session_state.get("dataset", "synthetic")
metrics = load_metrics(dataset)
is_synthetic = dataset == "synthetic"

page_header(
    "Methodology",
    "How Beacon works",
    "From raw web logs to a calibrated purchase score: the cleaning rules, the mining algorithms, the validation protocol and the honest limits of the result.",
)

tabs = st.tabs(
    [
        ":material/account_tree: Pipeline",
        ":material/cleaning_services: Cleaning & features",
        ":material/hub: Web usage mining",
        ":material/model_training: Modelling & validation",
        ":material/warning: Limitations",
    ]
)

with tabs[0]:
    section_header("End-to-end pipeline", "Every stage is deterministic and reproducible from a single command.")
    st.code(
        "python -m webmining.pipeline --dataset all",
        language="bash",
    )
    stages = [
        ("1 · Generate / load", "Synthetic event log from a latent-propensity simulator, or the public UCI extract."),
        ("2 · Clean", "Drop bots, failed requests and static assets; classify URLs into page types."),
        ("3 · Sessionise", f"Group hits into visits using a {SESSION_TIMEOUT_MINUTES}-minute inactivity window."),
        ("4 · Engineer", "Session-level behaviour, funnel depth, temporal and customer-history features."),
        ("5 · Mine", "Association rules, n-gram paths, a Markov chain and K-Means segments."),
        ("6 · Model", "Four classifiers, grouped CV, calibration, threshold tuning and SHAP."),
        ("7 · Report", "Artifacts, metrics JSON and static figures consumed by this dashboard."),
    ]
    for title, body in stages:
        st.markdown(f"**{title}** — {body}")
    st.caption(
        "The app only reads artifacts. It never re-trains, so page loads stay fast and results stay reproducible."
    )

with tabs[1]:
    left, right = st.columns(2, gap="large")
    with left:
        section_header("Cleaning rules", "Applied before any session is built.")
        st.markdown(
            """
            - **Bots** identified from user-agent substrings (crawler, spider, bot, preview…).
            - **Failed requests** with a 4xx/5xx status are dropped.
            - **Static assets** (`.css`, `.js`, images, fonts) are ignored — they are not pages.
            - **Duplicate hits** within the same session are collapsed to the last event.
            - **Sessionisation** starts a new session after 30 minutes of inactivity or a new
              visitor id.
            """
        )
    with right:
        section_header("The leakage problem", "Why the snapshot is taken before the cart.")
        st.markdown(
            """
            Features such as *cart adds*, *checkout starts* or *reached checkout* are
            consequences of the same intent we are trying to predict. Including them produces
            near-perfect scores that collapse in production.

            Beacon therefore freezes each session **before the first cart or checkout event**.
            The target still comes from the full visit, so the model learns to spot intent
            early enough to act on it.
            """
        )
    section_header("Feature groups", "Everything the model can see at scoring time.")
    st.markdown(
        """
        | Group | Examples |
        | --- | --- |
        | Engagement | pageviews, distinct pages, duration, pages per minute, bounce |
        | Navigation | product / category / search / wishlist counts, deepest funnel stage, entry & exit page |
        | Context | traffic source, device, browser, OS, country, campaign, hour, day, month |
        | History | previous sessions, days since last visit, historical conversion rate, lifetime index |
        """
    )
    if not is_synthetic:
        st.info(
            "The UCI extract is already session-level: it provides page counts, durations, "
            "bounce/exit rates and page value for the same modelling step.",
            icon=":material/info:",
        )

with tabs[2]:
    section_header("Algorithms implemented from scratch", "No mlxtend or seaborn dependency.")
    st.markdown(
        f"""
        - **Association rules** — Apriori over page-type baskets with support, confidence and lift.
          In this workspace: **{fmt_int(metrics.get('n_rules', 0))}** rules retained.
        - **Frequent paths** — contiguous 2–4 page n-grams counted per session, ranked by
          support and conversion lift.
        - **Markov chain** — first-order page-to-page transition matrix, evaluated on the most
          recent 20% of sessions against a majority-class baseline.
        - **Session segments** — K-Means over scaled engagement/funnel features, with the cluster
          count chosen by silhouette score.
        - **Customer segments** — RFM-style recency, frequency and monetary clustering for
          visitors with a persistent id (synthetic only).
        """
    )
    st.caption(
        "The mining outputs are descriptive. They explain *what* visitors do; the supervised "
        "model is what estimates *whether* a visit will convert."
    )

with tabs[3]:
    left, right = st.columns(2, gap="large")
    with left:
        section_header("Validation protocol", "The same rules for every candidate model.")
        split = metrics["split"]
        split_line = (
            f"temporal holdout (train ends {split['train_end'][:10]})"
            if split.get("type") == "time"
            else "stratified 80/20 holdout"
        )
        st.markdown(
            f"""
            - **Split:** {split_line}, so the test set is never seen during fitting.
            - **Cross-validation:** {metrics['cv']['folds']} folds, {metrics['cv']['type']}.
            - **Selection metric:** mean cross-validated average precision (PR-AUC), not accuracy —
              purchases are rare.
            - **Calibration:** isotonic regression fitted on out-of-fold predictions.
            - **Threshold:** chosen to maximise F1 on the calibrated out-of-fold scores.
            """
        )
        st.metric("Training sessions", fmt_int(metrics["n_train"]))
        st.metric("Holdout sessions", fmt_int(metrics["n_test"]))
        st.metric("Holdout base rate", fmt_pct(metrics["test_positive_rate"]))
    with right:
        section_header("Chosen model", "Selected before the holdout was scored.")
        st.markdown(
            f"""
            <div class="hero">
              <h3>{metrics['best_model']}</h3>
              <p>ROC-AUC <b>{metrics['holdout']['roc_auc']:.3f}</b> ·
              PR-AUC <b>{metrics['holdout']['pr_auc']:.3f}</b> ·
              F1 <b>{metrics['holdout']['f1']:.3f}</b> ·
              Brier <b>{metrics['holdout']['brier']:.3f}</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            - **Why PR-AUC?** With a ~5–15% positive rate, ROC-AUC flatters weak models. PR-AUC
              tracks the precision you actually experience when acting on alerts.
            - **Why calibration?** A score of 0.30 should mean roughly a 30% chance of purchase.
              Isotonic regression makes the probabilities usable for expected-value decisions.
            - **Why SHAP?** Stakeholders need to know *why* a session was flagged, not just that
              it was.
            """
        )

with tabs[4]:
    section_header("What this project does not claim", "Read this before quoting a number.")
    st.markdown(
        """
        - **Synthetic ≠ real traffic.** The generator encodes plausible behaviour, but effect
          sizes are chosen, not measured. Treat synthetic metrics as a sanity check, and the UCI
          numbers as the external benchmark.
        - **Association rules are not causal.** A high-lift path may simply reflect intent that
          was already present.
        - **Survivorship in features.** The pre-cart snapshot removes leakage, but customers who
          never trigger a cart event are still represented by their browsing only.
        - **Distribution shift.** A model trained on last quarter's traffic needs monitoring:
          conversion rate, feature drift and calibration should be re-checked regularly.
        - **Privacy.** Real deployments must hash identifiers, respect consent and minimise
          retention. Nothing here stores personal data.
        """
    )
    st.warning(
        f"This workspace is **{dataset_label(dataset)}**. Switch datasets in the sidebar to compare "
        "the two very different data-generating processes.",
        icon=":material/compare_arrows:",
    )
