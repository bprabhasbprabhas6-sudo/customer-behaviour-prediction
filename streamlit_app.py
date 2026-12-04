"""Beacon - customer behaviour dashboard entrypoint.

Run with::

    python -m streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st  # noqa: E402

from webmining.app_utils import (  # noqa: E402
    artifact_status,
    dataset_label,
    fmt_metric,
    fmt_pct,
    load_metrics,
    pipeline_command,
)

st.set_page_config(
    page_title="Beacon · Customer Behaviour Lab",
    page_icon=":material/query_stats:",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
:root {
  --brand: #4F46E5;
  --ink: #0F172A;
  --slate: #64748B;
  --line: #E2E8F0;
}
html, body, [class*="css"] { font-family: Inter, "Segoe UI", sans-serif; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1440px; }

.page-head { margin-bottom: 1.2rem; }
.page-head .eyebrow {
  font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--brand); font-weight: 700; margin-bottom: 0.25rem;
}
.page-head h1 { font-size: 2.05rem; line-height: 1.15; margin: 0 0 0.35rem 0; color: var(--ink); letter-spacing: -0.02em; }
.page-head p { color: var(--slate); font-size: 0.98rem; max-width: 760px; margin: 0; }

.section-head { margin: 0.6rem 0 0.5rem 0; }
.section-head h2 { font-size: 1.12rem; margin: 0; color: var(--ink); letter-spacing: -0.01em; }
.section-head p { color: var(--slate); font-size: 0.88rem; margin: 0.15rem 0 0 0; }

.brand { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.35rem; }
.brand-mark {
  width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
  background: linear-gradient(135deg, #4F46E5, #0EA5E9); color: white;
  font-weight: 800; font-size: 0.95rem; letter-spacing: -0.03em;
}
.brand-name { font-weight: 750; font-size: 1.05rem; color: var(--ink); letter-spacing: -0.02em; }
.brand-sub { font-size: 0.7rem; color: var(--slate); letter-spacing: 0.06em; text-transform: uppercase; }

.badge {
  display: inline-flex; align-items: center; gap: 0.35rem;
  font-size: 0.74rem; font-weight: 600; padding: 0.22rem 0.6rem;
  border-radius: 999px; background: #EEF2FF; color: #4338CA;
  border: 1px solid #E0E7FF; margin-right: 0.35rem;
}
.badge.good { background: #ECFDF5; color: #047857; border-color: #D1FAE5; }
.badge.warn { background: #FFFBEB; color: #B45309; border-color: #FEF3C7; }
.badge.muted { background: #F8FAFC; color: #475569; border-color: #E2E8F0; }
.hero {
  border: 1px solid var(--line); border-radius: 18px; padding: 1.05rem 1.25rem;
  background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
  margin-bottom: 1.1rem;
}
.hero h3 { margin: 0 0 0.2rem 0; font-size: 1.02rem; color: var(--ink); }
.hero p { margin: 0; color: var(--slate); font-size: 0.9rem; }
.small-note { color: var(--slate); font-size: 0.78rem; }
div[data-testid="stMetric"] {
  background: white; border: 1px solid #E2E8F0; border-radius: 14px; padding: 0.8rem 0.95rem;
}
div[data-testid="stMetricLabel"] p { font-size: 0.78rem; color: #64748B; }
div[data-testid="stMetricValue"] { color: #0F172A; }
[data-testid="stSidebar"] { border-right: 1px solid #E2E8F0; }
[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
.stTabs [data-baseweb="tab-list"] { gap: 0.25rem; }
.stTabs [data-baseweb="tab"] { font-size: 0.9rem; }
code { font-size: 0.82rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar: workspace switcher
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">B</div>
          <div>
            <div class="brand-name">Beacon</div>
            <div class="brand-sub">Customer behaviour lab</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Web usage mining · purchase propensity · segmentation")

    st.markdown("##### Workspace")
    st.radio(
        "Dataset",
        options=["synthetic", "uci"],
        format_func=dataset_label,
        key="dataset",
        label_visibility="collapsed",
    )

    dataset = st.session_state.get("dataset", "synthetic")
    status = artifact_status(dataset)
    if all(status.values()):
        metrics = load_metrics(dataset)
        st.markdown(
            f'<span class="badge good">Artifacts ready</span>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"{metrics['best_model']} · ROC-AUC {fmt_metric(metrics['holdout']['roc_auc'])} · "
            f"trained {metrics['generated_at'][:10]}"
        )
    else:
        st.markdown('<span class="badge warn">Pipeline not run</span>', unsafe_allow_html=True)
        st.code(pipeline_command(dataset), language="bash")

    if st.button("Reload artifacts", icon=":material/refresh:", width="stretch"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.toast("Cache cleared", icon=":material/check_circle:")

    st.divider()
    with st.expander("About this build", icon=":material/info:"):
        st.markdown(
            """
            **Beacon** scores live shopping sessions, mines navigation patterns and
            segments customers. The synthetic workspace replays an event-level
            web log; the UCI workspace uses the public *Online Shoppers
            Purchasing Intention* dataset.

            Models are trained on a time-aware split with customer-grouped
            cross-validation, calibrated with isotonic regression and explained
            with SHAP.
            """
        )
    st.caption("Python · pandas · scikit-learn · XGBoost · SHAP · Streamlit")

if not status["sessions"]:
    st.error(
        f"Processed data for **{dataset_label(dataset)}** is missing. "
        f"Run `{pipeline_command(dataset)}` from the project root.",
        icon=":material/database_off:",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

pages = [
    st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("app_pages/explore.py", title="Explore sessions", icon=":material/travel_explore:"),
    st.Page("app_pages/mining.py", title="Pattern mining", icon=":material/hub:"),
    st.Page("app_pages/model_lab.py", title="Model lab", icon=":material/model_training:"),
    st.Page("app_pages/score.py", title="Score a session", icon=":material/online_prediction:"),
    st.Page("app_pages/methodology.py", title="Methodology", icon=":material/menu_book:"),
]
navigation = st.navigation(pages, position="sidebar")
navigation.run()
