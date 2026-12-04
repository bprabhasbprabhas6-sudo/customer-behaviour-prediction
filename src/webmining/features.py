"""Session-level feature engineering.

Raw page views become a modelling table with two families of features:

* **Within-session behaviour** - depth, duration, funnel progress, page
  category counts, bounce, entry/exit pages.
* **Customer history** - how many times the visitor has been here before,
  their historical conversion rate, recency and average engagement.

History features are computed *causally* (only from earlier sessions), which
avoids leaking the current session's outcome into its own predictors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    CATEGORIES,
    COUNTRY_WEIGHTS,
    FUNNEL_STAGE,
    PAGE_TYPES,
    REVENUE_COLUMN,
    TARGET_COLUMN,
    UCI_CSV_NAME,
    UCI_RAW_DIR,
)

PAGE_COUNT_MAP = {
    "search_views": "search_count",
    "cart_views": "cart_adds",
    "checkout_views": "checkout_starts",
    "wishlist_views": "wishlist_adds",
    "content_views": "content_views",
    "support_views": "support_views",
    "account_views": "account_views",
    "product_views": "product_views",
    "category_views": "category_views",
}


def build_session_features(events: pd.DataFrame, snapshot: str = "full") -> pd.DataFrame:
    """Aggregate cleaned events into one row per session.

    Parameters
    ----------
    events:
        Output of :func:`webmining.cleaning.clean_web_logs`. Must contain
        ``session_id``, ``page_type``, ``is_purchase`` and ``timestamp``.
    snapshot:
        Which point in the session the features are observed from.

        * ``"full"`` - the whole visit, including cart and checkout events.
          Used for exploratory analysis and funnel mining.
        * ``"pre_cart"`` - only the pages *before* the first add-to-cart.
          This is the predictive view: the model scores a visitor while they
          are still browsing, so it never sees whether they went on to buy.
        * ``"pre_checkout"`` - only the pages before the first checkout start.

    The target and revenue are always computed from the full visit, so the
    truncated rows still carry their true outcome label.
    """
    if events.empty:
        raise ValueError("Cannot build features from an empty event table")
    if snapshot not in {"full", "pre_cart", "pre_checkout"}:
        raise ValueError(f"Unknown snapshot {snapshot!r}")

    events = events.sort_values(["session_id", "timestamp", "event_id"], kind="mergesort").copy()

    # Outcome labels must come from the untruncated visit.
    target = events.groupby("session_id", observed=True).agg(
        converted=("is_purchase", "max"),
        revenue=("order_value", "sum"),
    )

    if snapshot != "full":
        trigger = ("cart", "checkout") if snapshot == "pre_cart" else ("checkout",)
        trigger_time = (
            events.loc[events["page_type"].isin(trigger)]
            .groupby("session_id", observed=True)["timestamp"]
            .min()
        )
        cutoff = events["session_id"].map(trigger_time)
        keep = cutoff.isna() | (events["timestamp"] < cutoff)
        kept = events.loc[keep].copy()
        # Visitors can land directly on /cart or /checkout. Keep the landing
        # event for them, otherwise those sessions would vanish entirely.
        missing = set(events["session_id"].unique()) - set(kept["session_id"].unique())
        if missing:
            landing = (
                events.loc[events["session_id"].isin(missing)]
                .groupby("session_id", observed=True, sort=False)
                .head(1)
            )
            kept = pd.concat([kept, landing], ignore_index=True)
        events = kept

    events["funnel_stage"] = events["page_type"].map(FUNNEL_STAGE).fillna(1).astype(int)

    sizes = events.groupby("session_id", observed=True).size().rename("n_pageviews")
    base = events.groupby("session_id", observed=True).agg(
        user_id=("user_id", "first"),
        start_time=("timestamp", "min"),
        end_time=("timestamp", "max"),
        unique_pages=("url", "nunique"),
        traffic_source=("traffic_source", "first"),
        device_type=("device_type", "first"),
        browser=("browser", "first"),
        os=("os", "first"),
        country=("country", "first"),
        campaign=("campaign", "first"),
    )
    base = base.join(sizes)
    base["duration_min"] = (
        (base["end_time"] - base["start_time"]).dt.total_seconds() / 60.0
    ).clip(lower=0)

    # Page-category counts. Reindex guarantees every expected column exists.
    counts = pd.crosstab(events["session_id"], events["page_type"])
    counts = counts.reindex(columns=list(PAGE_TYPES), fill_value=0)
    counts.columns = [f"{c}_views" for c in counts.columns]
    counts = counts.rename(columns=PAGE_COUNT_MAP)
    base = base.join(counts)

    # Entry and pre-purchase exit pages.
    first_page = events.groupby("session_id", observed=True)["page_type"].first().rename("entry_page")
    non_purchase = events.loc[~events["is_purchase"]]
    exit_page = (
        non_purchase.groupby("session_id", observed=True)["page_type"].last().rename("exit_page")
        if not non_purchase.empty
        else pd.Series(dtype=object, name="exit_page")
    )
    base = base.join(first_page).join(exit_page)
    base["exit_page"] = base["exit_page"].fillna(base["entry_page"]).fillna("home")

    # Funnel progress excludes the terminal purchase event.
    funnel = (
        events.loc[~events["is_purchase"]]
        .groupby("session_id", observed=True)["funnel_stage"]
        .max()
        .rename("max_funnel_stage")
    )
    base = base.join(funnel)
    base["max_funnel_stage"] = base["max_funnel_stage"].fillna(0).astype(int).clip(0, 5)

    base = base.join(target)
    base[TARGET_COLUMN] = base[TARGET_COLUMN].astype(bool).astype(int)
    base[REVENUE_COLUMN] = base[REVENUE_COLUMN].fillna(0.0).astype(float)

    base["bounce"] = (base["n_pageviews"] <= 1).astype(int)
    base["reached_cart"] = (base["max_funnel_stage"] >= 4).astype(int)
    base["reached_checkout"] = (base["max_funnel_stage"] >= 5).astype(int)
    base["pages_per_min"] = (
        base["n_pageviews"] / base["duration_min"].clip(lower=0.05)
    ).clip(upper=60)
    base["is_weekend"] = base["start_time"].dt.dayofweek.ge(5).astype(int)
    base["hour"] = base["start_time"].dt.hour
    base["day_of_week"] = base["start_time"].dt.dayofweek
    base["month"] = base["start_time"].dt.month
    base["is_new_visitor"] = 0  # corrected below once customer history is known

    # Keep the eight most common countries; group the long tail.
    top_countries = (
        base["country"].fillna("Unknown").value_counts().head(8).index.tolist()
    )
    base["country"] = np.where(
        base["country"].isin(top_countries), base["country"], "Other"
    )
    base["campaign"] = base["campaign"].fillna("none").astype(str)
    for col in [
        "traffic_source",
        "device_type",
        "browser",
        "os",
        "country",
        "campaign",
        "entry_page",
        "exit_page",
    ]:
        base[col] = base[col].fillna("Unknown").astype(str)

    base = base.reset_index()
    base = _add_customer_history(base)
    cols = [
        "session_id",
        "user_id",
        "start_time",
        "end_time",
        "n_pageviews",
        "unique_pages",
        "duration_min",
        "pages_per_min",
        "bounce",
        *list(PAGE_COUNT_MAP.values()),
        "max_funnel_stage",
        "reached_cart",
        "reached_checkout",
        "entry_page",
        "exit_page",
        "traffic_source",
        "device_type",
        "browser",
        "os",
        "country",
        "campaign",
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "recency_days",
        "past_sessions",
        "past_conversions",
        "past_avg_pages",
        "past_avg_duration",
        "conversion_history",
        "session_index",
        "days_since_start",
        "visitor_type",
        "is_new_visitor",
        TARGET_COLUMN,
        REVENUE_COLUMN,
    ]
    # Some page types may not exist in a tiny sample; make sure every expected
    # count column exists before selecting.
    for col in PAGE_COUNT_MAP.values():
        if col not in base:
            base[col] = 0
    return base[cols].sort_values("start_time").reset_index(drop=True)


def _add_customer_history(sessions: pd.DataFrame) -> pd.DataFrame:
    """Add causal, per-customer history features."""
    sessions = sessions.sort_values(["user_id", "start_time"], kind="mergesort").copy()
    grouped = sessions.groupby("user_id", sort=False, observed=True)

    sessions["past_sessions"] = grouped.cumcount().astype(int)
    sessions["session_index"] = sessions["past_sessions"] + 1

    # cumsum includes the current session, so subtract it to keep history causal.
    sessions["past_conversions"] = (
        grouped[TARGET_COLUMN].cumsum() - sessions[TARGET_COLUMN]
    ).astype(int)
    revenue_cumsum = grouped[REVENUE_COLUMN].cumsum() - sessions[REVENUE_COLUMN]
    n_pages_cumsum = grouped["n_pageviews"].cumsum() - sessions["n_pageviews"]
    duration_cumsum = grouped["duration_min"].cumsum() - sessions["duration_min"]

    prior = sessions["past_sessions"].replace(0, np.nan)
    sessions["past_avg_pages"] = (n_pages_cumsum / prior).fillna(0.0)
    sessions["past_avg_duration"] = (duration_cumsum / prior).fillna(0.0)
    sessions["conversion_history"] = (sessions["past_conversions"] / prior).fillna(0.0)

    previous_time = grouped["start_time"].shift(1)
    sessions["recency_days"] = (
        (sessions["start_time"] - previous_time).dt.total_seconds() / 86_400.0
    ).fillna(365.0)
    sessions["recency_days"] = sessions["recency_days"].clip(lower=0, upper=365)

    sessions["visitor_type"] = np.where(
        sessions["past_sessions"] > 0, "Returning", "New"
    )
    sessions["is_new_visitor"] = (sessions["past_sessions"] == 0).astype(int)

    first_time = sessions["start_time"].min()
    sessions["days_since_start"] = (
        (sessions["start_time"] - first_time).dt.total_seconds() / 86_400.0
    ).astype(float)
    # Keep the revenue cumsum to make the customer table easy to build later.
    sessions["_past_revenue"] = revenue_cumsum.fillna(0.0)
    return sessions


def build_customer_table(sessions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sessions into an RFM-style customer table."""
    if sessions.empty:
        return pd.DataFrame()
    sessions = sessions.copy()
    reference = sessions["start_time"].max() + pd.Timedelta(days=1)
    grouped = sessions.groupby("user_id", observed=True)

    customers = grouped.agg(
        first_seen=("start_time", "min"),
        last_seen=("start_time", "max"),
        frequency=("session_id", "nunique"),
        monetary=("revenue", "sum"),
        conversions=("converted", "sum"),
        total_pageviews=("n_pageviews", "sum"),
        avg_pages=("n_pageviews", "mean"),
        avg_duration=("duration_min", "mean"),
        traffic_source=("traffic_source", lambda s: s.mode().iat[0] if not s.mode().empty else "Unknown"),
        device_type=("device_type", lambda s: s.mode().iat[0] if not s.mode().empty else "Unknown"),
        country=("country", lambda s: s.mode().iat[0] if not s.mode().empty else "Unknown"),
    ).reset_index()
    customers["recency"] = (reference - customers["last_seen"]).dt.days.clip(lower=0)
    customers["conversion_rate"] = customers["conversions"] / customers["frequency"].clip(lower=1)
    customers["avg_order_value"] = customers["monetary"] / customers["conversions"].replace(0, np.nan)
    customers["avg_order_value"] = customers["avg_order_value"].fillna(0.0)
    return customers


# ---------------------------------------------------------------------------
# UCI Online Shoppers Purchasing Intention adapter
# ---------------------------------------------------------------------------

UCI_RENAME = {
    "Administrative": "administrative",
    "Administrative_Duration": "administrative_duration",
    "Informational": "informational",
    "Informational_Duration": "informational_duration",
    "ProductRelated": "product_related",
    "ProductRelated_Duration": "product_related_duration",
    "BounceRates": "bounce_rates",
    "ExitRates": "exit_rates",
    "PageValues": "page_values",
    "SpecialDay": "special_day",
    "Month": "month",
    "OperatingSystems": "operating_systems",
    "Browser": "browser",
    "Region": "region",
    "TrafficType": "traffic_type",
    "VisitorType": "visitor_type",
    "Weekend": "weekend",
    "Revenue": TARGET_COLUMN,
}


def load_uci_sessions(csv_path: Path | None = None) -> pd.DataFrame:
    """Load the UCI dataset into the canonical session table.

    The UCI data is already session-level, so there is no event log, customer
    id or timestamp. Columns that do not exist in the source are filled with
    sensible placeholders and documented in the dashboard.
    """
    csv_path = csv_path or (UCI_RAW_DIR / UCI_CSV_NAME)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"UCI file not found at {csv_path}. Run `python -m webmining.pipeline "
            "--download-uci` or let the pipeline download it."
        )
    df = pd.read_csv(csv_path).rename(columns=UCI_RENAME)
    df.columns = [c.lower() for c in df.columns]

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    df[REVENUE_COLUMN] = np.nan
    df["weekend"] = np.where(df["weekend"].astype(bool), "Yes", "No")
    df["visitor_type"] = (
        df["visitor_type"]
        .astype(str)
        .str.replace("_", " ", regex=False)
        .replace({"Returning Visitor": "Returning", "New Visitor": "New"})
    )
    df["month"] = df["month"].astype(str)
    for col in ["operating_systems", "browser", "region", "traffic_type"]:
        df[col] = "Code " + df[col].astype(int).astype(str)

    df["n_pageviews"] = (
        df["administrative"] + df["informational"] + df["product_related"]
    ).astype(int)
    df["duration_min"] = (
        df["administrative_duration"]
        + df["informational_duration"]
        + df["product_related_duration"]
    ) / 60.0
    df["pages_per_min"] = (
        df["n_pageviews"] / df["duration_min"].clip(lower=0.05)
    ).clip(upper=60)
    df["session_id"] = [f"uci-{i:06d}" for i in range(len(df))]
    df["user_id"] = pd.NA
    df["start_time"] = pd.NaT
    df["end_time"] = pd.NaT
    df["bounce"] = (df["n_pageviews"] <= 1).astype(int)
    df["unique_pages"] = df["n_pageviews"]
    df["recency_days"] = np.nan
    df["past_sessions"] = np.nan
    df["past_conversions"] = np.nan
    df["past_avg_pages"] = np.nan
    df["past_avg_duration"] = np.nan
    df["conversion_history"] = np.nan
    df["session_index"] = 1
    df["days_since_start"] = np.nan
    df["traffic_source"] = df["traffic_type"]
    df["device_type"] = "Unknown"
    df["browser"] = df["browser"]
    df["os"] = df["operating_systems"]
    df["country"] = df["region"]
    df["campaign"] = "none"
    df["entry_page"] = "Unknown"
    df["exit_page"] = "Unknown"
    df["is_new_visitor"] = (df["visitor_type"] == "New").astype(int)
    df["is_weekend"] = (df["weekend"] == "Yes").astype(int)

    # A stable column order shared with the synthetic table where possible.
    front = [
        "session_id",
        "user_id",
        "start_time",
        "end_time",
        "n_pageviews",
        "unique_pages",
        "duration_min",
        "pages_per_min",
        "bounce",
        TARGET_COLUMN,
        REVENUE_COLUMN,
    ]
    rest = [c for c in df.columns if c not in front]
    return df[front + rest]


def load_processed_sessions(dataset: str, root: Path | None = None) -> pd.DataFrame:
    """Read a processed session table from disk (CSV, or parquet if present)."""
    from .config import PROCESSED_DIR

    base = (root or PROCESSED_DIR) / dataset
    parquet = base / "sessions.parquet"
    if parquet.exists():
        return pd.read_parquet(parquet)
    csv_path = base / "sessions.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path, parse_dates=["start_time", "end_time"])
    raise FileNotFoundError(
        f"Processed data for {dataset!r} not found under {base}. "
        "Run `python -m webmining.pipeline --dataset all` first."
    )
