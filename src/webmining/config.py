"""Project-wide configuration: paths, page taxonomy and modelling constants.

Keeping this in one module means the synthetic generator, the cleaning
pipeline, the models and the dashboard all agree about where artifacts live
and what a page type means.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

SYNTHETIC_RAW_DIR = RAW_DIR / "synthetic"
UCI_RAW_DIR = RAW_DIR / "uci"

UCI_URL = (
    "https://archive.ics.uci.edu/static/public/468/"
    "online+shoppers+purchasing+intention+dataset.zip"
)
UCI_CSV_NAME = "online_shoppers_intention.csv"

DATASETS = ("synthetic", "uci")
DATASET_LABELS = {
    "synthetic": "Synthetic clickstream",
    "uci": "UCI online shoppers",
}

SEED = 42

# A session ends after 30 minutes of inactivity. This is the de-facto
# industry convention and mirrors the timeout used by Google Analytics.
SESSION_TIMEOUT_MINUTES = 30

# Store paths relative to the project so the bundle works on any machine.
INTERNAL_DOMAINS = ("shop.example.com", "www.shop.example.com")

# ---------------------------------------------------------------------------
# Page taxonomy
# ---------------------------------------------------------------------------

# Order matters: it is also the funnel order used for features and charts.
PAGE_TYPES = (
    "home",
    "search",
    "category",
    "product",
    "wishlist",
    "content",
    "account",
    "support",
    "cart",
    "checkout",
    "purchase",
    "other",
)

PAGE_TYPE_LABELS = {
    "home": "Home",
    "search": "Search",
    "category": "Category",
    "product": "Product",
    "wishlist": "Wishlist",
    "content": "Content",
    "account": "Account",
    "support": "Support",
    "cart": "Cart",
    "checkout": "Checkout",
    "purchase": "Purchase",
    "other": "Other",
}

# How far a page sits in the purchase funnel. Purchase is the terminal state
# and is deliberately excluded from the feature matrix (it is the target).
FUNNEL_STAGE = {
    "home": 0,
    "content": 1,
    "search": 1,
    "category": 2,
    "product": 3,
    "wishlist": 3,
    "account": 3,
    "support": 3,
    "cart": 4,
    "checkout": 5,
    "purchase": 6,
    "other": 1,
}

CATEGORIES = ("electronics", "fashion", "home", "beauty", "sports", "books")
CATEGORY_LABELS = {c: c.replace("_", " ").title() for c in CATEGORIES}

TRAFFIC_SOURCES = (
    "Organic Search",
    "Direct",
    "Paid Search",
    "Social",
    "Email",
    "Referral",
    "Display",
)

TRAFFIC_SOURCE_WEIGHTS = {
    "Organic Search": 0.32,
    "Direct": 0.22,
    "Paid Search": 0.15,
    "Social": 0.12,
    "Email": 0.09,
    "Referral": 0.06,
    "Display": 0.04,
}

DEVICES = ("Mobile", "Desktop", "Tablet")
DEVICE_WEIGHTS = {"Mobile": 0.56, "Desktop": 0.37, "Tablet": 0.07}

COUNTRIES = (
    "United States",
    "United Kingdom",
    "India",
    "Germany",
    "Canada",
    "Australia",
    "France",
    "Brazil",
    "Other",
)
COUNTRY_WEIGHTS = {
    "United States": 0.31,
    "United Kingdom": 0.12,
    "India": 0.14,
    "Germany": 0.08,
    "Canada": 0.07,
    "Australia": 0.05,
    "France": 0.04,
    "Brazil": 0.04,
    "Other": 0.15,
}

BROWSERS = ("Chrome", "Safari", "Edge", "Firefox", "Samsung Internet")
BROWSER_WEIGHTS = {
    "Chrome": 0.52,
    "Safari": 0.22,
    "Edge": 0.11,
    "Firefox": 0.09,
    "Samsung Internet": 0.06,
}

# Traffic source -> campaign naming. Organic/direct traffic has no campaign.
CAMPAIGNS = {
    "Paid Search": ("brand_search", "generic_search", "shopping_feed"),
    "Social": ("spring_sale", "retargeting", "creator_collab"),
    "Email": ("newsletter", "winback", "cart_reminder"),
    "Display": ("programmatic", "lookalike", "seasonal"),
    "Referral": ("affiliate", "partner_blog"),
    "Organic Search": ("none",),
    "Direct": ("none",),
}

# ---------------------------------------------------------------------------
# Modelling
# ---------------------------------------------------------------------------

TARGET_COLUMN = "converted"
REVENUE_COLUMN = "revenue"

SYNTHETIC_NUMERIC_FEATURES = [
    # Behaviour observed *before* the first add-to-cart. Cart and checkout
    # completion are deliberately excluded: the model must score a visitor
    # while they are still browsing.
    "n_pageviews",
    "unique_pages",
    "duration_min",
    "pages_per_min",
    "bounce",
    "product_views",
    "category_views",
    "search_count",
    "wishlist_adds",
    "content_views",
    "support_views",
    "account_views",
    "max_funnel_stage",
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
]

SYNTHETIC_CATEGORICAL_FEATURES = [
    "traffic_source",
    "device_type",
    "browser",
    "os",
    "country",
    "campaign",
    "entry_page",
    "exit_page",
    "visitor_type",
]

UCI_NUMERIC_FEATURES = [
    "administrative",
    "administrative_duration",
    "informational",
    "informational_duration",
    "product_related",
    "product_related_duration",
    "bounce_rates",
    "exit_rates",
    "page_values",
    "special_day",
    "n_pageviews",
    "duration_min",
    "pages_per_min",
]

UCI_CATEGORICAL_FEATURES = [
    "month",
    "operating_systems",
    "browser",
    "region",
    "traffic_type",
    "visitor_type",
    "weekend",
]

FEATURE_SPECS = {
    "synthetic": {
        "numeric": SYNTHETIC_NUMERIC_FEATURES,
        "categorical": SYNTHETIC_CATEGORICAL_FEATURES,
    },
    "uci": {
        "numeric": UCI_NUMERIC_FEATURES,
        "categorical": UCI_CATEGORICAL_FEATURES,
    },
}


def feature_spec(dataset: str) -> tuple[list[str], list[str]]:
    """Return ``(numeric_features, categorical_features)`` for a dataset."""
    if dataset not in FEATURE_SPECS:
        raise ValueError(f"Unknown dataset {dataset!r}. Choose from {DATASETS}.")
    spec = FEATURE_SPECS[dataset]
    return list(spec["numeric"]), list(spec["categorical"])


def dataset_dir(dataset: str, root: Path = PROCESSED_DIR) -> Path:
    """Directory holding processed data for ``dataset``."""
    return root / dataset


def artifact_dir(dataset: str) -> Path:
    """Directory holding models and metrics for ``dataset``."""
    return ARTIFACT_DIR / dataset
