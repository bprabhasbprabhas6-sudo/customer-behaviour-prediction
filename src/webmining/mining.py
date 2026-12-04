"""Web usage mining: associations, navigational sequences, Markov chains,
session clustering and customer segmentation.

Everything here is descriptive. Predictive modelling lives in
``webmining.modeling``.
"""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from math import ceil
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import PAGE_TYPE_LABELS, PAGE_TYPES, SEED, TARGET_COLUMN

# ---------------------------------------------------------------------------
# Apriori association rules
# ---------------------------------------------------------------------------


def apriori(
    transactions: Sequence[set[str]],
    min_support: float = 0.01,
    max_len: int = 3,
) -> dict[frozenset[str], int]:
    """Mine frequent itemsets with a compact Apriori implementation.

    ``transactions`` is a sequence of baskets (one set of page types per
    session). Returns a mapping ``itemset -> absolute support count``.
    """
    n = len(transactions)
    if n == 0:
        return {}
    min_count = max(1, ceil(min_support * n))

    counts: Counter[frozenset[str]] = Counter()
    for basket in transactions:
        for item in basket:
            counts[frozenset((item,))] += 1
    frequent = {itemset: count for itemset, count in counts.items() if count >= min_count}
    all_frequent = dict(frequent)

    k = 2
    while frequent and k <= max_len:
        previous = sorted(frequent, key=lambda s: tuple(sorted(s)))
        candidates: set[frozenset[str]] = set()
        for left, right in itertools.combinations(previous, 2):
            union = left | right
            if len(union) != k:
                continue
            # Apriori pruning: every (k-1)-subset must be frequent.
            if all(frozenset(sub) in frequent for sub in itertools.combinations(union, k - 1)):
                candidates.add(union)
        if not candidates:
            break

        candidate_counts: Counter[frozenset[str]] = Counter()
        for basket in transactions:
            for candidate in candidates:
                if candidate <= basket:
                    candidate_counts[candidate] += 1
        frequent = {
            itemset: count for itemset, count in candidate_counts.items() if count >= min_count
        }
        all_frequent.update(frequent)
        k += 1
    return all_frequent


def association_rules(
    frequent_itemsets: dict[frozenset[str], int],
    n_transactions: int,
    min_confidence: float = 0.25,
    min_lift: float = 1.0,
    max_rules: int = 80,
) -> list[dict[str, object]]:
    """Turn frequent itemsets into single-consequent association rules."""
    if n_transactions <= 0 or not frequent_itemsets:
        return []

    support = {itemset: count / n_transactions for itemset, count in frequent_itemsets.items()}
    rules: list[dict[str, object]] = []
    for itemset, count in frequent_itemsets.items():
        if len(itemset) < 2:
            continue
        for consequent in itemset:
            antecedent = frozenset(itemset - {consequent})
            if antecedent not in frequent_itemsets:
                continue
            support_a = support[antecedent]
            support_b = support[frozenset((consequent,))]
            confidence = count / frequent_itemsets[antecedent]
            if confidence < min_confidence:
                continue
            lift = confidence / support_b if support_b else float("inf")
            if lift < min_lift or not np.isfinite(lift):
                continue
            leverage = support[itemset] - support_a * support_b
            conviction = (
                (1 - support_b) / (1 - confidence) if confidence < 1 else float("inf")
            )
            rules.append(
                {
                    "antecedent": sorted(antecedent),
                    "consequent": consequent,
                    "support": round(support[itemset], 5),
                    "confidence": round(confidence, 4),
                    "lift": round(float(lift), 3),
                    "leverage": round(float(leverage), 5),
                    "conviction": round(float(conviction), 3)
                    if np.isfinite(conviction)
                    else None,
                    "count": int(count),
                }
            )
    rules.sort(key=lambda r: (-float(r["lift"]), -float(r["confidence"]), -int(r["count"])))
    return rules[:max_rules]


def mine_page_associations(
    events: pd.DataFrame,
    min_support: float = 0.005,
    min_confidence: float = 0.30,
    max_rules: int = 60,
) -> dict[str, object]:
    """Mine page-type baskets from session click paths."""
    sequences = _session_sequences(events)
    baskets = [frozenset(seq) for seq in sequences if len(seq) >= 2]
    frequent = apriori(baskets, min_support=min_support, max_len=3)
    rules = association_rules(frequent, len(baskets), min_confidence=min_confidence, max_rules=max_rules)

    itemset_rows = []
    for itemset, count in sorted(frequent.items(), key=lambda kv: -kv[1])[:25]:
        itemset_rows.append(
            {
                "itemset": sorted(itemset),
                "support": round(count / max(len(baskets), 1), 5),
                "count": int(count),
            }
        )
    return {
        "n_transactions": len(baskets),
        "n_items": len({item for basket in baskets for item in basket}),
        "frequent_itemsets": itemset_rows,
        "rules": rules,
    }


# ---------------------------------------------------------------------------
# Frequent navigation paths
# ---------------------------------------------------------------------------


def _session_sequences(events: pd.DataFrame) -> list[list[str]]:
    if events.empty:
        return []
    ordered = events.sort_values(["session_id", "timestamp", "event_id"], kind="mergesort")
    return ordered.groupby("session_id", observed=True)["page_type"].apply(list).tolist()


def frequent_navigation_paths(
    events: pd.DataFrame,
    converted: pd.Series | None = None,
    min_support: float = 0.01,
    max_len: int = 4,
    top_n: int = 25,
) -> list[dict[str, object]]:
    """Count frequent page n-grams and measure their conversion rate.

    ``converted`` must be indexed by session id. N-grams are counted once per
    session so a surprisingly long visit cannot dominate the ranking.
    """
    if events.empty:
        return []
    ordered = events.sort_values(["session_id", "timestamp", "event_id"], kind="mergesort")
    grouped = ordered.groupby("session_id", observed=True)["page_type"].apply(list)
    sequences = grouped.tolist()
    session_ids = grouped.index.tolist()
    per_session_converted = converted.to_dict() if converted is not None else {}
    n_sessions = len(sequences)
    counts: Counter[tuple[str, ...]] = Counter()
    converted_counts: Counter[tuple[str, ...]] = Counter()

    for seq, session_id in zip(sequences, session_ids, strict=True):
        seen: set[tuple[str, ...]] = set()
        for size in range(2, max_len + 1):
            for start in range(0, len(seq) - size + 1):
                gram = tuple(seq[start : start + size])
                if gram not in seen:
                    seen.add(gram)
                    counts[gram] += 1
                    if bool(per_session_converted.get(session_id, 0)):
                        converted_counts[gram] += 1

    overall_rate = (
        float(np.mean(list(per_session_converted.values())))
        if per_session_converted
        else 0.0
    )
    min_count = max(10, int(min_support * n_sessions))
    rows = []
    for gram, count in counts.most_common():
        if count < min_count:
            continue
        rate = converted_counts[gram] / count
        rows.append(
            {
                "path": gram,
                "label": " -> ".join(PAGE_TYPE_LABELS.get(p, p) for p in gram),
                "count": int(count),
                "support": round(count / n_sessions, 4),
                "conversion_rate": round(rate, 4),
                "lift_vs_overall": round(rate / overall_rate, 3) if overall_rate else 0.0,
            }
        )
    rows.sort(key=lambda r: (-int(r["count"]), -float(r["conversion_rate"])))
    return rows[:top_n]


# ---------------------------------------------------------------------------
# Markov chain next-page model
# ---------------------------------------------------------------------------


class MarkovChain:
    """First-order Markov chain over page types with Laplace smoothing."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.states: list[str] = []
        self.counts: np.ndarray | None = None
        self.probabilities: np.ndarray | None = None
        self.initial: dict[str, float] = {}

    def fit(self, events: pd.DataFrame) -> "MarkovChain":
        self.states = [p for p in PAGE_TYPES if p in set(events["page_type"])]
        index = {state: i for i, state in enumerate(self.states)}
        counts = np.zeros((len(self.states), len(self.states)), dtype=float)
        for seq in _session_sequences(events):
            for left, right in zip(seq[:-1], seq[1:]):
                if left in index and right in index:
                    counts[index[left], index[right]] += 1
        self.counts = counts
        smoothed = counts + self.alpha
        row_sums = smoothed.sum(axis=1, keepdims=True)
        self.probabilities = smoothed / np.where(row_sums == 0, 1, row_sums)
        starts = Counter(seq[0] for seq in _session_sequences(events) if seq)
        total = sum(starts.values()) or 1
        self.initial = {state: starts[state] / total for state in self.states}
        return self

    def next_distribution(self, state: str) -> dict[str, float]:
        if state not in self.states or self.probabilities is None:
            return self.initial.copy()
        idx = self.states.index(state)
        return {
            s: float(self.probabilities[idx, j]) for j, s in enumerate(self.states)
        }

    def top_k(self, state: str, k: int = 3) -> list[tuple[str, float]]:
        dist = self.next_distribution(state)
        return sorted(dist.items(), key=lambda kv: -kv[1])[:k]

    def overall_next(self, k: int = 5) -> list[tuple[str, float]]:
        """Most common next page across all transitions."""
        if self.counts is None or not self.states:
            return []
        totals = self.counts.sum(axis=0)
        total = totals.sum() or 1.0
        pairs = [(state, float(totals[i] / total)) for i, state in enumerate(self.states)]
        return sorted(pairs, key=lambda kv: -kv[1])[:k]

    def evaluate(self, test_events: pd.DataFrame) -> dict[str, float]:
        """Predict the last page of each test session from its preceding page."""
        if self.probabilities is None or test_events.empty:
            return {"top1": 0.0, "top3": 0.0, "n": 0, "baseline_top1": 0.0}
        sequences = _session_sequences(test_events)
        if not sequences:
            return {"top1": 0.0, "top3": 0.0, "n": 0, "baseline_top1": 0.0}
        top1 = top3 = 0
        n = 0
        last_pages = Counter(seq[-1] for seq in sequences)
        most_common_last = last_pages.most_common(1)[0][0] if last_pages else None
        baseline = 0
        for seq in sequences:
            if len(seq) < 2:
                continue
            n += 1
            history, actual = seq[-2], seq[-1]
            ranked = [p for p, _ in self.top_k(history, k=3)]
            if ranked and ranked[0] == actual:
                top1 += 1
                baseline += int(actual == most_common_last)
            if actual in ranked:
                top3 += 1
        if n == 0:
            return {"top1": 0.0, "top3": 0.0, "n": 0, "baseline_top1": 0.0}
        return {
            "top1": round(top1 / n, 4),
            "top3": round(top3 / n, 4),
            "n": n,
            "baseline_top1": round(baseline / n, 4),
        }

    def as_matrix(self) -> dict[str, object]:
        if self.probabilities is None:
            return {"labels": [], "values": []}
        return {
            "labels": self.states,
            "labels_pretty": [PAGE_TYPE_LABELS.get(s, s) for s in self.states],
            "values": np.round(self.probabilities, 4).tolist(),
            "counts": self.counts.astype(int).tolist() if self.counts is not None else [],
        }


# ---------------------------------------------------------------------------
# Session clustering
# ---------------------------------------------------------------------------

CLUSTER_FEATURES = {
    "synthetic": [
        "n_pageviews",
        "duration_min",
        "pages_per_min",
        "product_views",
        "cart_adds",
        "checkout_starts",
        "max_funnel_stage",
        "bounce",
    ],
    "uci": [
        "n_pageviews",
        "duration_min",
        "pages_per_min",
        "product_related",
        "bounce_rates",
        "exit_rates",
        "page_values",
    ],
}

LOG_CLUSTER_COLUMNS = {
    "n_pageviews",
    "duration_min",
    "pages_per_min",
    "product_views",
    "cart_adds",
    "checkout_starts",
    "product_related",
}


def cluster_sessions(
    sessions: pd.DataFrame,
    dataset: str = "synthetic",
    max_k: int = 5,
    sample_size: int = 8_000,
    seed: int = SEED,
) -> dict[str, object]:
    """Segment sessions with K-Means and profile each behavioural cluster."""
    features = [c for c in CLUSTER_FEATURES[dataset] if c in sessions.columns]
    if len(features) < 3 or len(sessions) < 50:
        return {"available": False, "reason": "Not enough behavioural features"}

    data = sessions[features].apply(pd.to_numeric, errors="coerce").fillna(0.0).copy()
    for col in features:
        if col in LOG_CLUSTER_COLUMNS:
            data[col] = np.log1p(data[col].clip(lower=0))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data)

    sample_n = min(sample_size, len(scaled))
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(scaled), size=sample_n, replace=False)
    sample = scaled[sample_idx]

    best_k = 3
    best_score = -1.0
    scores = {}
    for k in range(3, max_k + 1):
        if sample_n <= k:
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(sample)
        if len(set(labels)) < 2:
            continue
        score = float(silhouette_score(sample, labels, sample_size=min(4_000, sample_n)))
        scores[k] = round(score, 4)
        if score > best_score:
            best_score = score
            best_k = k

    final = KMeans(n_clusters=best_k, n_init=12, random_state=seed)
    labels = final.fit_predict(scaled)

    profile = sessions.copy()
    profile["_cluster"] = labels
    profile_rows = []
    overall_rate = float(sessions[TARGET_COLUMN].mean())
    for cluster_id, group in profile.groupby("_cluster", observed=True):
        row = {
            "cluster": int(cluster_id),
            "size": int(len(group)),
            "conversion_rate": round(float(group[TARGET_COLUMN].mean()), 4),
            "share": round(len(group) / len(profile), 4),
            **{
                col: round(float(group[col].mean()), 3)
                for col in features
                if col in group
            },
        }
        profile_rows.append(row)

    # Give every cluster a unique, human-readable name.
    remaining = {row["cluster"] for row in profile_rows}
    names: dict[int, str] = {}
    if profile_rows:
        best_conv = max(profile_rows, key=lambda r: (r["conversion_rate"], r["max_funnel_stage"] if "max_funnel_stage" in r else 0))
        names[best_conv["cluster"]] = "High-intent converters"
        remaining.discard(best_conv["cluster"])
    if remaining:
        cart_key = "cart_adds" if "cart_adds" in features else "page_values"
        cart_row = max(
            (r for r in profile_rows if r["cluster"] in remaining),
            key=lambda r: r.get(cart_key, 0),
            default=None,
        )
        if cart_row:
            names[cart_row["cluster"]] = "Cart / checkout abandoners"
            remaining.discard(cart_row["cluster"])
    if remaining:
        bounce_row = max(
            (r for r in profile_rows if r["cluster"] in remaining),
            key=lambda r: r.get("bounce", r.get("bounce_rates", 0)),
            default=None,
        )
        if bounce_row:
            names[bounce_row["cluster"]] = "Quick bouncers"
            remaining.discard(bounce_row["cluster"])
    if remaining:
        deep_row = max(
            (r for r in profile_rows if r["cluster"] in remaining),
            key=lambda r: r.get("n_pageviews", 0),
            default=None,
        )
        if deep_row:
            names[deep_row["cluster"]] = "Deep browsers"
            remaining.discard(deep_row["cluster"])
    for cluster_id in remaining:
        names[cluster_id] = "Casual explorers"

    for row in profile_rows:
        row["name"] = names.get(row["cluster"], f"Cluster {row['cluster']}")

    # 2D projection for the dashboard scatter plot.
    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(scaled[sample_idx])
    point_frame = pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "cluster": labels[sample_idx],
            "converted": sessions[TARGET_COLUMN].to_numpy()[sample_idx],
        }
    )
    point_frame["cluster_name"] = point_frame["cluster"].map(names)
    if len(point_frame) > 4_000:
        point_frame = point_frame.sample(4_000, random_state=seed)
    points = point_frame.round({"x": 4, "y": 4}).to_dict(orient="records")

    profile_rows.sort(key=lambda r: -r["conversion_rate"])
    return {
        "available": True,
        "k": best_k,
        "silhouette": round(float(best_score), 4),
        "silhouette_by_k": scores,
        "features": features,
        "profiles": profile_rows,
        "points": points,
        "overall_conversion": round(overall_rate, 4),
    }


# ---------------------------------------------------------------------------
# Customer RFM segmentation
# ---------------------------------------------------------------------------


def segment_customers(
    customers: pd.DataFrame,
    k: int = 5,
    seed: int = SEED,
) -> dict[str, object]:
    """K-Means segmentation of customers on recency, frequency and monetary."""
    if customers.empty or len(customers) < 50:
        return {"available": False, "reason": "Not enough customers"}

    data = customers[["recency", "frequency", "monetary"]].copy()
    data["frequency"] = np.log1p(data["frequency"])
    data["monetary"] = np.log1p(data["monetary"].clip(lower=0))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data)

    best_k = k
    best_score = -1.0
    scores = {}
    for candidate in range(3, min(k, 6) + 1):
        km = KMeans(n_clusters=candidate, n_init=10, random_state=seed)
        labels = km.fit_predict(scaled)
        score = float(silhouette_score(scaled, labels, sample_size=min(4_000, len(scaled))))
        scores[candidate] = round(score, 4)
        if score > best_score:
            best_score = score
            best_k = candidate

    final = KMeans(n_clusters=best_k, n_init=12, random_state=seed)
    customers = customers.copy()
    customers["segment_id"] = final.fit_predict(scaled)

    summary = (
        customers.groupby("segment_id", observed=True)
        .agg(
            size=("user_id", "size"),
            recency=("recency", "mean"),
            frequency=("frequency", "mean"),
            monetary=("monetary", "mean"),
            conversion_rate=("conversion_rate", "mean"),
            revenue=("monetary", "sum"),
        )
        .reset_index()
    )

    # Name segments from their RFM profile. Monetary value is the strongest
    # signal in e-commerce, so the highest-spend cluster earns the top label.
    summary = summary.sort_values("monetary", ascending=False).reset_index(drop=True)
    remaining = set(summary["segment_id"])
    name_map: dict[int, str] = {}
    if len(summary):
        top = summary.iloc[0]
        name_map[int(top["segment_id"])] = "Champions"
        remaining.discard(int(top["segment_id"]))
    if remaining:
        loyal = summary[summary["segment_id"].isin(remaining)].sort_values(
            "frequency", ascending=False
        ).iloc[0]
        name_map[int(loyal["segment_id"])] = "Loyal visitors"
        remaining.discard(int(loyal["segment_id"]))
    if remaining:
        recent = summary[summary["segment_id"].isin(remaining)].sort_values("recency").iloc[0]
        name_map[int(recent["segment_id"])] = "Recent browsers"
        remaining.discard(int(recent["segment_id"]))
    if remaining:
        slipping = summary[summary["segment_id"].isin(remaining)].sort_values(
            "recency", ascending=False
        ).iloc[0]
        name_map[int(slipping["segment_id"])] = "Slipping away"
        remaining.discard(int(slipping["segment_id"]))
    for segment_id in remaining:
        name_map[int(segment_id)] = "Hibernating"

    customers["segment"] = customers["segment_id"].map(name_map)
    summary["name"] = summary["segment_id"].map(name_map)

    total_revenue = float(customers["monetary"].sum()) or 1.0
    profiles = []
    for row in summary.itertuples(index=False):
        profiles.append(
            {
                "segment": row.name,
                "size": int(row.size),
                "share": round(row.size / len(customers), 4),
                "recency": round(float(row.recency), 1),
                "frequency": round(float(row.frequency), 2),
                "monetary": round(float(row.monetary), 2),
                "conversion_rate": round(float(row.conversion_rate), 4),
                "revenue_share": round(float(row.revenue) / total_revenue, 4),
            }
        )

    scatter_cols = ["recency", "frequency", "monetary", "conversion_rate", "segment"]
    scatter = customers[scatter_cols].copy()
    scatter["monetary"] = scatter["monetary"].round(2)
    if len(scatter) > 4_000:
        scatter = scatter.sample(4_000, random_state=seed)
    return {
        "available": True,
        "k": best_k,
        "silhouette": round(float(best_score), 4),
        "silhouette_by_k": scores,
        "profiles": profiles,
        "points": scatter.round({"recency": 1, "frequency": 2, "monetary": 2, "conversion_rate": 4}).to_dict(orient="records"),
        "total_customers": int(len(customers)),
        "total_revenue": round(total_revenue, 2),
    }


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def build_mining_report(
    sessions: pd.DataFrame,
    events: pd.DataFrame | None,
    train_events: pd.DataFrame | None,
    test_events: pd.DataFrame | None,
    dataset: str = "synthetic",
    seed: int = SEED,
) -> dict[str, object]:
    """Run every mining technique that the dataset supports."""
    report: dict[str, object] = {
        "dataset": dataset,
        "page_mining_available": events is not None and not events.empty,
    }
    converted = sessions.set_index("session_id")[TARGET_COLUMN]

    if events is not None and not events.empty:
        report["associations"] = mine_page_associations(events)
        report["frequent_paths"] = frequent_navigation_paths(events, converted=converted)

        chain = MarkovChain().fit(train_events if train_events is not None else events)
        report["markov"] = chain.as_matrix()
        if test_events is not None and not test_events.empty:
            evaluation = chain.evaluate(test_events)
            evaluation["most_common_next"] = [
                {"page": page, "probability": round(prob, 4)}
                for page, prob in chain.overall_next(k=5)
            ]
            report["markov_evaluation"] = evaluation
        else:
            report["markov_evaluation"] = {"top1": 0.0, "top3": 0.0, "n": 0}

        # Funnel from the maximum stage reached by each session.
        stage_counts = []
        for stage in range(0, 6):
            stage_counts.append(
                int((sessions["max_funnel_stage"] >= stage).sum())
            )
    else:
        report["associations"] = {"n_transactions": 0, "n_items": 0, "frequent_itemsets": [], "rules": []}
        report["frequent_paths"] = []
        report["markov"] = {"labels": [], "values": []}
        report["markov_evaluation"] = {"top1": 0.0, "top3": 0.0, "n": 0}
        stage_counts = []

    report["funnel"] = [
        {"stage": label, "sessions": count}
        for label, count in zip(
            ["Landed", "Browsed", "Viewed category", "Viewed product", "Added to cart", "Started checkout"],
            stage_counts,
            strict=False,
        )
    ]

    clusters = cluster_sessions(sessions, dataset=dataset, seed=seed)
    report["clusters"] = clusters

    if dataset == "synthetic":
        from .features import build_customer_table

        customers = build_customer_table(sessions)
        report["customers"] = segment_customers(customers, seed=seed)
        report["metrics_summary"] = {
            "n_sessions": int(len(sessions)),
            "n_users": int(customers.shape[0]),
            "conversion_rate": round(float(sessions[TARGET_COLUMN].mean()), 4),
            "revenue": round(float(sessions["revenue"].sum()), 2),
            "avg_pages": round(float(sessions["n_pageviews"].mean()), 2),
            "avg_duration_min": round(float(sessions["duration_min"].mean()), 2),
            "bounce_rate": round(float(sessions["bounce"].mean()), 4),
        }
    else:
        report["customers"] = {"available": False, "reason": "UCI data has no customer identifier"}
        report["metrics_summary"] = {
            "n_sessions": int(len(sessions)),
            "n_users": None,
            "conversion_rate": round(float(sessions[TARGET_COLUMN].mean()), 4),
            "revenue": None,
            "avg_pages": round(float(sessions["n_pageviews"].mean()), 2),
            "avg_duration_min": round(float(sessions["duration_min"].mean()), 2),
            "bounce_rate": round(float(sessions["bounce"].mean()), 4),
        }

    return _to_json_safe(report)


def _to_json_safe(value: object) -> object:
    """Recursively convert numpy/pandas scalars to plain Python values."""
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if value is pd.NA:
        return None
    return value
