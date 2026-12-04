"""Tests for association rules, path mining and the Markov chain."""

from __future__ import annotations

import numpy as np
import pandas as pd

from webmining.mining import (
    MarkovChain,
    apriori,
    association_rules,
    frequent_navigation_paths,
)


def test_apriori_finds_expected_itemsets() -> None:
    baskets = [
        {"home", "search", "product"},
        {"home", "product"},
        {"home", "search"},
        {"home", "search", "product"},
        {"search", "product"},
    ]

    frequent = apriori(baskets, min_support=0.4, max_len=3)

    assert frequent[frozenset({"home"})] == 4
    assert frequent[frozenset({"search"})] == 4
    assert frequent[frozenset({"product"})] == 4
    assert frequent[frozenset({"home", "search"})] == 3
    assert frequent[frozenset({"home", "search", "product"})] == 2


def test_association_rule_confidence_and_lift() -> None:
    baskets = [{"a", "b"}] * 4 + [{"a"}] + [{"c"}]
    frequent = apriori(baskets, min_support=0.3, max_len=2)
    rules = association_rules(
        frequent, len(baskets), min_confidence=0.5, min_lift=1.0
    )

    by_pair = {(tuple(rule["antecedent"]), rule["consequent"]): rule for rule in rules}
    forward = by_pair[(("a",), "b")]
    backward = by_pair[(("b",), "a")]
    assert forward["confidence"] == round(4 / 5, 4)
    assert backward["confidence"] == 1.0
    assert forward["support"] == round(4 / 6, 5)
    assert forward["lift"] == round((4 / 5) / (4 / 6), 3)
    assert backward["lift"] == round(1.0 / (5 / 6), 3)
    assert forward["count"] == 4


def _path_events() -> tuple[pd.DataFrame, pd.Series]:
    rows = []
    converted = {}
    for i in range(14):
        session = f"s{i:02d}"
        converted[session] = i < 12
        path = ["home", "product", "cart"] if i < 12 else ["home"]
        for j, page in enumerate(path):
            rows.append(
                {
                    "session_id": session,
                    "timestamp": pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=i * 10 + j),
                    "event_id": f"{session}-{j}",
                    "page_type": page,
                }
            )
    events = pd.DataFrame(rows)
    return events, pd.Series(converted)


def test_frequent_navigation_paths_measure_lift() -> None:
    events, converted = _path_events()

    paths = frequent_navigation_paths(events, converted=converted, min_support=0.5, max_len=3)
    by_label = {row["label"]: row for row in paths}

    assert "Home -> Product" in by_label
    assert "Home -> Product -> Cart" in by_label
    assert by_label["Home -> Product -> Cart"]["count"] == 12
    assert by_label["Home -> Product -> Cart"]["conversion_rate"] == 1.0
    assert by_label["Home -> Product -> Cart"]["lift_vs_overall"] > 1.0


def test_markov_chain_predicts_and_scores() -> None:
    events = pd.DataFrame(
        [
            {"session_id": f"s{i}", "timestamp": pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=i * 5 + j),
             "event_id": f"s{i}-{j}", "page_type": page}
            for i in range(20)
            for j, page in enumerate(["home", "product", "cart"])
        ]
    )
    chain = MarkovChain(alpha=0.1).fit(events)

    assert chain.top_k("home", k=1)[0][0] == "product"
    assert chain.top_k("product", k=1)[0][0] == "cart"
    assert np.isclose(sum(chain.next_distribution("home").values()), 1.0)

    evaluation = chain.evaluate(events)
    assert evaluation["n"] == 20
    assert evaluation["top1"] == 1.0
