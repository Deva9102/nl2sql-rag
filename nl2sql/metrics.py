"""Scoring helpers for text-to-SQL evaluation."""
from __future__ import annotations

import re
from collections import Counter
from typing import Sequence


def normalize_sql(sql: str) -> str:
    """Lowercase and normalize spacing so trivially different strings compare equal."""
    sql = sql.strip().rstrip(";").lower()
    sql = re.sub(r"\s*(<=|>=|!=|<>|=|<|>|,|\(|\))\s*", r" \1 ", sql)
    sql = re.sub(r"\s+", " ", sql).strip()
    return sql.replace('"', "'")


def has_order_by(sql: str) -> bool:
    return re.search(r"\border\s+by\b", sql, re.IGNORECASE) is not None


def is_join_query(sql: str) -> bool:
    return re.search(r"\bjoin\b", sql, re.IGNORECASE) is not None


def results_match(pred_rows: Sequence[tuple], gold_rows: Sequence[tuple], ordered: bool) -> bool:
    """Execution match: same rows, in the same order only when the gold query sorts."""
    pred = [tuple(r) for r in pred_rows]
    gold = [tuple(r) for r in gold_rows]
    if ordered:
        return pred == gold
    return Counter(map(repr, pred)) == Counter(map(repr, gold))


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q / 100 * (len(ordered) - 1))))
    return ordered[idx]
