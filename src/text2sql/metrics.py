"""Execution accuracy: a prediction is right when it returns the same rows as the reference."""

from __future__ import annotations

import math
from dataclasses import dataclass

from text2sql.sqlexec import execute, results_match


@dataclass
class Score:
    valid: bool
    correct: bool
    error: str | None = None


def score_prediction(context: str, reference_sql: str, predicted_sql: str, ordered: bool) -> Score:
    if not predicted_sql.strip():
        return Score(valid=False, correct=False, error="empty")
    pred = execute(context, predicted_sql)
    if not pred.ok:
        return Score(valid=False, correct=False, error=pred.error)
    ref = execute(context, reference_sql)
    if not ref.ok:
        raise RuntimeError(f"reference query failed, data filter is broken: {ref.error}")
    return Score(valid=True, correct=results_match(ref.rows, pred.rows, ordered))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion; honest at small n and near 0 or 1."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the questions only one of two models got right."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)
