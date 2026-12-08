"""Contracts for offline sailing course ranking and calibration evaluation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalMetricRow:
    query_id: str
    ndcg_at_k: float
    mrr: float
    beaufort_entropy: float
    has_relevant: bool
    status_code: str


@dataclass(frozen=True)
class SailRankEvalReport:
    query_count: int
    valid_query_count: int
    empty_relevant_count: int
    mean_ndcg: float
    mean_mrr: float
    mean_entropy: float
    ece_before: float
    ece_after: float
    status_code: str
    per_query: tuple[EvalMetricRow, ...]
