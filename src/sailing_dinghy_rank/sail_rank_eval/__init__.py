"""Offline ranking, diversity, calibration, and empty-relevant-set safety evaluator."""

from .contracts import EvalMetricRow, SailRankEvalReport
from .service import (
    SailRankEvaluator,
    compute_beaufort_entropy,
    compute_ndcg_at_k,
    evaluate_ranking_queries,
)

__all__ = [
    "EvalMetricRow",
    "SailRankEvalReport",
    "SailRankEvaluator",
    "compute_beaufort_entropy",
    "compute_ndcg_at_k",
    "evaluate_ranking_queries",
]
