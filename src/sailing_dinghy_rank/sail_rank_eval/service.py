"""NDCG, MRR, Beaufort entropy, ECE comparison, and zero-relevant-set protection."""

from __future__ import annotations

import math
from typing import Any, Sequence

from ..course_safety_ranker.service import compute_ece
from .contracts import EvalMetricRow, SailRankEvalReport


def compute_ndcg_at_k(relevances: Sequence[int], k: int = 5) -> tuple[float, str]:
    if k <= 0:
        return 0.0, "INVALID_K"
    if not relevances:
        return 0.0, "EMPTY_CANDIDATES"
    ideal = sorted((max(0, int(r)) for r in relevances), reverse=True)[:k]
    idcg = sum(((2 ** rel) - 1) / math.log2(idx + 2) for idx, rel in enumerate(ideal))
    if idcg <= 0.0:
        return 0.0, "EMPTY_RELEVANT_SET"
    dcg = sum(
        ((2 ** max(0, int(rel))) - 1) / math.log2(idx + 2)
        for idx, rel in enumerate(relevances[:k])
    )
    return dcg / idcg, "OK"


def compute_mrr(relevances: Sequence[int]) -> float:
    for idx, rel in enumerate(relevances):
        if int(rel) > 0:
            return 1.0 / (idx + 1)
    return 0.0


def compute_beaufort_entropy(bands: Sequence[str]) -> float:
    if not bands:
        return 0.0
    counts: dict[str, int] = {}
    for band in bands:
        counts[band] = counts.get(band, 0) + 1
    total = len(bands)
    entropy = 0.0
    for cnt in counts.values():
        p = cnt / total
        if p > 0.0:
            entropy -= p * math.log2(p)
    return entropy


def evaluate_ranking_queries(
    queries: Sequence[dict[str, Any]],
    k: int = 5,
    n_bins: int = 10,
) -> SailRankEvalReport:
    if not queries:
        return SailRankEvalReport(
            query_count=0,
            valid_query_count=0,
            empty_relevant_count=0,
            mean_ndcg=0.0,
            mean_mrr=0.0,
            mean_entropy=0.0,
            ece_before=0.0,
            ece_after=0.0,
            status_code="EMPTY_EVAL_QUERIES",
            per_query=(),
        )

    rows: list[EvalMetricRow] = []
    raw_probs: list[float] = []
    cal_probs: list[float] = []
    binary_labels: list[int] = []
    valid_ndcgs: list[float] = []
    valid_mrrs: list[float] = []
    all_entropies: list[float] = []
    empty_rel_cnt = 0

    for idx, q in enumerate(queries):
        qid = str(q.get("query_id", f"Q-{idx + 1}"))
        rels = [int(r) for r in q.get("relevances", [])]
        bands = [str(b) for b in q.get("bands", [])]
        ndcg, status = compute_ndcg_at_k(rels, k=k)
        mrr = compute_mrr(rels)
        ent = compute_beaufort_entropy(bands)
        has_rel = status == "OK"
        if has_rel:
            valid_ndcgs.append(ndcg)
            valid_mrrs.append(mrr)
        else:
            empty_rel_cnt += 1
        all_entropies.append(ent)

        for rp in q.get("raw_probs", []):
            raw_probs.append(float(rp))
        for cp in q.get("calibrated_probs", []):
            cal_probs.append(float(cp))
        for r in rels:
            binary_labels.append(1 if r > 0 else 0)

        rows.append(
            EvalMetricRow(
                query_id=qid,
                ndcg_at_k=ndcg,
                mrr=mrr,
                beaufort_entropy=ent,
                has_relevant=has_rel,
                status_code=status,
            )
        )

    ece_before = compute_ece(raw_probs, binary_labels, n_bins=n_bins) if len(raw_probs) == len(binary_labels) and raw_probs else 0.0
    ece_after = compute_ece(cal_probs, binary_labels, n_bins=n_bins) if len(cal_probs) == len(binary_labels) and cal_probs else 0.0

    valid_cnt = len(valid_ndcgs)
    mean_ndcg = sum(valid_ndcgs) / valid_cnt if valid_cnt else 0.0
    mean_mrr = sum(valid_mrrs) / valid_cnt if valid_cnt else 0.0
    mean_ent = sum(all_entropies) / len(all_entropies) if all_entropies else 0.0
    overall_status = "OK" if valid_cnt > 0 else "ALL_QUERIES_EMPTY_RELEVANT"
    return SailRankEvalReport(
        query_count=len(rows),
        valid_query_count=valid_cnt,
        empty_relevant_count=empty_rel_cnt,
        mean_ndcg=mean_ndcg,
        mean_mrr=mean_mrr,
        mean_entropy=mean_ent,
        ece_before=ece_before,
        ece_after=ece_after,
        status_code=overall_status,
        per_query=tuple(rows),
    )


def compute_precision_and_recall_at_k(
    relevances: Sequence[int],
    total_relevant_in_pool: int,
    k: int = 5,
) -> tuple[float, float, str]:
    if k <= 0:
        return 0.0, 0.0, "INVALID_K"
    if not relevances:
        return 0.0, 0.0, "EMPTY_CANDIDATES"
    if total_relevant_in_pool <= 0:
        return 0.0, 0.0, "EMPTY_RELEVANT_SET"
    top_k = relevances[:k]
    hits = sum(1 for r in top_k if int(r) > 0)
    precision = hits / len(top_k)
    recall = hits / total_relevant_in_pool
    return precision, recall, "OK"


def compute_band_coverage_ratio(bands: Sequence[str], expected_bands: Sequence[str]) -> float:
    if not expected_bands:
        return 0.0
    present = set(bands)
    covered = sum(1 for b in expected_bands if b in present)
    return covered / len(expected_bands)


class SailRankEvaluator:
    """Facade for offline sailing course evaluation and calibration error checks."""

    def __init__(self, default_k: int = 5, n_bins: int = 10) -> None:
        self.default_k = default_k
        self.n_bins = n_bins

    def evaluate(self, queries: Sequence[dict[str, Any]], k: int | None = None) -> SailRankEvalReport:
        return evaluate_ranking_queries(queries, k=self.default_k if k is None else k, n_bins=self.n_bins)

    def summarize_ablation(
        self,
        baseline_queries: Sequence[dict[str, Any]],
        calibrated_queries: Sequence[dict[str, Any]],
        k: int | None = None,
    ) -> dict[str, Any]:
        base = self.evaluate(baseline_queries, k=k)
        cal = self.evaluate(calibrated_queries, k=k)
        return {
            "baseline_ndcg": base.mean_ndcg,
            "calibrated_ndcg": cal.mean_ndcg,
            "ndcg_delta": cal.mean_ndcg - base.mean_ndcg,
            "baseline_ece": base.ece_after,
            "calibrated_ece": cal.ece_after,
            "ece_reduction": base.ece_after - cal.ece_after,
            "entropy_delta": cal.mean_entropy - base.mean_entropy,
        }
