"""End-to-end orchestration across all eight sailing dinghy ranking subsystems."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Sequence

from .beaufort_div_mixer import BeaufortDiversityMixer
from .course_safety_ranker import CourseSafetyRanker
from .dinghy_rank_journal import DinghyRankJournal
from .gust_welford_norm import GustWelfordNormalizer
from .regatta_policy_vault import RegattaPolicyVault
from .regatta_store import RegattaStore
from .sail_rank_eval import SailRankEvaluator
from .sailor_ctx_prep import SailorContextPreparer
from .swell_win_rerank import SwellWindowReranker
from .wind_calibration import WindCalibrationService, persist_wind_decision


class DinghyRankingPipeline:
    """Coordinates sailor prep, Welford normalization, ranking, dispersal, reranking, and audit."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        seed: int = 7713,
    ) -> None:
        self.store = RegattaStore(db_path)
        self.vault = RegattaPolicyVault(self.store, default_policy_path=policy_path)
        self.preparer = SailorContextPreparer(default_seed=seed)
        self.normalizer = GustWelfordNormalizer(eps=self.vault.active_policy().welford_eps)
        self.ranker = CourseSafetyRanker(bound_config_hash=self.vault.active_policy().config_hash)
        self.mixer = BeaufortDiversityMixer()
        self.reranker = SwellWindowReranker(cached_config_hash=self.vault.active_policy().config_hash)
        self.journal = DinghyRankJournal(self.store)
        self.evaluator = SailRankEvaluator()
        self.wind_calibrator = WindCalibrationService()

    def run_course_ranking(
        self,
        sailor_payload: dict[str, Any],
        candidates_payload: Sequence[dict[str, Any]],
        strict_cache_check: bool = False,
        wind_calibration_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        policy = self.vault.active_policy()
        ctx = self.preparer.prepare_single(sailor_payload)
        norm_frame = self.normalizer.normalize_one(
            sailor_id=ctx.sailor_id,
            telemetry_seq=ctx.telemetry_seq,
            valid_mask=ctx.valid_mask,
        )
        candidates = self.preparer.parse_candidates(candidates_payload)

        wind_calibration_report: dict[str, Any] | None = None
        wind_payload = wind_calibration_payload
        if wind_payload is None and isinstance(sailor_payload.get("wind_calibration"), dict):
            wind_payload = sailor_payload["wind_calibration"]
        if isinstance(wind_payload, dict) and wind_payload:
            cal_result = self.wind_calibrator.calibrate(wind_payload)
            if bool(wind_payload.get("apply_to_candidate_gust", False)):
                candidate_unit = str(wind_payload.get("candidate_gust_unit", "kt"))
                from .wind_calibration.service import to_knots

                candidates = tuple(
                    replace(
                        cand,
                        gust_kt=cal_result.model.apply(to_knots(cand.gust_kt, candidate_unit)),
                    )
                    for cand in candidates
                )
            wind_calibration_report = cal_result.to_dict()
            persist_wind_decision(self.store, cal_result)

        rank_out = self.ranker.rank_candidates(
            sailor=ctx,
            candidates=candidates,
            policy=policy,
            strict_cache_check=strict_cache_check,
        )
        mix_out = self.mixer.mix(rank_out.accepted_courses, policy=policy)
        rerank_out = self.reranker.rerank(
            mixed_slots=mix_out.ordered_slots,
            request_ts=ctx.request_ts,
            policy=policy,
            strict_cache_check=strict_cache_check,
        )
        extra_rej = [
            {
                "course_id": item.course_id,
                "zone_id": item.zone_id,
                "reason_code": item.rejection_reason,
            }
            for item in rank_out.rejected_courses
        ]
        journal_entry = self.journal.record_rerank_outcome(
            sailor_id=ctx.sailor_id,
            report=rerank_out,
            policy=policy,
            extra_rejected=extra_rej,
        )
        eval_report = self.evaluator.evaluate(
            [
                {
                    "query_id": ctx.sailor_id,
                    "relevances": [s.relevance for s in rerank_out.approved_slots],
                    "bands": [s.beaufort_band for s in rerank_out.approved_slots],
                    "raw_probs": [s.calibrated_prob for s in rerank_out.approved_slots],
                    "calibrated_probs": [s.calibrated_prob for s in rerank_out.approved_slots],
                }
            ]
        )
        return {
            "sailor_id": ctx.sailor_id,
            "hull_class": ctx.hull_class,
            "policy_version": policy.version,
            "config_hash": policy.config_hash,
            "degraded_mode": self.store.degraded_mode,
            "degraded_reason": self.store.degraded_reason,
            "welford_pooled_z": list(norm_frame.pooled_z_vector),
            "wind_calibration": wind_calibration_report,
            "wind_decision": (
                wind_calibration_report["adjudication"] if wind_calibration_report else None
            ),
            "quotas": [asdict(q) for q in mix_out.quotas],
            "quota_sum": mix_out.allocated_sum,
            "max_consecutive_same_band": mix_out.max_consecutive_run,
            "approved_slots": [asdict(s) for s in rerank_out.approved_slots],
            "blocked_slots": [asdict(b) for b in rerank_out.blocked_slots],
            "ood_rejected": extra_rej,
            "journal_entry_id": journal_entry.entry_id,
            "eval_summary": {
                "mean_ndcg": eval_report.mean_ndcg,
                "mean_mrr": eval_report.mean_mrr,
                "mean_entropy": eval_report.mean_entropy,
                "status_code": eval_report.status_code,
            },
            "status_code": rerank_out.status_code,
        }

    def publish_policy_update(self, update_payload: dict[str, Any], updated_at: int = 1700002500) -> dict[str, Any]:
        new_snap = self.vault.publish_from_dict(update_payload, updated_at=updated_at)
        return {
            "policy": new_snap.to_dict(),
            "module_states": self.vault.downstream_states(),
        }

    def run_sample_file(self, sample_path: str | Path) -> dict[str, Any]:
        raw = json.loads(Path(sample_path).read_text(encoding="utf-8"))
        if "sailor" in raw:
            return self.run_course_ranking(
                raw["sailor"],
                raw["candidates"],
                wind_calibration_payload=raw.get("wind_calibration"),
            )
        if "sailors" in raw:
            results = [
                self.run_course_ranking(sailor, raw["candidates"])
                for sailor in raw["sailors"]
            ]
            return {"batch_count": len(results), "results": results}
        if "new_policy" in raw:
            return self.publish_policy_update(raw["new_policy"])
        raise ValueError(f"UNRECOGNIZED_SAMPLE_SCHEMA: {sample_path}")
