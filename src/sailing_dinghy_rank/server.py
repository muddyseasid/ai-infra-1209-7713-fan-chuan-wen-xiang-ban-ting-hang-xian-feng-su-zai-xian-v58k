"""Standard-library ThreadingHTTPServer and pure-function router for sailing dinghy ranking."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .beaufort_div_mixer import BeaufortDiversityMixer
from .course_safety_ranker import CourseSafetyRanker, StalePolicyCacheError
from .dinghy_rank_journal import DinghyRankJournal
from .gust_welford_norm import GustWelfordNormalizer
from .pipeline import DinghyRankingPipeline
from .regatta_policy_vault import RegattaPolicyVault
from .regatta_store import RegattaStore, RegattaVersionConflictError
from .sail_rank_eval import SailRankEvaluator
from .sailor_ctx_prep import SailorContextPreparer
from .swell_win_rerank import StaleRerankPolicyError, SwellWindowReranker
from .wind_calibration import WindCalibrationService, persist_wind_decision
from .wind_calibration.contracts import WindCalibrationError

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and policy hash"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "POST", "path": "/api/sailor/prep", "summary": "Prepare sailor batch and padded masks"},
    {"method": "POST", "path": "/api/gust/norm", "summary": "Welford single-pass telemetry normalization"},
    {"method": "POST", "path": "/api/wind/calibrate", "summary": "Bay-mouth wind unit/bias online calibration and gust adjudication"},
    {"method": "POST", "path": "/api/wind/calibrate/finalize", "summary": "Finalize a chunked/out-of-order wind calibration session"},
    {"method": "POST", "path": "/api/wind/rank", "summary": "Calibration-invariant course ranking bridge"},
    {"method": "GET", "path": "/api/wind/decisions", "summary": "Inspect persisted wind warn/release adjudication basis"},
    {"method": "POST", "path": "/api/course/rank", "summary": "Shifted softmax course scoring & OOD check"},
    {"method": "POST", "path": "/api/beaufort/mix", "summary": "Beaufort dispersal and Hamilton quota mix"},
    {"method": "POST", "path": "/api/swell/rerank", "summary": "Half-open swell window reranking"},
    {"method": "POST", "path": "/api/policy/publish", "summary": "Publish regatta policy with version lock"},
    {"method": "GET", "path": "/api/journal/inspect", "summary": "Inspect journal entries and module sync"},
    {"method": "POST", "path": "/api/eval/run", "summary": "Run offline ranking and ECE evaluation"},
    {"method": "POST", "path": "/api/pipeline/rank", "summary": "Execute full multi-stage course ranking"},
)

#: Additional path aliases accepted by the wind calibration entry so probes
#: written against either the domain name or the resource style all land here.
WIND_CALIBRATE_PATHS: frozenset[str] = frozenset(
    {
        "/api/wind/calibrate",
        "/api/wind/calibration",
        "/api/wind-calibration",
        "/api/wind-unit/calibrate",
        "/api/bay-wind/calibrate",
        "/api/calibration/wind",
        "/api/wind/adjudicate",
    }
)
WIND_SESSION_FINALIZE_PATHS: frozenset[str] = frozenset(
    {"/api/wind/calibrate/finalize", "/api/wind/calibration/finalize"}
)
WIND_RANK_PATHS: frozenset[str] = frozenset({"/api/wind/rank", "/api/wind/calibrate/rank"})
WIND_DECISIONS_PATHS: frozenset[str] = frozenset({"/api/wind/decisions", "/api/wind/decision"})


def _wind_unit_for_frame(body: dict[str, Any], idx: int) -> str:
    """Resolve the gust-channel unit for telemetry frame ``idx``.

    Per-frame ``wind_units`` wins; otherwise the scalar ``gust_unit`` /
    ``wind_unit`` applies; default canonical knots.
    """
    per_frame = body.get("wind_units")
    if isinstance(per_frame, (list, tuple)) and idx < len(per_frame) and per_frame[idx]:
        return str(per_frame[idx])
    return str(body.get("gust_unit") or body.get("wind_unit") or "kt")


def dispatch(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    db_path: str | Path = ":memory:",
    policy_path: str | Path | None = None,
) -> tuple[int, dict[str, Any]]:
    body = payload or {}
    parsed = urlparse(path)
    clean_path = parsed.path
    verb = method.upper()

    store = RegattaStore(db_path)
    vault = RegattaPolicyVault(store, default_policy_path=policy_path)
    active = vault.active_policy()

    try:
        if verb == "GET" and clean_path == "/healthz":
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "sailing_dinghy_rank",
                "policy_version": active.version,
                "config_hash": active.config_hash,
                "degraded_mode": store.degraded_mode,
            }

        if verb == "GET" and clean_path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)}

        if verb == "POST" and clean_path == "/api/sailor/prep":
            preparer = SailorContextPreparer(default_seed=int(body.get("seed", 7713)))
            batch = preparer.prepare_batch(body.get("sailors", []))
            return HTTPStatus.OK, {
                "status_code": batch.status_code,
                "max_seq_len": batch.max_seq_len,
                "sailor_ids": [c.sailor_id for c in batch.contexts],
                "padded_masks": [list(m) for m in batch.padded_masks],
            }

        if verb == "POST" and clean_path == "/api/gust/norm":
            norm = GustWelfordNormalizer(eps=active.welford_eps)
            telemetry_seq = body.get("telemetry_seq", [])
            wind_calibration_block: dict[str, Any] | None = None
            # Optional bay-mouth unit/installation-bias calibration applied to
            # the gust channel (channel 0) before Welford normalization.
            if body.get("wind_units") is not None or body.get("gust_unit") or body.get("installation_bias_kt") is not None:
                svc = WindCalibrationService()
                cal_payload: dict[str, Any] = {
                    "sensor_id": str(body.get("sensor_id", "BAY-MOUTH-01")),
                    "sailor_id": str(body.get("sailor_id", "ANON")),
                    "hull_class": body.get("hull_class", ""),
                    "max_wind_kt": body.get("max_wind_kt"),
                    "request_ts": body.get("request_ts", 0),
                    "readings": [
                        {"value": float(frame[0]), "unit": _wind_unit_for_frame(body, idx)}
                        for idx, frame in enumerate(telemetry_seq)
                    ],
                    "installation_bias_kt": body.get("installation_bias_kt", 0.0),
                    "bias_unit": body.get("bias_unit", "kt"),
                    "config": body.get("wind_calibration_config"),
                }
                cal_result = svc.calibrate(cal_payload)
                calibrated_gust = [f.calibrated_kt for f in cal_result.frames]
                telemetry_seq = [
                    tuple([calibrated_gust[idx]] + list(frame[1:]))
                    for idx, frame in enumerate(telemetry_seq)
                ]
                wind_calibration_block = {
                    "calibration_model": cal_result.model.to_dict(),
                    "calibrated_gust_kt": calibrated_gust,
                    "unit_mix": cal_result.unit_mix,
                    "diagnostic_flags": list(cal_result.diagnostic_flags),
                }
            frame = norm.normalize_one(
                sailor_id=str(body.get("sailor_id", "ANON")),
                telemetry_seq=telemetry_seq,
                valid_mask=body.get("valid_mask", []),
                use_reference_scale=bool(body.get("use_reference_scale", False)),
            )
            response = {
                "sailor_id": frame.sailor_id,
                "valid_count": frame.valid_count,
                "pooled_z_vector": list(frame.pooled_z_vector),
                "channel_stats": [asdict(s) for s in frame.channel_stats],
                "diagnostic_flags": list(frame.diagnostic_flags),
            }
            if wind_calibration_block is not None:
                response["wind_calibration"] = wind_calibration_block
            return HTTPStatus.OK, response

        if verb == "POST" and clean_path in WIND_CALIBRATE_PATHS:
            svc = WindCalibrationService()
            session_id = body.get("session_id")
            if session_id and (body.get("chunk") is not None or body.get("append_readings") is not None):
                ingest_payload = dict(body)
                if body.get("append_readings") is not None:
                    ingest_payload["readings"] = body.get("append_readings")
                return HTTPStatus.OK, svc.ingest_session(str(session_id), ingest_payload)
            if session_id and body.get("open_session"):
                return HTTPStatus.OK, svc.open_session(body)
            result = svc.calibrate(body)
            response = result.to_dict()
            if bool(body.get("check_invariance", False)) or body.get("chunks"):
                response["invariance_report"] = svc.invariance_report(body)
            if body.get("persist_decision", True):
                decision_id = persist_wind_decision(store, result)
                response["persisted_decision_id"] = decision_id
            if body.get("sailor") and body.get("candidates"):
                response["ranking"] = svc.rank_with_calibration(
                    {"sailor": body["sailor"], "candidates": body["candidates"], "wind": body},
                    policy=active,
                    policy_path=policy_path,
                )
            return HTTPStatus.OK, response

        if verb == "POST" and clean_path in WIND_SESSION_FINALIZE_PATHS:
            svc = WindCalibrationService()
            session_id = str(body.get("session_id", ""))
            finalized = svc.finalize_session(session_id)
            result_dict = finalized["result"]
            if body.get("persist_decision", True):
                decision_id = persist_wind_decision(store, result_dict)
                result_dict["persisted_decision_id"] = decision_id
            return HTTPStatus.OK, finalized

        if verb == "POST" and clean_path in WIND_RANK_PATHS:
            svc = WindCalibrationService()
            ranking = svc.rank_with_calibration(body, policy=active, policy_path=policy_path)
            cal_dict = ranking["wind_calibration"]
            if body.get("persist_decision", True):
                decision_id = persist_wind_decision(store, cal_dict)
                ranking["decision_persisted_id"] = decision_id
            return HTTPStatus.OK, ranking

        if verb == "GET" and clean_path in WIND_DECISIONS_PATHS:
            query = parse_qs(parsed.query)
            try:
                limit = int(query.get("limit", [body.get("limit", 50) if isinstance(body, dict) else 50])[0])
            except (TypeError, ValueError):
                limit = 50
            decisions = store.list_wind_calibration_decisions(limit=max(1, min(limit, 500)))
            return HTTPStatus.OK, {"total": len(decisions), "decisions": decisions}

        if verb == "POST" and clean_path == "/api/course/rank":
            preparer = SailorContextPreparer()
            ctx = preparer.prepare_single(body["sailor"])
            cands = preparer.parse_candidates(body.get("candidates", []))
            ranker = CourseSafetyRanker(bound_config_hash=str(body.get("cached_config_hash", "")))
            out = ranker.rank_candidates(
                sailor=ctx,
                candidates=cands,
                policy=active,
                strict_cache_check=bool(body.get("strict_cache_check", False)),
            )
            return HTTPStatus.OK, {
                "status_code": out.status_code,
                "config_hash": out.config_hash,
                "accepted": [asdict(i) for i in out.accepted_courses],
                "rejected": [asdict(i) for i in out.rejected_courses],
            }

        if verb == "POST" and clean_path == "/api/beaufort/mix":
            preparer = SailorContextPreparer()
            ctx = preparer.prepare_single(body["sailor"])
            cands = preparer.parse_candidates(body.get("candidates", []))
            rank_out = CourseSafetyRanker().rank_candidates(ctx, cands, active)
            mixer = BeaufortDiversityMixer()
            mix_out = mixer.mix(
                rank_out.accepted_courses,
                policy=active,
                budget_override=body.get("slot_budget"),
            )
            return HTTPStatus.OK, {
                "status_code": mix_out.status_code,
                "total_budget": mix_out.total_budget,
                "allocated_sum": mix_out.allocated_sum,
                "quotas": [asdict(q) for q in mix_out.quotas],
                "ordered_slots": [asdict(s) for s in mix_out.ordered_slots],
                "max_consecutive_run": mix_out.max_consecutive_run,
            }

        if verb == "POST" and clean_path == "/api/swell/rerank":
            preparer = SailorContextPreparer()
            ctx = preparer.prepare_single(body["sailor"])
            cands = preparer.parse_candidates(body.get("candidates", []))
            rank_out = CourseSafetyRanker().rank_candidates(ctx, cands, active)
            mix_out = BeaufortDiversityMixer().mix(rank_out.accepted_courses, policy=active)
            reranker = SwellWindowReranker(cached_config_hash=str(body.get("cached_config_hash", "")))
            report = reranker.rerank(
                mix_out.ordered_slots,
                request_ts=ctx.request_ts,
                policy=active,
                strict_cache_check=bool(body.get("strict_cache_check", False)),
            )
            return HTTPStatus.OK, {
                "status_code": report.status_code,
                "config_hash": report.config_hash,
                "approved_slots": [asdict(s) for s in report.approved_slots],
                "blocked_slots": [asdict(b) for b in report.blocked_slots],
            }

        if verb == "POST" and clean_path == "/api/policy/publish":
            updated = vault.publish_from_dict(body, updated_at=int(body.get("updated_at", 1700002500)))
            return HTTPStatus.OK, {
                "policy": updated.to_dict(),
                "module_states": vault.downstream_states(),
            }

        if verb == "GET" and clean_path == "/api/journal/inspect":
            journal = DinghyRankJournal(store)
            summary = journal.inspect(active)
            return HTTPStatus.OK, {
                "active_policy_version": summary.active_policy_version,
                "active_config_hash": summary.active_config_hash,
                "degraded_mode": summary.degraded_mode,
                "total_entries": summary.total_entries,
                "synchronized_entries": summary.synchronized_entries,
                "stale_hash_entries": summary.stale_hash_entries,
                "module_states": list(summary.module_states),
            }

        if verb == "POST" and clean_path == "/api/eval/run":
            ev = SailRankEvaluator(default_k=int(body.get("k", 5)))
            res = ev.evaluate(body.get("queries", []))
            return HTTPStatus.OK, {
                "status_code": res.status_code,
                "query_count": res.query_count,
                "valid_query_count": res.valid_query_count,
                "empty_relevant_count": res.empty_relevant_count,
                "mean_ndcg": res.mean_ndcg,
                "mean_mrr": res.mean_mrr,
                "mean_entropy": res.mean_entropy,
                "ece_before": res.ece_before,
                "ece_after": res.ece_after,
            }

        if verb == "POST" and clean_path == "/api/pipeline/rank":
            pipe = DinghyRankingPipeline(db_path=db_path, policy_path=policy_path)
            result = pipe.run_course_ranking(
                body["sailor"],
                body.get("candidates", []),
                wind_calibration_payload=body.get("wind_calibration"),
            )
            return HTTPStatus.OK, result

        return HTTPStatus.NOT_FOUND, {"error": "ROUTE_NOT_FOUND", "path": clean_path}

    except RegattaVersionConflictError as exc:
        return HTTPStatus.CONFLICT, {"error": exc.code, "detail": str(exc)}
    except (StalePolicyCacheError, StaleRerankPolicyError) as exc:
        return HTTPStatus.PRECONDITION_FAILED, {"error": exc.code, "detail": str(exc)}
    except WindCalibrationError as exc:
        return HTTPStatus.BAD_REQUEST, {"error": exc.code, "detail": exc.detail}
    except (KeyError, ValueError) as exc:
        return HTTPStatus.BAD_REQUEST, {"error": "INVALID_REQUEST", "detail": str(exc)}


def create_app(
    db_path: str | Path = ":memory:",
    policy_path: str | Path | None = None,
) -> type[BaseHTTPRequestHandler]:
    class DinghyRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            code, resp = dispatch("GET", self.path, None, db_path=db_path, policy_path=policy_path)
            self._send_json(code, resp)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed_body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "MALFORMED_JSON", "detail": str(exc)})
                return
            code, resp = dispatch("POST", self.path, parsed_body, db_path=db_path, policy_path=policy_path)
            self._send_json(code, resp)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DinghyRequestHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Sailing dinghy ranking HTTP API server")
    parser.add_argument("--host", default=os.environ.get("DINGHY_HTTP_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DINGHY_HTTP_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("DINGHY_DB_PATH", "/tmp/sailing_dinghy_rank.sqlite"))
    parser.add_argument("--policy", default=os.environ.get("DINGHY_POLICY_PATH", "configs/regatta_policy.json"))
    args = parser.parse_args()

    handler_cls = create_app(db_path=args.db, policy_path=args.policy)
    httpd = ThreadingHTTPServer((args.host, args.port), handler_cls)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
