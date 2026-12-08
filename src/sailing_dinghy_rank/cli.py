"""Command-line interface for sailing dinghy ranking, policy rotation, and degraded demos."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Sequence

from .pipeline import DinghyRankingPipeline
from .regatta_store import RegattaStore, RegattaVersionConflictError
from .wind_calibration import WindCalibrationService, persist_wind_decision


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def run_wind_calibration(input_path: str, db_path: str = ":memory:") -> dict:
    """Run the bay-mouth wind calibration entry from a JSON request file.

    The file may contain a single calibration payload or a ``cases`` list of
    payloads (the bundled demo sample uses the latter).  Every adjudication is
    persisted to the same ledger so the warn/release basis is auditable.
    """
    raw = json.loads(Path(input_path).read_text(encoding="utf-8"))
    store = RegattaStore(db_path)
    svc = WindCalibrationService()

    def _run_case(case: dict, case_id: str) -> dict:
        result = svc.calibrate(case)
        out = result.to_dict()
        invariance = None
        if case.get("check_invariance", False) or case.get("chunks"):
            invariance = svc.invariance_report(case)
            out["invariance_report"] = invariance
        decision_id = persist_wind_decision(store, result)
        out["persisted_decision_id"] = decision_id
        return {
            "case_id": case_id,
            "sensor_id": out["sensor_id"],
            "sailor_id": out["sailor_id"],
            "hull_class": out["hull_class"],
            "calibration_source": out["calibration_model"]["source"],
            "bias_kt": out["calibration_value_kt"],
            "gain": out["gain"],
            "valid_count": out["stats"]["count"],
            "calibrated_values_kt": out["calibrated_values_kt"],
            "decision_action": out["adjudication"]["action"],
            "decision_code": out["adjudication"]["decision_code"],
            "decision_id": out["decision_id"],
            "spike_arrival_indexes": out["adjudication"]["spike_arrival_indexes"],
            "watch_advisory": out["adjudication"]["watch_advisory"],
            "basis": out["adjudication"]["basis"],
            "invariance_consistent": invariance["consistent"] if invariance else None,
            "invariance_max_drift": invariance["max_drift"] if invariance else None,
            "persisted_decision_id": decision_id,
        }

    cases = raw.get("cases") if isinstance(raw, dict) else None
    if isinstance(cases, list) and cases:
        case_results = [
            _run_case(case, str(case.get("case_id", f"CASE-{idx + 1:02d}")))
            for idx, case in enumerate(cases)
        ]
        return {
            "mode": "wind-calibration-batch",
            "scenario": raw.get("scenario", ""),
            "case_count": len(case_results),
            "all_invariant": all(c["invariance_consistent"] is not False for c in case_results),
            "cases": case_results,
            "stored_decisions": store.list_wind_calibration_decisions(limit=100),
        }

    case_id = str(raw.get("case_id", raw.get("scenario", "SINGLE")))
    single = _run_case(raw, case_id)
    return {"mode": "wind-calibration", **single, "full_result": svc.calibrate(raw).to_dict()}


def run_wind_demo(db_path: str = ":memory:") -> dict:
    root = _repo_root()
    sample = root / "sample_data" / "bay_mouth_wind_calibration.json"
    return run_wind_calibration(str(sample), db_path=db_path)


def run_demo(db_path: str, policy_path: str) -> dict:
    root = _repo_root()
    pipe = DinghyRankingPipeline(db_path=db_path, policy_path=policy_path)
    nominal_res = pipe.run_sample_file(root / "sample_data" / "harbor_courses_nominal.json")
    shift_res = pipe.run_sample_file(root / "sample_data" / "policy_shift_squall.json")
    post_shift_res = pipe.run_sample_file(root / "sample_data" / "harbor_courses_nominal.json")
    wind_demo = run_wind_calibration(
        str(root / "sample_data" / "bay_mouth_wind_calibration.json"), db_path=db_path
    )
    wind_summary = {
        "mode": wind_demo["mode"],
        "case_count": wind_demo["case_count"],
        "all_invariant": wind_demo["all_invariant"],
        "cases": [
            {
                "case_id": c["case_id"],
                "hull_class": c["hull_class"],
                "decision_action": c["decision_action"],
                "decision_code": c["decision_code"],
                "invariance_consistent": c["invariance_consistent"],
                "invariance_max_drift": c["invariance_max_drift"],
            }
            for c in wind_demo["cases"]
        ],
    }
    return {
        "mode": "demo",
        "nominal": nominal_res,
        "policy_shift": shift_res,
        "post_shift_recomputed": post_shift_res,
        "wind_calibration_demo": wind_summary,
    }


def run_degraded(policy_path: str) -> dict:
    root = _repo_root()
    with tempfile.TemporaryDirectory() as tmpdir:
        blocker_file = Path(tmpdir) / "unwritable_blocker"
        blocker_file.write_text("file-acting-as-parent", encoding="utf-8")
        unwritable_db = blocker_file / "nested_regatta.sqlite"
        pipe = DinghyRankingPipeline(db_path=unwritable_db, policy_path=policy_path)
        degraded_res = pipe.run_sample_file(root / "sample_data" / "degraded_telemetry_batch.json")
        # Also demonstrate stale version conflict rejection
        stale_error = ""
        try:
            pipe.publish_policy_update({"expected_version": 0, "slot_budget": 8})
        except RegattaVersionConflictError as exc:
            stale_error = str(exc)
        return {
            "mode": "degraded",
            "storage_degraded_mode": pipe.store.degraded_mode,
            "storage_degraded_reason": pipe.store.degraded_reason,
            "stale_version_guard": stale_error,
            "batch_output": degraded_res,
        }


def build_parser() -> argparse.ArgumentParser:
    root = _repo_root()
    default_policy = str(root / "configs" / "regatta_policy.json")
    parser = argparse.ArgumentParser(prog="sailing-dinghy-rank", description="Sailing dinghy ranking CLI")
    parser.add_argument("--db", default=":memory:", help="SQLite database path")
    parser.add_argument("--policy", default=default_policy, help="Policy JSON path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run nominal + policy rotation demonstration")
    sub.add_parser("degraded", help="Run dirty telemetry & unwritable-path fallback demo")
    sub.add_parser(
        "wind-demo",
        help="Run bay-mouth mixed-unit/bias calibration, chunk invariance and gust adjudication demo",
    )

    wind_cmd = sub.add_parser(
        "calibrate-wind",
        aliases=["wind-calibrate", "wind-calibration", "calibrate"],
        help="Online bay-mouth wind unit/bias calibration and warn/release adjudication from a JSON file",
    )
    wind_cmd.add_argument("--input", required=True, help="Path to wind calibration request JSON")

    rank_cmd = sub.add_parser("rank", help="Rank courses from a JSON request file")
    rank_cmd.add_argument("--input", required=True, help="Path to request JSON")

    pub_cmd = sub.add_parser("publish-policy", help="Publish a new regatta policy version")
    pub_cmd.add_argument("--input", required=True, help="Path to policy update JSON")

    insp_cmd = sub.add_parser("inspect-journal", help="Inspect persisted journal entries")
    insp_cmd.add_argument("--limit", type=int, default=20)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        out = run_demo(args.db, args.policy)
    elif args.command == "degraded":
        out = run_degraded(args.policy)
    elif args.command == "wind-demo":
        out = run_wind_demo(db_path=args.db)
    elif args.command in {"calibrate-wind", "wind-calibrate", "wind-calibration", "calibrate"}:
        out = run_wind_calibration(args.input, db_path=args.db)
    elif args.command == "rank":
        pipe = DinghyRankingPipeline(db_path=args.db, policy_path=args.policy)
        out = pipe.run_sample_file(args.input)
    elif args.command == "publish-policy":
        pipe = DinghyRankingPipeline(db_path=args.db, policy_path=args.policy)
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        out = pipe.publish_policy_update(raw.get("new_policy", raw))
    elif args.command == "inspect-journal":
        pipe = DinghyRankingPipeline(db_path=args.db, policy_path=args.policy)
        snap = pipe.journal.inspect(pipe.vault.active_policy(), limit=args.limit)
        out = {
            "active_policy_version": snap.active_policy_version,
            "active_config_hash": snap.active_config_hash,
            "degraded_mode": snap.degraded_mode,
            "total_entries": snap.total_entries,
            "module_states": list(snap.module_states),
        }
    else:
        parser.error(f"Unsupported command: {args.command}")
        return 2
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
