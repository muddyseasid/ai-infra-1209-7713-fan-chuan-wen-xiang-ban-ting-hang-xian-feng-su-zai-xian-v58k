"""Command-line interface for sailing dinghy ranking, policy rotation, and degraded demos."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Sequence

from .pipeline import DinghyRankingPipeline
from .regatta_store import RegattaVersionConflictError


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def run_demo(db_path: str, policy_path: str) -> dict:
    root = _repo_root()
    pipe = DinghyRankingPipeline(db_path=db_path, policy_path=policy_path)
    nominal_res = pipe.run_sample_file(root / "sample_data" / "harbor_courses_nominal.json")
    shift_res = pipe.run_sample_file(root / "sample_data" / "policy_shift_squall.json")
    post_shift_res = pipe.run_sample_file(root / "sample_data" / "harbor_courses_nominal.json")
    return {
        "mode": "demo",
        "nominal": nominal_res,
        "policy_shift": shift_res,
        "post_shift_recomputed": post_shift_res,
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
