import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from sailing_dinghy_rank.cli import main as cli_main
from sailing_dinghy_rank.gust_welford_norm import GustWelfordNormalizer
from sailing_dinghy_rank.pipeline import DinghyRankingPipeline
from sailing_dinghy_rank.server import dispatch


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestEndToEndRegatta(unittest.TestCase):
    def test_nominal_sample_end_to_end_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "regatta.sqlite"
            policy_path = REPO_ROOT / "configs" / "regatta_policy.json"
            pipe = DinghyRankingPipeline(db_path=db_path, policy_path=policy_path)
            res = pipe.run_sample_file(REPO_ROOT / "sample_data" / "harbor_courses_nominal.json")
            self.assertEqual(res["status_code"], "OK")
            self.assertEqual(res["quota_sum"], 10)
            self.assertEqual(res["max_consecutive_same_band"], 1)
            blocked_ids = [b["course_id"] for b in res["blocked_slots"]]
            self.assertIn("CRS-REEF-05", blocked_ids)

    def test_policy_rotation_propagates_hash_and_changes_rerank(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "regatta.sqlite"
            policy_path = REPO_ROOT / "configs" / "regatta_policy.json"
            pipe = DinghyRankingPipeline(db_path=db_path, policy_path=policy_path)

            res_v1 = pipe.run_sample_file(REPO_ROOT / "sample_data" / "harbor_courses_nominal.json")
            approved_v1 = [s["course_id"] for s in res_v1["approved_slots"]]
            self.assertIn("CRS-HEAD-04", approved_v1)

            shift = pipe.run_sample_file(REPO_ROOT / "sample_data" / "policy_shift_squall.json")
            self.assertEqual(shift["policy"]["version"], 2)
            self.assertNotEqual(shift["policy"]["config_hash"], res_v1["config_hash"])
            self.assertTrue(
                all(m["status"] == "INVALIDATED_PENDING_RECOMPUTE" for m in shift["module_states"])
            )

            res_v2 = pipe.run_sample_file(REPO_ROOT / "sample_data" / "harbor_courses_nominal.json")
            approved_v2 = [s["course_id"] for s in res_v2["approved_slots"]]
            self.assertNotIn("CRS-HEAD-04", approved_v2)
            self.assertEqual(res_v2["quota_sum"], 7)

    def test_batch_invariance_single_vs_padded_batch(self) -> None:
        raw_degraded = json.loads(
            (REPO_ROOT / "sample_data" / "degraded_telemetry_batch.json").read_text(encoding="utf-8")
        )
        s_short = raw_degraded["sailors"][1]
        s_long = raw_degraded["sailors"][0]
        norm = GustWelfordNormalizer()
        single = norm.normalize_one(s_short["sailor_id"], s_short["telemetry_seq"], s_short["valid_mask"])

        padded_seq = list(s_short["telemetry_seq"]) + [[0.0, 0.0, 0.0]] * 7
        padded_mask = list(s_short["valid_mask"]) + [0] * 7
        batched = norm.normalize_batch(
            [
                (s_short["sailor_id"], padded_seq, padded_mask),
                (s_long["sailor_id"], s_long["telemetry_seq"], s_long["valid_mask"]),
            ]
        )
        self.assertLess(norm.max_batch_drift(single, batched[0]), 1e-6)

    def test_http_dispatch_routes_and_conflict_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "http_regatta.sqlite"
            policy_path = REPO_ROOT / "configs" / "regatta_policy.json"

            code, health = dispatch("GET", "/healthz", db_path=db_path, policy_path=policy_path)
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = dispatch("GET", "/routes", db_path=db_path, policy_path=policy_path)
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(routes["routes"]), 8)

            nominal = json.loads((REPO_ROOT / "sample_data" / "harbor_courses_nominal.json").read_text(encoding="utf-8"))
            code, rank_resp = dispatch("POST", "/api/pipeline/rank", nominal, db_path=db_path, policy_path=policy_path)
            self.assertEqual(code, 200)
            self.assertEqual(rank_resp["quota_sum"], 10)

            code, conflict = dispatch(
                "POST",
                "/api/policy/publish",
                {"expected_version": 99, "slot_budget": 5},
                db_path=db_path,
                policy_path=policy_path,
            )
            self.assertEqual(code, 409)
            self.assertEqual(conflict["error"], "STALE_POLICY_VERSION")

    def test_cli_demo_and_degraded_commands_succeed(self) -> None:
        buf1 = io.StringIO()
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf1):
            rc1 = cli_main(["demo"])
        with contextlib.redirect_stdout(buf2):
            rc2 = cli_main(["degraded"])
        self.assertEqual(rc1, 0)
        self.assertEqual(rc2, 0)
        self.assertEqual(json.loads(buf1.getvalue())["mode"], "demo")
        self.assertTrue(json.loads(buf2.getvalue())["storage_degraded_mode"])

    def test_degraded_sample_handles_ood_and_extreme_logits(self) -> None:
        pipe = DinghyRankingPipeline(db_path=":memory:", policy_path=REPO_ROOT / "configs" / "regatta_policy.json")
        res = pipe.run_sample_file(REPO_ROOT / "sample_data" / "degraded_telemetry_batch.json")
        self.assertEqual(res["batch_count"], 2)
        first = res["results"][0]
        ood_ids = [r["course_id"] for r in first["ood_rejected"]]
        self.assertIn("CRS-OOD-SQUALL", ood_ids)
        approved_ids = [s["course_id"] for s in first["approved_slots"]]
        self.assertIn("CRS-EXTREME-HIGH", approved_ids)
