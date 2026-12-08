"""Acceptance tests for the bay-mouth wind calibration subsystem.

Covers the task contract:
  * knots / m/s mixed units and installation bias are normalized away;
  * same wind under unit switch or translation yields identical calibration
    and identical downstream ranking order/probabilities;
  * chunked and out-of-order arrival matches the whole batch;
  * small-sample fleets use the unbiased (Bessel ddof=1) convention and a
    single isolated spike never causes a false rejection for sparse youth
    Optimist fleets;
  * the system autonomously adjudicates GUST_WARN vs RELEASE_CLEAR and keeps
    structured, persisted evidence (basis / rule trace / decision id).
"""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from sailing_dinghy_rank.cli import main as cli_main
from sailing_dinghy_rank.pipeline import DinghyRankingPipeline
from sailing_dinghy_rank.server import dispatch
from sailing_dinghy_rank.wind_calibration import (
    KNOTS_PER_MPS,
    MPS_PER_KNOT,
    CalibrationConfig,
    MomentAccumulator,
    OnlineWindCalibrator,
    WindCalibrationError,
    WindCalibrationService,
    WindReading,
    calibrate_wind_readings,
    chunk_order_invariance_report,
    compute_wind_moment_stats,
    max_result_drift,
    semantic_fingerprint,
    to_knots,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = REPO_ROOT / "sample_data" / "bay_mouth_wind_calibration.json"
POLICY_PATH = REPO_ROOT / "configs" / "regatta_policy.json"
MS_PER_KT = 463.0 / 900.0

with SAMPLE_PATH.open(encoding="utf-8") as fh:
    SAMPLE = json.load(fh)
CASES = {case["case_id"]: case for case in SAMPLE["cases"]}


def _readings_from_wind(w_true, bias_kt, unit="kt", ts0=1700003600):
    readings = []
    for i, w in enumerate(w_true):
        canonical_raw = w + bias_kt
        if unit == "kt":
            value = canonical_raw
            tagged = "kt"
        else:
            value = canonical_raw * MS_PER_KT
            tagged = "m/s"
        readings.append(
            WindReading(
                value=value,
                unit=tagged,
                ts=ts0 + i * 60,
                frame_id=f"{unit}-{i}",
                arrival_index=i,
            )
        )
    return readings


class TestWindUnitConversion(unittest.TestCase):
    def test_international_knot_factors(self) -> None:
        self.assertAlmostEqual(KNOTS_PER_MPS, 1.9438444924406048, places=12)
        self.assertAlmostEqual(MPS_PER_KNOT, 0.5144444444444445, places=12)
        # 1 m/s -> KNOTS_PER_MPS knots; MPS_PER_KNOT m/s -> exactly 1 knot.
        self.assertAlmostEqual(to_knots(1.0, "m/s"), KNOTS_PER_MPS, places=14)
        self.assertAlmostEqual(to_knots(MPS_PER_KNOT, "m/s"), 1.0, places=12)
        self.assertAlmostEqual(to_knots(KNOTS_PER_MPS, "kt"), KNOTS_PER_MPS, places=12)

    def test_unit_aliases_are_accepted(self) -> None:
        for alias in ("kt", "kts", "knot", "knots", "kn", "nm/h"):
            self.assertEqual(to_knots(12.0, alias), 12.0, alias)
        for alias in ("m/s", "ms", "mps", "meters_per_second", "m·s⁻¹"):
            self.assertAlmostEqual(to_knots(1.0, alias), KNOTS_PER_MPS, places=12, msg=alias)
        self.assertAlmostEqual(to_knots(36.0, "km/h"), 36.0 * (1000.0 / 3600.0) * KNOTS_PER_MPS, places=12)

    def test_unknown_and_non_finite_units_raise_coded_error(self) -> None:
        with self.assertRaises(WindCalibrationError) as ctx:
            to_knots(1.0, "furlong/fortnight")
        self.assertEqual(ctx.exception.code, "UNKNOWN_WIND_UNIT")
        with self.assertRaises(WindCalibrationError):
            calibrate_wind_readings([WindReading(value=float("nan"), unit="kt")])


class TestUnitBiasTranslationInvariance(unittest.TestCase):
    W_TRUE = (8.0, 9.5, 10.2, 9.8, 11.0)

    def test_calibrated_series_recovers_same_wind_across_encodings(self) -> None:
        cfg = CalibrationConfig(declared_bias_kt=0.8)
        r_kt = calibrate_wind_readings(
            _readings_from_wind(self.W_TRUE, 0.8, "kt"), cfg,
            sensor_id="BAY", hull_class="420", max_wind_kt=22.0,
        )
        r_ms = calibrate_wind_readings(
            _readings_from_wind(self.W_TRUE, 0.8, "m/s"), cfg,
            sensor_id="BAY", hull_class="420", max_wind_kt=22.0,
        )
        # Same physical wind shifted by a different installation offset on a
        # second wind vane, with the matching declared bias.
        r_shift = calibrate_wind_readings(
            _readings_from_wind(self.W_TRUE, 2.3, "kt"),
            CalibrationConfig(declared_bias_kt=2.3),
            sensor_id="BAY-2", hull_class="420", max_wind_kt=22.0,
        )
        for result in (r_kt, r_ms, r_shift):
            self.assertEqual(result.stats.count, len(self.W_TRUE))
        for i, w in enumerate(self.W_TRUE):
            self.assertAlmostEqual(r_kt.frames[i].calibrated_kt, w, places=9)
            self.assertAlmostEqual(r_ms.frames[i].calibrated_kt, w, places=8)
            self.assertAlmostEqual(r_shift.frames[i].calibrated_kt, w, places=9)
        self.assertLess(max_result_drift(r_kt, r_ms), 1e-8)
        # Across different installation shifts the *bias parameter* differs by
        # construction; the calibrated wind results must still coincide.
        shift_values = [f.calibrated_kt for f in r_shift.frames]
        kt_values = [f.calibrated_kt for f in r_kt.frames]
        self.assertLess(max(abs(a - b) for a, b in zip(kt_values, shift_values)), 1e-10)
        self.assertEqual(semantic_fingerprint(r_kt), semantic_fingerprint(r_ms))
        self.assertEqual(semantic_fingerprint(r_kt), semantic_fingerprint(r_shift))
        self.assertEqual(
            r_kt.adjudication.decision_code, r_ms.adjudication.decision_code
        )
        self.assertEqual(
            r_kt.adjudication.action, r_shift.adjudication.action
        )

    def test_ranking_order_and_probabilities_invariant_through_real_ranker(self) -> None:
        svc = WindCalibrationService()
        sailor = {
            "sailor_id": "SLR-420-08",
            "hull_class": "420",
            "skill_tier": 3,
            "max_wind_kt": 22.0,
            "request_ts": 1700001800,
            "telemetry_seq": [[12.4, 0.65, 0.8], [13.1, 0.7, 0.9], [12.8, 0.68, 0.85]],
            "valid_mask": [1, 1, 1],
        }
        logits = (2.4, 2.2, 1.9, 2.05, 1.6)
        w = self.W_TRUE

        def run(encoding: str) -> dict:
            candidates = []
            wind_readings = []
            for i, wind in enumerate(w):
                if encoding == "kt":
                    raw_gust = wind + 0.6
                    candidates.append(
                        {"course_id": f"CRS-W{i}", "zone_id": "inner_bay",
                         "beaufort_band": "moderate_b3_b4", "raw_logit": logits[i],
                         "gust_kt": raw_gust, "swell_m": 0.6, "cross_current_kt": 0.8,
                         "window_start_ts": 1, "window_end_ts": 2}
                    )
                    wind_readings.append({"value": raw_gust, "unit": "kt"})
                elif encoding == "m/s":
                    raw_gust = (wind + 0.6) * MS_PER_KT
                    candidates.append(
                        {"course_id": f"CRS-W{i}", "zone_id": "inner_bay",
                         "beaufort_band": "moderate_b3_b4", "raw_logit": logits[i],
                         "gust_kt": raw_gust, "gust_unit": "m/s", "swell_m": 0.6,
                         "cross_current_kt": 0.8, "window_start_ts": 1, "window_end_ts": 2}
                    )
                    wind_readings.append({"value": raw_gust, "unit": "m/s"})
                else:
                    raw_gust = wind + 2.3
                    candidates.append(
                        {"course_id": f"CRS-W{i}", "zone_id": "inner_bay",
                         "beaufort_band": "moderate_b3_b4", "raw_logit": logits[i],
                         "gust_kt": raw_gust, "swell_m": 0.6, "cross_current_kt": 0.8,
                         "window_start_ts": 1, "window_end_ts": 2}
                    )
                    wind_readings.append({"value": raw_gust, "unit": "kt"})
            bias = 2.3 if encoding == "shift" else 0.6
            wind_payload = {"installation_bias_kt": bias, "readings": wind_readings}
            return svc.rank_with_calibration(
                {"sailor": sailor, "candidates": candidates, "wind": wind_payload}
            )

        kt = run("kt")
        ms = run("m/s")
        shift = run("shift")
        self.assertEqual(kt["ordered_course_ids"], ms["ordered_course_ids"])
        self.assertEqual(kt["ordered_course_ids"], shift["ordered_course_ids"])
        self.assertEqual(kt["ordered_course_ids"], ["CRS-W0", "CRS-W1", "CRS-W3", "CRS-W2", "CRS-W4"])
        for a, b in zip(kt["accepted"], ms["accepted"]):
            self.assertAlmostEqual(a["calibrated_prob"], b["calibrated_prob"], places=9)
        for a, b in zip(kt["accepted"], shift["accepted"]):
            self.assertAlmostEqual(a["calibrated_prob"], b["calibrated_prob"], places=12)


class TestChunkAndOrderConsistency(unittest.TestCase):
    def test_chunk_report_all_partitions_and_shuffles_match_batch(self) -> None:
        case = CASES["CASE-YOUTH-OPT-SPIKE-RELEASE"]
        report = chunk_order_invariance_report(case, permutations=10)
        self.assertTrue(report["consistent"], msg=json.dumps(report["variants"], ensure_ascii=False, indent=2))
        self.assertLess(report["max_drift"], 1e-9)
        self.assertTrue(all(v["matches_batch"] for v in report["variants"]))
        self.assertGreaterEqual(len(report["variants"]), 4)

    def test_stateful_session_chunk_ingestion_equals_batch(self) -> None:
        readings = _readings_from_wind(
            (9.0, 9.4, 9.1, 9.8, 10.2, 9.7, 10.5, 10.1), 0.4, "kt"
        )
        config = CalibrationConfig(declared_bias_kt=0.4)
        batch = calibrate_wind_readings(readings, config, hull_class="Laser", max_wind_kt=24.0)
        session = OnlineWindCalibrator(config=config, hull_class="Laser", max_wind_kt=24.0)
        for chunk in (readings[:3], readings[3:6], readings[6:]):
            session.ingest(chunk)
        final = session.finalize()
        self.assertEqual(session.chunk_count, 3)
        self.assertLess(max_result_drift(batch, final), 1e-12)
        self.assertEqual(semantic_fingerprint(batch), semantic_fingerprint(final))
        # Incremental mergeable moments track the canonical RAW stream; the
        # calibrated batch stats are a constant translation of it (same variance).
        snap = session.moment_snapshot()
        raw_canonical = [to_knots(r.value, r.unit) for r in readings]
        raw_ref = compute_wind_moment_stats(raw_canonical)
        self.assertAlmostEqual(snap.mean, raw_ref.mean, places=12)
        self.assertAlmostEqual(snap.variance_unbiased, raw_ref.variance_unbiased, places=10)
        self.assertAlmostEqual(snap.variance_unbiased, batch.stats.variance_unbiased, places=10)

    def test_out_of_order_arrival_preserves_decision_and_spike_identity(self) -> None:
        case = CASES["CASE-YOUTH-OPT-SPIKE-RELEASE"]
        readings = [
            WindReading(
                value=fr["value"], unit=fr["unit"], ts=fr["ts"],
                frame_id=fr["frame_id"], arrival_index=i,
            )
            for i, fr in enumerate(case["readings"])
        ]
        import random

        rng = random.Random(4242)
        shuffled = list(readings)
        rng.shuffle(shuffled)
        session = OnlineWindCalibrator(
            config=CalibrationConfig(declared_bias_kt=case["installation_bias_kt"]),
            sensor_id=case["sensor_id"], sailor_id=case["sailor_id"],
            hull_class=case["hull_class"], max_wind_kt=case["max_wind_kt"],
        )
        session.ingest(shuffled)
        out_of_order = session.finalize()
        batch = WindCalibrationService().calibrate(case)
        self.assertEqual(
            out_of_order.adjudication.decision_code, batch.adjudication.decision_code
        )
        self.assertEqual(
            set(out_of_order.adjudication.spike_frame_ids),
            set(batch.adjudication.spike_frame_ids),
        )
        sorted_ooo = sorted(f.calibrated_kt for f in out_of_order.frames)
        sorted_batch = sorted(f.calibrated_kt for f in batch.frames)
        for a, b in zip(sorted_ooo, sorted_batch):
            self.assertAlmostEqual(a, b, places=8)

    def test_moment_accumulator_parallel_merge_is_associative(self) -> None:
        values = [12.5, 13.1, 12.8, 14.0, 11.9, 13.7, 12.2, 15.1, 13.3]
        reference = compute_wind_moment_stats(values)
        left = MomentAccumulator()
        right = MomentAccumulator()
        for v in values[:4]:
            left.add(v)
        for v in values[4:]:
            right.add(v)
        merged = left.merge(right).snapshot()
        self.assertEqual(merged.count, reference.count)
        self.assertAlmostEqual(merged.mean, reference.mean, places=12)
        self.assertAlmostEqual(merged.m2, reference.m2, places=10)
        self.assertAlmostEqual(merged.variance_unbiased, reference.variance_unbiased, places=10)
        # Merging chunk snapshots in a different grouping gives the same stats.
        a = MomentAccumulator()
        b = MomentAccumulator()
        c = MomentAccumulator()
        for v in values[:2]:
            a.add(v)
        for v in values[2:6]:
            b.add(v)
        for v in values[6:]:
            c.add(v)
        merged2 = a.merge(b).merge(c).snapshot()
        self.assertAlmostEqual(merged2.mean, reference.mean, places=12)
        self.assertAlmostEqual(merged2.variance_unbiased, reference.variance_unbiased, places=10)

    def test_reference_ols_calibration_is_chunk_merge_invariant(self) -> None:
        # Sensor canonical raw x = 1.3 * true_w + 0.7 (gain error + bias).
        true_w = [8.0, 9.0, 10.0, 11.0, 12.0, 13.0]
        payload = {
            "sensor_id": "CAL-REF",
            "hull_class": "Laser",
            "max_wind_kt": 24.0,
            "readings": [
                {"value": 1.3 * w + 0.7, "unit": "kt", "reference_kt": w, "ts": 1000 + i}
                for i, w in enumerate(true_w)
            ],
            "chunks": [
                [{"value": 1.3 * w + 0.7, "unit": "kt", "reference_kt": w} for w in true_w[:2]],
                [{"value": 1.3 * w + 0.7, "unit": "kt", "reference_kt": w} for w in true_w[2:4]],
                [{"value": 1.3 * w + 0.7, "unit": "kt", "reference_kt": w} for w in true_w[4:]],
            ],
        }
        report = chunk_order_invariance_report(payload, permutations=4)
        self.assertTrue(report["consistent"], msg=json.dumps(report, ensure_ascii=False)[:800])
        batch = WindCalibrationService().calibrate(payload)
        self.assertEqual(batch.model.source, "WIND_CALIB_REFERENCE_OLS")
        self.assertAlmostEqual(batch.model.gain, 1.3, places=9)
        self.assertAlmostEqual(batch.model.bias_kt, 0.7, places=9)
        for i, w in enumerate(true_w):
            self.assertAlmostEqual(batch.frames[i].calibrated_kt, w, places=9)
        for variant in report["variants"]:
            self.assertAlmostEqual(variant["bias_kt"], 0.7, places=8)
            self.assertAlmostEqual(variant["gain"], 1.3, places=8)


class TestUnbiasedSmallSampleConvention(unittest.TestCase):
    def test_bessel_ddof1_variance_and_flag(self) -> None:
        result = calibrate_wind_readings(
            [WindReading(value=v, unit="kt") for v in (10.0, 12.0, 14.0)],
            CalibrationConfig(),
            hull_class="Optimist",
        )
        stats = result.stats
        self.assertEqual(stats.count, 3)
        self.assertAlmostEqual(stats.mean, 12.0, places=12)
        self.assertAlmostEqual(stats.variance_population, 8.0 / 3.0, places=12)
        self.assertAlmostEqual(stats.variance_unbiased, 4.0, places=12)
        self.assertAlmostEqual(stats.std_unbiased, 2.0, places=12)
        self.assertIn("WIND_SMALL_SAMPLE_UNBIASED", result.diagnostic_flags)

    def test_single_frame_has_zero_unbiased_variance_not_nan(self) -> None:
        result = calibrate_wind_readings(
            [WindReading(value=12.5, unit="kt")], CalibrationConfig(), hull_class="Optimist"
        )
        self.assertEqual(result.stats.count, 1)
        self.assertEqual(result.stats.variance_unbiased, 0.0)
        self.assertTrue(math.isfinite(result.stats.std_unbiased))


class TestGustAdjudicationScenarios(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = WindCalibrationService()

    def test_youth_spike_is_released_with_full_basis(self) -> None:
        case = CASES["CASE-YOUTH-OPT-SPIKE-RELEASE"]
        result = self.svc.calibrate(case)
        dec = result.adjudication
        self.assertEqual(dec.action, "RELEASE_CLEAR")
        self.assertEqual(dec.decision_code, "RELEASE_SPARSE_YOUTH_UNBIASED_GUARD")
        self.assertEqual(dec.spike_arrival_indexes, (5,))
        self.assertTrue(dec.is_youth_fleet)
        self.assertLess(dec.effective_gust_kt, dec.thresholds_kt["warn_kt"])
        self.assertTrue(dec.watch_advisory)
        self.assertGreaterEqual(len(dec.basis), 2)
        self.assertTrue(dec.decision_id.startswith("DEC-"))
        trace_rules = {t["rule"]: t["fired"] for t in dec.rule_trace}
        self.assertTrue(trace_rules["spike_quarantine"])
        self.assertFalse(trace_rules["multi_frame_confirmation"])
        # Deterministic adjudication idempotency.
        again = self.svc.calibrate(case)
        self.assertEqual(again.adjudication.decision_id, dec.decision_id)
        self.assertEqual(again.fingerprint, result.fingerprint)

    def test_confirmed_youth_gust_issues_timely_warning(self) -> None:
        case = CASES["CASE-YOUTH-OPT-GUST-CONFIRMED-WARN"]
        dec = self.svc.calibrate(case).adjudication
        self.assertEqual(dec.action, "GUST_WARN")
        self.assertEqual(dec.decision_code, "GUST_WARN_MULTI_FRAME_CONFIRMED")
        self.assertTrue(dec.confirmed)
        self.assertGreaterEqual(dec.elevated_frame_count, 2)
        self.assertEqual(dec.spike_arrival_indexes, ())
        self.assertTrue(any("保预警" in line for line in dec.basis))

    def test_extreme_squall_ramp_issues_extreme_warning(self) -> None:
        case = CASES["CASE-470-EXTREME-SQUALL-WARN"]
        dec = self.svc.calibrate(case).adjudication
        self.assertEqual(dec.action, "GUST_WARN")
        self.assertEqual(dec.decision_code, "GUST_WARN_EXTREME_ENVELOPE")
        self.assertGreaterEqual(dec.effective_gust_kt, dec.thresholds_kt["extreme_kt"])

    def test_invariance_twins_agree_on_decision_and_calibration(self) -> None:
        ids = [
            "CASE-INVARIANCE-KT-BIAS06",
            "CASE-INVARIANCE-MS-BIAS06",
            "CASE-INVARIANCE-SHIFT-BIAS23",
        ]
        results = {cid: self.svc.calibrate(CASES[cid]) for cid in ids}
        codes = {r.adjudication.decision_code for r in results.values()}
        self.assertEqual(len(codes), 1, codes)
        # The sample m/s values were rounded to 4 decimals, so allow a small
        # conversion residual; order and decision must be identical.
        base_values = [f.calibrated_kt for f in results[ids[0]].frames]
        for cid in ids[1:]:
            other_values = [f.calibrated_kt for f in results[cid].frames]
            self.assertEqual(len(other_values), len(base_values))
            self.assertLess(
                max(abs(a - b) for a, b in zip(base_values, other_values)), 2e-4, cid
            )


class TestWindHttpCliAndPersistence(unittest.TestCase):
    def test_http_calibrate_alias_routes_and_decision_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "wind.sqlite"
            case_spike = CASES["CASE-YOUTH-OPT-SPIKE-RELEASE"]
            code, resp = dispatch(
                "POST", "/api/wind/calibrate", case_spike,
                db_path=db_path, policy_path=POLICY_PATH,
            )
            self.assertEqual(code, 200, resp)
            self.assertEqual(resp["adjudication"]["action"], "RELEASE_CLEAR")
            self.assertTrue(resp["persisted_decision_id"])

            code, alias_resp = dispatch(
                "POST", "/api/bay-wind/calibrate", CASES["CASE-YOUTH-OPT-GUST-CONFIRMED-WARN"],
                db_path=db_path, policy_path=POLICY_PATH,
            )
            self.assertEqual(code, 200, alias_resp)
            self.assertEqual(alias_resp["adjudication"]["action"], "GUST_WARN")

            code, listing = dispatch(
                "GET", "/api/wind/decisions?limit=20", None,
                db_path=db_path, policy_path=POLICY_PATH,
            )
            self.assertEqual(code, 200)
            self.assertGreaterEqual(listing["total"], 2)
            codes = {row["decision_code"] for row in listing["decisions"]}
            self.assertIn("RELEASE_SPARSE_YOUTH_UNBIASED_GUARD", codes)
            self.assertIn("GUST_WARN_MULTI_FRAME_CONFIRMED", codes)
            evidence_blob = json.dumps(listing["decisions"], ensure_ascii=False)
            self.assertIn("basis", evidence_blob)

            # Unknown unit is a coded 400, not a generic 500.
            code, bad = dispatch(
                "POST", "/api/wind/calibrate",
                {"readings": [{"value": 1.0, "unit": "parsec"}]},
                db_path=db_path, policy_path=POLICY_PATH,
            )
            self.assertEqual(code, 400)
            self.assertEqual(bad["error"], "UNKNOWN_WIND_UNIT")

    def test_http_chunked_session_accumulates_across_dispatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "session.sqlite"
            case = CASES["CASE-YOUTH-OPT-SPIKE-RELEASE"]
            code, opened = dispatch(
                "POST", "/api/wind/calibrate",
                {"session_id": "HTTP-SES-1", "open_session": True,
                 "sensor_id": case["sensor_id"], "sailor_id": case["sailor_id"],
                 "hull_class": case["hull_class"], "max_wind_kt": case["max_wind_kt"],
                 "installation_bias_kt": case["installation_bias_kt"]},
                db_path=db_path, policy_path=POLICY_PATH,
            )
            self.assertEqual(code, 200, opened)
            self.assertEqual(opened["session_id"], "HTTP-SES-1")
            for chunk in case["chunks"]:
                code, ingested = dispatch(
                    "POST", "/api/wind/calibrate",
                    {"session_id": "HTTP-SES-1", "chunk": chunk},
                    db_path=db_path, policy_path=POLICY_PATH,
                )
                self.assertEqual(code, 200, ingested)
            self.assertEqual(ingested["chunk_count"], 3)
            code, finalized = dispatch(
                "POST", "/api/wind/calibrate/finalize",
                {"session_id": "HTTP-SES-1"},
                db_path=db_path, policy_path=POLICY_PATH,
            )
            self.assertEqual(code, 200, finalized)
            self.assertEqual(
                finalized["result"]["adjudication"]["decision_code"],
                "RELEASE_SPARSE_YOUTH_UNBIASED_GUARD",
            )

    def test_http_wind_rank_bridge_returns_ordering(self) -> None:
        payload = {
            "sailor": {
                "sailor_id": "SLR-420-08", "hull_class": "420", "skill_tier": 3,
                "max_wind_kt": 22.0, "request_ts": 1700001800,
                "telemetry_seq": [[12.4, 0.65, 0.8]], "valid_mask": [1],
            },
            "candidates": [
                {"course_id": "C1", "zone_id": "inner_bay", "beaufort_band": "moderate_b3_b4",
                 "raw_logit": 2.4, "gust_kt": 12.0, "swell_m": 0.6, "cross_current_kt": 0.8,
                 "window_start_ts": 1, "window_end_ts": 2},
                {"course_id": "C2", "zone_id": "inner_bay", "beaufort_band": "moderate_b3_b4",
                 "raw_logit": 2.2, "gust_kt": 13.0, "swell_m": 0.7, "cross_current_kt": 0.9,
                 "window_start_ts": 1, "window_end_ts": 2},
            ],
            "readings": [{"value": 12.0, "unit": "kt"}, {"value": 13.0, "unit": "kt"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            code, resp = dispatch(
                "POST", "/api/wind/rank", payload,
                db_path=Path(tmp) / "rank.sqlite", policy_path=POLICY_PATH,
            )
        self.assertEqual(code, 200, resp)
        self.assertEqual(resp["ordered_course_ids"], ["C1", "C2"])
        self.assertIn("wind_calibration", resp)
        self.assertIn("decision_basis", resp)

    def test_gust_norm_applies_unit_and_bias_before_welford(self) -> None:
        mixed = {
            "sailor_id": "NORM-X",
            "telemetry_seq": [
                [8.5, 0.6, 0.8],
                [9.0, 0.7, 0.9],
                [4.7843333333, 0.68, 0.85],
            ],
            "valid_mask": [1, 1, 1],
            "wind_units": ["kt", "kt", "m/s"],
            "installation_bias_kt": 1.1,
        }
        canonical = {
            "sailor_id": "NORM-X",
            "telemetry_seq": [[7.4, 0.6, 0.8], [7.9, 0.7, 0.9], [8.2, 0.68, 0.85]],
            "valid_mask": [1, 1, 1],
        }
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "norm.sqlite"
            code_m, r_mixed = dispatch("POST", "/api/gust/norm", mixed, db_path=db_path, policy_path=POLICY_PATH)
            code_c, r_canon = dispatch("POST", "/api/gust/norm", canonical, db_path=db_path, policy_path=POLICY_PATH)
        self.assertEqual(code_m, 200, r_mixed)
        self.assertEqual(code_c, 200, r_canon)
        calibrated = r_mixed["wind_calibration"]["calibrated_gust_kt"]
        self.assertAlmostEqual(calibrated[0], 7.4, places=6)
        self.assertAlmostEqual(calibrated[1], 7.9, places=6)
        self.assertAlmostEqual(calibrated[2], 8.2, places=5)
        # Welford gust-channel stats agree after canonicalization.
        mixed_gust_stats = r_mixed["channel_stats"][0]
        canon_gust_stats = r_canon["channel_stats"][0]
        self.assertAlmostEqual(mixed_gust_stats["mean"], canon_gust_stats["mean"], places=5)
        self.assertAlmostEqual(mixed_gust_stats["std"], canon_gust_stats["std"], places=5)

    def test_cli_calibrate_wind_sample_batch(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["calibrate-wind", "--input", str(SAMPLE_PATH)])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["mode"], "wind-calibration-batch")
        self.assertEqual(out["case_count"], 6)
        self.assertTrue(out["all_invariant"])
        actions = {c["case_id"]: c["decision_action"] for c in out["cases"]}
        codes = {c["case_id"]: c["decision_code"] for c in out["cases"]}
        self.assertEqual(actions["CASE-YOUTH-OPT-SPIKE-RELEASE"], "RELEASE_CLEAR")
        self.assertEqual(
            codes["CASE-YOUTH-OPT-SPIKE-RELEASE"], "RELEASE_SPARSE_YOUTH_UNBIASED_GUARD"
        )
        self.assertEqual(actions["CASE-YOUTH-OPT-GUST-CONFIRMED-WARN"], "GUST_WARN")
        self.assertEqual(actions["CASE-470-EXTREME-SQUALL-WARN"], "GUST_WARN")
        self.assertTrue(all(c["invariance_consistent"] for c in out["cases"]))

    def test_cli_wind_demo_and_demo_entry_include_wind_block(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["wind-demo"])
        self.assertEqual(rc, 0)
        demo_out = json.loads(buf.getvalue())
        self.assertEqual(demo_out["case_count"], 6)

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = cli_main(["demo"])
        self.assertEqual(rc2, 0)
        full_demo = json.loads(buf2.getvalue())
        wind_block = full_demo["wind_calibration_demo"]
        self.assertEqual(wind_block["case_count"], 6)
        self.assertTrue(wind_block["all_invariant"])

    def test_alias_packages_reexport_same_facade(self) -> None:
        from sailing_dinghy_rank.bay_mouth_wind.service import WindCalibrationService as BayAlias
        from sailing_dinghy_rank.wind_unit_calibration import WindCalibrationService as UnitAlias
        from sailing_dinghy_rank.wind_calibration import WindCalibrationService as Canonical

        self.assertIs(BayAlias, Canonical)
        self.assertIs(UnitAlias, Canonical)


class TestPipelineWindIntegration(unittest.TestCase):
    def test_pipeline_attaches_and_persists_wind_decision_without_regression(self) -> None:
        nominal = json.loads(SAMPLE_PATH.parent.joinpath("harbor_courses_nominal.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            pipe = DinghyRankingPipeline(
                db_path=Path(tmp) / "pipeline.sqlite", policy_path=POLICY_PATH
            )
            res = pipe.run_course_ranking(
                nominal["sailor"],
                nominal["candidates"],
                wind_calibration_payload=CASES["CASE-YOUTH-OPT-SPIKE-RELEASE"],
            )
            self.assertEqual(res["quota_sum"], 10)
            self.assertIsNotNone(res["wind_calibration"])
            self.assertEqual(res["wind_decision"]["action"], "RELEASE_CLEAR")
            self.assertEqual(
                res["wind_decision"]["decision_code"],
                "RELEASE_SPARSE_YOUTH_UNBIASED_GUARD",
            )
            decisions = pipe.store.list_wind_calibration_decisions()
            self.assertTrue(
                any(d["decision_code"] == "RELEASE_SPARSE_YOUTH_UNBIASED_GUARD" for d in decisions)
            )
            # Original ranking audit still recorded.
            self.assertIsNotNone(res["journal_entry_id"])


if __name__ == "__main__":
    unittest.main()
