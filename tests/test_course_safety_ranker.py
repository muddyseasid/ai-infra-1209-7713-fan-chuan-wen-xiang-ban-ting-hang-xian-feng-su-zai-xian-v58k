import math
import unittest

from sailing_dinghy_rank.course_safety_ranker import (
    CourseSafetyRanker,
    StalePolicyCacheError,
    compute_free_energy_score,
    shifted_log_sum_exp,
    shifted_softmax,
)
from sailing_dinghy_rank.course_safety_ranker.service import (
    compute_ece,
    high_precision_softmax_reference,
)
from sailing_dinghy_rank.regatta_policy_vault import RegattaPolicyVault
from sailing_dinghy_rank.regatta_store import RegattaStore
from sailing_dinghy_rank.sailor_ctx_prep import CourseCandidateInput, SailorRequestContext


class TestCourseSafetyRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.store = RegattaStore(":memory:")
        self.vault = RegattaPolicyVault(self.store)
        self.policy = self.vault.active_policy()
        self.sailor = SailorRequestContext(
            sailor_id="SLR-420-1",
            hull_class="420",
            skill_tier=3,
            max_wind_kt=23.0,
            request_ts=1700001800,
            telemetry_seq=((13.0, 0.7, 0.8),),
            valid_mask=(1,),
        )

    def test_extreme_logits_shifted_softmax_matches_decimal_oracle(self) -> None:
        # Naive exp(800) overflows in IEEE-754 float64
        with self.assertRaises(OverflowError):
            _ = math.exp(800.0)
        extreme = [800.0, 799.2, -800.0, 795.5]
        probs = shifted_softmax(extreme, temperature=1.2)
        oracle = high_precision_softmax_reference(extreme, temperature=1.2)
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        for p, o in zip(probs, oracle):
            self.assertTrue(math.isfinite(p))
            self.assertLess(abs(p - o), 1e-9)

    def test_shifted_log_sum_exp_handles_negative_extremes(self) -> None:
        lse = shifted_log_sum_exp([-500.0, -501.0, -502.0], temperature=1.0)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, -500.0 + math.log(1.0 + math.exp(-1.0) + math.exp(-2.0)), places=10)

    def test_temperature_calibration_reduces_ece(self) -> None:
        raw_logits = [3.8, 3.5, 3.1, -3.2, 2.9, -2.8]
        labels = [1, 0, 1, 0, 0, 1]
        uncal_probs = shifted_softmax(raw_logits, temperature=0.35)
        cal_probs = shifted_softmax(raw_logits, temperature=2.5)
        ece_uncal = compute_ece(uncal_probs, labels, n_bins=5)
        ece_cal = compute_ece(cal_probs, labels, n_bins=5)
        self.assertLess(ece_cal, ece_uncal)

    def test_ood_squall_candidate_rejected_explicitly(self) -> None:
        cands = [
            CourseCandidateInput("C-SAFE", "inner_bay", "moderate_b3_b4", 2.0, 13.5, 0.7, 0.8, 1700001800, 1700005400, 2),
            CourseCandidateInput("C-GALE", "deep_offshore", "fresh_b5_b6", 4.5, 65.0, 5.8, 4.4, 1700001800, 1700005400, 0),
        ]
        ranker = CourseSafetyRanker()
        out = ranker.rank_candidates(self.sailor, cands, self.policy)
        self.assertEqual([c.course_id for c in out.accepted_courses], ["C-SAFE"])
        self.assertEqual([c.course_id for c in out.rejected_courses], ["C-GALE"])
        self.assertEqual(out.rejected_courses[0].rejection_reason, "OOD_SQUALL_REJECT")

    def test_stale_policy_hash_raises_when_strict_cache_enabled(self) -> None:
        ranker = CourseSafetyRanker(bound_config_hash="0000deadbeef0000")
        cands = [
            CourseCandidateInput("C-1", "inner_bay", "moderate_b3_b4", 1.5, 12.0, 0.6, 0.6, 1700001800, 1700005400, 1),
        ]
        with self.assertRaises(StalePolicyCacheError) as ctx:
            ranker.rank_candidates(self.sailor, cands, self.policy, strict_cache_check=True)
        self.assertEqual(ctx.exception.code, "POLICY_HASH_MISMATCH")

    def test_free_energy_monotonic_with_logit_scale(self) -> None:
        fe_low = compute_free_energy_score([1.0, 0.5], temperature=1.4)
        fe_high = compute_free_energy_score([5.0, 4.5], temperature=1.4)
        self.assertLess(fe_high, fe_low)
