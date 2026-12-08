import unittest

from sailing_dinghy_rank.beaufort_div_mixer import (
    BeaufortDiversityMixer,
    allocate_largest_remainder_quotas,
)
from sailing_dinghy_rank.course_safety_ranker.contracts import CourseScoreItem
from sailing_dinghy_rank.regatta_policy_vault import RegattaPolicyVault
from sailing_dinghy_rank.regatta_store import RegattaStore


def _make_score_item(cid: str, band: str, prob: float) -> CourseScoreItem:
    return CourseScoreItem(
        course_id=cid,
        zone_id="inner_bay",
        beaufort_band=band,
        raw_logit=prob * 5.0,
        calibrated_logit=prob * 4.0,
        calibrated_prob=prob,
        free_energy=-1.5,
        is_ood=False,
        rejection_reason="ACCEPTED",
        window_start_ts=1700001800,
        window_end_ts=1700005400,
        relevance=2,
    )


class TestBeaufortDivMixer(unittest.TestCase):
    def setUp(self) -> None:
        self.store = RegattaStore(":memory:")
        self.policy = RegattaPolicyVault(self.store).active_policy()
        self.mixer = BeaufortDiversityMixer()

    def test_largest_remainder_quota_conservation(self) -> None:
        # Weights 1/3, 1/3, 1/3 across 10 slots: naive round() gives 3+3+3=9 (!=10)
        weights = {"light_b1_b2": 1 / 3, "moderate_b3_b4": 1 / 3, "fresh_b5_b6": 1 / 3}
        naive_sum = sum(round(10 * w) for w in weights.values())
        self.assertEqual(naive_sum, 9)

        allocs = allocate_largest_remainder_quotas(weights, total_slots=10)
        self.assertEqual(sum(a.allocated_slots for a in allocs), 10)
        self.assertEqual(sorted(a.allocated_slots for a in allocs), [3, 3, 4])

    def test_quota_conservation_across_odd_budgets(self) -> None:
        weights = {"light_b1_b2": 0.25, "moderate_b3_b4": 0.45, "fresh_b5_b6": 0.30}
        for budget in (1, 3, 7, 10, 13, 19):
            allocs = allocate_largest_remainder_quotas(weights, total_slots=budget)
            self.assertEqual(sum(a.allocated_slots for a in allocs), budget)

    def test_sliding_window_disperses_dominant_wind_band(self) -> None:
        candidates = [
            _make_score_item("M-1", "moderate_b3_b4", 0.90),
            _make_score_item("M-2", "moderate_b3_b4", 0.88),
            _make_score_item("M-3", "moderate_b3_b4", 0.85),
            _make_score_item("L-1", "light_b1_b2", 0.72),
            _make_score_item("F-1", "fresh_b5_b6", 0.70),
        ]
        res = self.mixer.mix(candidates, self.policy, budget_override=5)
        self.assertEqual(res.max_consecutive_run, 1)
        self.assertEqual(res.allocated_sum, 5)
        bands = [s.beaufort_band for s in res.ordered_slots]
        self.assertNotEqual(bands[:2], ["moderate_b3_b4", "moderate_b3_b4"])

    def test_zero_budget_returns_zero_slots_without_error(self) -> None:
        allocs = allocate_largest_remainder_quotas({"light_b1_b2": 0.5, "fresh_b5_b6": 0.5}, total_slots=0)
        self.assertEqual(sum(a.allocated_slots for a in allocs), 0)

    def test_empty_candidates_returns_explicit_empty_code(self) -> None:
        res = self.mixer.mix([], self.policy, budget_override=6)
        self.assertEqual(res.status_code, "EMPTY_MIX_INPUT")
        self.assertEqual(res.allocated_sum, 6)

    def test_invalid_weights_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            allocate_largest_remainder_quotas({"light_b1_b2": 0.0, "fresh_b5_b6": 0.0}, total_slots=5)
