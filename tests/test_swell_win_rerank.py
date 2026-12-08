import unittest

from sailing_dinghy_rank.beaufort_div_mixer.contracts import MixedCourseSlot
from sailing_dinghy_rank.regatta_policy_vault import RegattaPolicyVault
from sailing_dinghy_rank.regatta_policy_vault.contracts import SwellRestrictionWindow
from sailing_dinghy_rank.regatta_store import RegattaStore
from sailing_dinghy_rank.swell_win_rerank import (
    StaleRerankPolicyError,
    SwellWindowReranker,
    half_open_windows_overlap,
    point_in_half_open_window,
)
from sailing_dinghy_rank.swell_win_rerank.service import validate_partition_continuity


def _slot(cid: str, zone: str, start_ts: int, end_ts: int, pos: int = 1) -> MixedCourseSlot:
    return MixedCourseSlot(
        position=pos,
        course_id=cid,
        zone_id=zone,
        beaufort_band="moderate_b3_b4",
        calibrated_prob=0.8,
        window_start_ts=start_ts,
        window_end_ts=end_ts,
        relevance=2,
        dispersal_penalty_applied=False,
    )


class TestSwellWinRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.store = RegattaStore(":memory:")
        self.vault = RegattaPolicyVault(self.store)
        self.policy = self.vault.publish_from_dict(
            {
                "expected_version": 1,
                "restricted_swell_windows": [
                    {"zone_id": "outer_reef", "start_ts": 1000, "end_ts": 2000, "reason": "EBB_SHOAL"},
                ],
            }
        )

    def test_half_open_boundary_endpoints(self) -> None:
        # [1000, 2000) includes 1000 and excludes 2000; adjacent [2000, 3000) does not overlap
        self.assertTrue(point_in_half_open_window(1000, 1000, 2000))
        self.assertFalse(point_in_half_open_window(2000, 1000, 2000))
        self.assertFalse(half_open_windows_overlap(1000, 2000, 2000, 3000))
        self.assertTrue(half_open_windows_overlap(1000, 2001, 2000, 3000))

    def test_adjacent_partition_sum_no_double_counting(self) -> None:
        ok, total = validate_partition_continuity([(0, 1000), (1000, 2500), (2500, 4000)])
        self.assertTrue(ok)
        self.assertEqual(total, 4000)

    def test_adjacent_slot_at_restriction_end_passes(self) -> None:
        reranker = SwellWindowReranker()
        slots = [
            _slot("C-BLOCKED", "outer_reef", 1500, 2500, 1),
            _slot("C-ADJACENT-SAFE", "outer_reef", 2000, 3000, 2),
        ]
        rep = reranker.rerank(slots, request_ts=1500, policy=self.policy)
        self.assertEqual([s.course_id for s in rep.approved_slots], ["C-ADJACENT-SAFE"])
        self.assertEqual([b.course_id for b in rep.blocked_slots], ["C-BLOCKED"])
        self.assertIn("SWELL_WINDOW_CONFLICT:EBB_SHOAL", rep.blocked_slots[0].reason_code)

    def test_expired_course_window_blocked(self) -> None:
        reranker = SwellWindowReranker()
        slots = [_slot("C-PAST", "inner_bay", 500, 1000, 1)]
        rep = reranker.rerank(slots, request_ts=1000, policy=self.policy)
        self.assertEqual(rep.status_code, "ALL_SLOTS_BLOCKED_BY_SWELL")
        self.assertEqual(rep.blocked_slots[0].reason_code, "COURSE_WINDOW_EXPIRED")

    def test_stale_cache_hash_raises_when_strict(self) -> None:
        reranker = SwellWindowReranker(cached_config_hash="stale_old_hash")
        slots = [_slot("C-OK", "inner_bay", 2000, 3000, 1)]
        with self.assertRaises(StaleRerankPolicyError) as ctx:
            reranker.rerank(slots, request_ts=2000, policy=self.policy, strict_cache_check=True)
        self.assertEqual(ctx.exception.code, "POLICY_HASH_MISMATCH")

    def test_policy_hash_rotation_invalidates_and_reloads(self) -> None:
        reranker = SwellWindowReranker()
        slots = [_slot("C-SOUTH", "south_point", 2000, 3000, 1)]
        rep1 = reranker.rerank(slots, request_ts=2000, policy=self.policy)
        self.assertEqual(len(rep1.approved_slots), 1)
        new_pol = self.vault.publish_from_dict(
            {
                "expected_version": self.policy.version,
                "restricted_swell_windows": [
                    {"zone_id": "south_point", "start_ts": 2000, "end_ts": 3000, "reason": "SQUALL"},
                ],
            }
        )
        rep2 = reranker.rerank(slots, request_ts=2000, policy=new_pol)
        self.assertTrue(rep2.cache_invalidated)
        self.assertEqual(len(rep2.approved_slots), 0)
        self.assertEqual(reranker.invalidation_count, 1)
