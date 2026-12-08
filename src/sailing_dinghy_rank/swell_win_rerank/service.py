"""Half-open interval [start, end) swell hazard filtering and policy hash invalidation."""

from __future__ import annotations

from typing import Sequence

from ..beaufort_div_mixer.contracts import MixedCourseSlot
from ..regatta_policy_vault.contracts import PolicySnapshot, SwellRestrictionWindow
from .contracts import (
    RerankedCourseSlot,
    StaleRerankPolicyError,
    SwellRerankReport,
    WindowBlockedCourse,
)


def half_open_windows_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    """Return True iff half-open intervals [start_a, end_a) and [start_b, end_b) intersect."""
    if end_a <= start_a or end_b <= start_b:
        return False
    return max(start_a, start_b) < min(end_a, end_b)


def point_in_half_open_window(ts: int, start_ts: int, end_ts: int) -> bool:
    """Return True iff ts lies inside half-open [start_ts, end_ts)."""
    if end_ts <= start_ts:
        return False
    return start_ts <= ts < end_ts


def find_first_restriction_conflict(
    zone_id: str,
    slot_start: int,
    slot_end: int,
    restrictions: Sequence[SwellRestrictionWindow],
) -> SwellRestrictionWindow | None:
    for win in restrictions:
        if win.zone_id != zone_id:
            continue
        if half_open_windows_overlap(slot_start, slot_end, win.start_ts, win.end_ts):
            return win
    return None


def validate_partition_continuity(windows: Sequence[tuple[int, int]]) -> tuple[bool, int]:
    """Verify adjacent half-open windows sum cleanly without double-counting endpoints."""
    if not windows:
        return True, 0
    ordered = sorted(windows, key=lambda w: (w[0], w[1]))
    total_span = 0
    prev_end: int | None = None
    for s, e in ordered:
        if e < s:
            return False, 0
        if prev_end is not None and s < prev_end:
            return False, 0
        total_span += e - s
        prev_end = e
    return True, total_span


class SwellWindowReranker:
    """Filters courses intersecting half-open swell restriction windows and verifies policy hash."""

    def __init__(self, cached_config_hash: str = "") -> None:
        self._cached_config_hash = cached_config_hash
        self._cached_windows: tuple[SwellRestrictionWindow, ...] = ()
        self._hydrated = False
        self.invalidation_count = 0

    def sync_policy(self, policy: PolicySnapshot, allow_refresh: bool = True) -> bool:
        if self._cached_config_hash and self._cached_config_hash != policy.config_hash:
            if not allow_refresh:
                raise StaleRerankPolicyError(self._cached_config_hash, policy.config_hash)
            self._cached_config_hash = policy.config_hash
            self._cached_windows = policy.restricted_swell_windows
            self._hydrated = True
            self.invalidation_count += 1
            return True
        if not self._cached_config_hash or not self._hydrated:
            self._cached_config_hash = policy.config_hash
            self._cached_windows = policy.restricted_swell_windows
            self._hydrated = True
            return not self._hydrated
        return False

    def rerank(
        self,
        mixed_slots: Sequence[MixedCourseSlot],
        request_ts: int,
        policy: PolicySnapshot,
        strict_cache_check: bool = False,
    ) -> SwellRerankReport:
        invalidated = self.sync_policy(policy, allow_refresh=not strict_cache_check)
        approved: list[RerankedCourseSlot] = []
        blocked: list[WindowBlockedCourse] = []

        for slot in mixed_slots:
            # Verify request timestamp is inside course launch window [start, end) or before end
            if slot.window_end_ts <= request_ts:
                blocked.append(
                    WindowBlockedCourse(
                        course_id=slot.course_id,
                        zone_id=slot.zone_id,
                        beaufort_band=slot.beaufort_band,
                        window_start_ts=slot.window_start_ts,
                        window_end_ts=slot.window_end_ts,
                        conflict_window_start=slot.window_start_ts,
                        conflict_window_end=slot.window_end_ts,
                        reason_code="COURSE_WINDOW_EXPIRED",
                    )
                )
                continue

            conflict = find_first_restriction_conflict(
                zone_id=slot.zone_id,
                slot_start=max(request_ts, slot.window_start_ts),
                slot_end=slot.window_end_ts,
                restrictions=self._cached_windows,
            )
            if conflict is not None:
                blocked.append(
                    WindowBlockedCourse(
                        course_id=slot.course_id,
                        zone_id=slot.zone_id,
                        beaufort_band=slot.beaufort_band,
                        window_start_ts=slot.window_start_ts,
                        window_end_ts=slot.window_end_ts,
                        conflict_window_start=conflict.start_ts,
                        conflict_window_end=conflict.end_ts,
                        reason_code=f"SWELL_WINDOW_CONFLICT:{conflict.reason}",
                    )
                )
                continue

            margin = slot.window_end_ts - max(request_ts, slot.window_start_ts)
            approved.append(
                RerankedCourseSlot(
                    final_rank=len(approved) + 1,
                    course_id=slot.course_id,
                    zone_id=slot.zone_id,
                    beaufort_band=slot.beaufort_band,
                    calibrated_prob=slot.calibrated_prob,
                    window_start_ts=slot.window_start_ts,
                    window_end_ts=slot.window_end_ts,
                    relevance=slot.relevance,
                    time_margin_sec=margin,
                )
            )

        status = "OK" if approved else "ALL_SLOTS_BLOCKED_BY_SWELL"
        return SwellRerankReport(
            policy_version=policy.version,
            config_hash=policy.config_hash,
            request_ts=request_ts,
            cache_invalidated=invalidated,
            approved_slots=tuple(approved),
            blocked_slots=tuple(blocked),
            status_code=status,
        )
