"""Contracts for half-open swell window filtering and time-constrained reranking."""

from __future__ import annotations

from dataclasses import dataclass


class StaleRerankPolicyError(RuntimeError):
    """Raised when swell reranker holds a stale config_hash relative to active policy."""

    def __init__(self, cached_hash: str, active_hash: str) -> None:
        self.code = "POLICY_HASH_MISMATCH"
        self.cached_hash = cached_hash
        self.active_hash = active_hash
        super().__init__(
            f"POLICY_HASH_MISMATCH: swell_win_rerank cached={cached_hash}, active={active_hash}"
        )


@dataclass(frozen=True)
class RerankedCourseSlot:
    final_rank: int
    course_id: str
    zone_id: str
    beaufort_band: str
    calibrated_prob: float
    window_start_ts: int
    window_end_ts: int
    relevance: int
    time_margin_sec: int


@dataclass(frozen=True)
class WindowBlockedCourse:
    course_id: str
    zone_id: str
    beaufort_band: str
    window_start_ts: int
    window_end_ts: int
    conflict_window_start: int
    conflict_window_end: int
    reason_code: str


@dataclass(frozen=True)
class SwellRerankReport:
    policy_version: int
    config_hash: str
    request_ts: int
    cache_invalidated: bool
    approved_slots: tuple[RerankedCourseSlot, ...]
    blocked_slots: tuple[WindowBlockedCourse, ...]
    status_code: str
