"""Contracts for calibrated course safety ranking and OOD rejection."""

from __future__ import annotations

from dataclasses import dataclass


class StalePolicyCacheError(RuntimeError):
    """Raised when cached scorer calibration does not match the active policy config_hash."""

    def __init__(self, expected_hash: str, cached_hash: str) -> None:
        self.code = "POLICY_HASH_MISMATCH"
        self.expected_hash = expected_hash
        self.cached_hash = cached_hash
        super().__init__(
            f"POLICY_HASH_MISMATCH: course_safety_ranker cached={cached_hash}, active={expected_hash}"
        )


@dataclass(frozen=True)
class OODTelemetryProbe:
    gust_kt: float
    swell_m: float
    cross_current_kt: float
    free_energy: float
    mahalanobis_distance: float
    is_ood: bool
    reason_code: str


@dataclass(frozen=True)
class CourseScoreItem:
    course_id: str
    zone_id: str
    beaufort_band: str
    raw_logit: float
    calibrated_logit: float
    calibrated_prob: float
    free_energy: float
    is_ood: bool
    rejection_reason: str
    window_start_ts: int
    window_end_ts: int
    relevance: int = 0


@dataclass(frozen=True)
class CourseRankOutput:
    sailor_id: str
    policy_version: int
    config_hash: str
    accepted_courses: tuple[CourseScoreItem, ...]
    rejected_courses: tuple[CourseScoreItem, ...]
    cache_recomputed: bool
    status_code: str
