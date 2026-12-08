"""Contracts for Beaufort wind-band diversity mixing and conserved slot quotas."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BandQuotaAllocation:
    band: str
    target_weight: float
    exact_quota: float
    allocated_slots: int
    remainder: float


@dataclass(frozen=True)
class MixedCourseSlot:
    position: int
    course_id: str
    zone_id: str
    beaufort_band: str
    calibrated_prob: float
    window_start_ts: int
    window_end_ts: int
    relevance: int
    dispersal_penalty_applied: bool


@dataclass(frozen=True)
class BeaufortMixResult:
    policy_version: int
    config_hash: str
    total_budget: int
    allocated_sum: int
    quotas: tuple[BandQuotaAllocation, ...]
    ordered_slots: tuple[MixedCourseSlot, ...]
    max_consecutive_run: int
    status_code: str
