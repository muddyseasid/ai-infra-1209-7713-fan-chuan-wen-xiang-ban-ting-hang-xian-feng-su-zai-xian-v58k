"""Contracts for regatta policy snapshots, swell windows, and cache invalidation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DOWNSTREAM_BOUND_MODULES: tuple[str, ...] = (
    "course_safety_ranker",
    "swell_win_rerank",
    "dinghy_rank_journal",
)


@dataclass(frozen=True)
class SwellRestrictionWindow:
    zone_id: str
    start_ts: int
    end_ts: int
    reason: str


@dataclass(frozen=True)
class PolicySnapshot:
    version: int
    config_hash: str
    calibration_temperature: float
    ood_energy_threshold: float
    welford_eps: float
    sliding_window_size: int
    max_consecutive_same_beaufort: int
    beaufort_quotas: dict[str, float]
    restricted_swell_windows: tuple[SwellRestrictionWindow, ...]
    slot_budget: int
    updated_at: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "config_hash": self.config_hash,
            "calibration_temperature": self.calibration_temperature,
            "ood_energy_threshold": self.ood_energy_threshold,
            "welford_eps": self.welford_eps,
            "sliding_window_size": self.sliding_window_size,
            "max_consecutive_same_beaufort": self.max_consecutive_same_beaufort,
            "beaufort_quotas": dict(self.beaufort_quotas),
            "restricted_swell_windows": [
                {
                    "zone_id": w.zone_id,
                    "start_ts": w.start_ts,
                    "end_ts": w.end_ts,
                    "reason": w.reason,
                }
                for w in self.restricted_swell_windows
            ],
            "slot_budget": self.slot_budget,
            "updated_at": self.updated_at,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PolicyPublishInput:
    expected_version: int
    calibration_temperature: float
    ood_energy_threshold: float
    welford_eps: float
    sliding_window_size: int
    max_consecutive_same_beaufort: int
    beaufort_quotas: dict[str, float]
    restricted_swell_windows: tuple[SwellRestrictionWindow, ...]
    slot_budget: int
    reason: str = "POLICY_ROTATION"
    updated_at: int = 1700002000
