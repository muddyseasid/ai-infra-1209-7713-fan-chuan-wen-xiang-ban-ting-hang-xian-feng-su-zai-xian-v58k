"""Data contracts for dinghy sailor context preparation and telemetry padding."""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_HULL_CLASSES: dict[str, dict[str, float | int]] = {
    "Optimist": {"min_skill": 1, "hull_wind_limit_kt": 16.0, "stability_bias": 0.95},
    "Laser": {"min_skill": 2, "hull_wind_limit_kt": 24.0, "stability_bias": 0.78},
    "420": {"min_skill": 2, "hull_wind_limit_kt": 23.0, "stability_bias": 0.84},
    "470": {"min_skill": 4, "hull_wind_limit_kt": 27.0, "stability_bias": 0.80},
    "Finn": {"min_skill": 3, "hull_wind_limit_kt": 28.0, "stability_bias": 0.82},
}

DEFAULT_BEAUFORT_BANDS: tuple[str, ...] = (
    "light_b1_b2",
    "moderate_b3_b4",
    "fresh_b5_b6",
)


@dataclass(frozen=True)
class SailorRequestContext:
    sailor_id: str
    hull_class: str
    skill_tier: int
    max_wind_kt: float
    request_ts: int
    telemetry_seq: tuple[tuple[float, float, float], ...]
    valid_mask: tuple[int, ...]
    seed: int = 7713
    diagnostic_codes: tuple[str, ...] = ()

    @property
    def valid_length(self) -> int:
        return sum(1 for flag in self.valid_mask if flag == 1)

    @property
    def effective_wind_ceiling_kt(self) -> float:
        hull_meta = SUPPORTED_HULL_CLASSES.get(self.hull_class, {"hull_wind_limit_kt": 18.0})
        return min(self.max_wind_kt, float(hull_meta["hull_wind_limit_kt"]))


@dataclass(frozen=True)
class CourseCandidateInput:
    course_id: str
    zone_id: str
    beaufort_band: str
    raw_logit: float
    gust_kt: float
    swell_m: float
    cross_current_kt: float
    window_start_ts: int
    window_end_ts: int
    relevance: int = 0


@dataclass(frozen=True)
class PreparedSailorBatch:
    contexts: tuple[SailorRequestContext, ...]
    max_seq_len: int
    padded_telemetry: tuple[tuple[tuple[float, float, float], ...], ...]
    padded_masks: tuple[tuple[int, ...], ...]
    batch_seed: int
    status_code: str
