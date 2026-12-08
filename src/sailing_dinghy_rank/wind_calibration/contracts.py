"""Contracts for bay-mouth wind vane online unit/bias calibration and gust adjudication.

The canonical physical unit for every wind quantity in this engine is the
international knot (``kt``), matching ``CourseCandidate.gust_kt`` and the
hull wind limits in :mod:`sailing_dinghy_rank.sailor_ctx_prep.contracts`.

Calibration model (all quantities after per-frame unit canonicalization):

    x_canon = gain * w_true + bias

where ``x_canon`` is the raw sensor reading converted to knots, ``bias`` is the
installation offset (``installation_bias_kt``) and ``gain`` is the optional
sensor gain error.  Calibrated wind is therefore::

    w_cal = (x_canon - bias_hat) / gain_hat

The calibration transform is estimated, in priority order, from paired
reference observations (mergeable OLS), a scalar reference baseline (online
zero-point calibration), the declared installation record, or the identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Unit contract: 1 international knot = 1852 m/h = 463/900 m/s exactly.
# ---------------------------------------------------------------------------
CANONICAL_WIND_UNIT: str = "kt"

MPS_PER_KNOT: float = 463.0 / 900.0          # 0.5144444444...
KNOTS_PER_MPS: float = 900.0 / 463.0          # 1.9438444924...

#: Multiplicative factor converting a reading in the named unit into knots.
#: 1 km/h = 1000 m / 3600 s; expressed in knots via KNOTS_PER_MPS.
_KMH_TO_KT = (1000.0 / 3600.0) * KNOTS_PER_MPS
WIND_UNIT_FACTORS: dict[str, float] = {
    "kt": 1.0,
    "kts": 1.0,
    "knot": 1.0,
    "knots": 1.0,
    "kn": 1.0,
    "knot_per_hour": 1.0,
    "knots_per_hour": 1.0,
    "nm/h": 1.0,
    "m/s": KNOTS_PER_MPS,
    "ms": KNOTS_PER_MPS,
    "mps": KNOTS_PER_MPS,
    "meter_per_second": KNOTS_PER_MPS,
    "meters_per_second": KNOTS_PER_MPS,
    "m·s⁻¹": KNOTS_PER_MPS,
    "m/s^-1": KNOTS_PER_MPS,
    "km/h": _KMH_TO_KT,
    "kmh": _KMH_TO_KT,
    "km_per_hour": _KMH_TO_KT,
}

# Reason / decision codes (the project convention is UPPER_SNAKE_CASE).
CODE_UNIT_MIXED_NORMALIZED = "WIND_UNIT_MIXED_NORMALIZED"
CODE_UNIT_SINGLE = "WIND_UNIT_CANONICAL_KT"
CODE_BIAS_DECLARED = "WIND_INSTALL_BIAS_DECLARED"
CODE_REFERENCE_OLS = "WIND_CALIB_REFERENCE_OLS"
CODE_REFERENCE_BASELINE = "WIND_CALIB_REFERENCE_BASELINE"
CODE_IDENTITY = "WIND_CALIB_IDENTITY_NO_REFERENCE"
CODE_SMALL_SAMPLE_UNBIASED = "WIND_SMALL_SAMPLE_UNBIASED"
CODE_SPIKE_ISOLATED = "WIND_SPIKE_FRAME_ISOLATED"
CODE_GLITCH_QUARANTINED = "WIND_SENSOR_GLITCH_QUARANTINED"
CODE_CHUNK_MERGE_CONSISTENT = "WIND_CHUNK_MERGE_CONSISTENT"

ACTION_GUST_WARN = "GUST_WARN"
ACTION_RELEASE_CLEAR = "RELEASE_CLEAR"

DECISION_WARN_EXTREME = "GUST_WARN_EXTREME_ENVELOPE"
DECISION_WARN_MULTI_FRAME = "GUST_WARN_MULTI_FRAME_CONFIRMED"
DECISION_WARN_SINGLE_LARGE_SAMPLE = "GUST_WARN_SINGLE_ELEVATED_LARGE_SAMPLE"
DECISION_RELEASE_SPIKE = "RELEASE_SPIKE_QUARANTINED"
DECISION_RELEASE_SPARSE_YOUTH = "RELEASE_SPARSE_YOUTH_UNBIASED_GUARD"
DECISION_RELEASE_SMALL_SAMPLE = "RELEASE_SMALL_SAMPLE_UNBIASED_GUARD"
DECISION_RELEASE_WITHIN_ENVELOPE = "RELEASE_WITHIN_ENVELOPE"

#: Hull classes sailed by youth / sparse-training fleets (Optimist is the
#: classic youth centreboard dinghy, hull wind limit 16 kt).
DEFAULT_YOUTH_HULL_CLASSES: tuple[str, ...] = ("Optimist", "YouthOptimist", "OPTIMIST")

#: Physical plausibility ceiling for a bay anemometer (kt). Readings above
#: this are treated as sensor glitches rather than meteorological wind.
DEFAULT_PHYSICAL_MAX_KT: float = 150.0


class WindCalibrationError(ValueError):
    """Raised when a wind calibration request violates the contract."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class WindReading:
    """One raw bay-mouth wind frame.

    ``value`` is expressed in ``unit``; every other field is optional.
    ``reference_kt`` is an optional paired trusted observation used to learn
    the affine calibration online.
    """

    value: float
    unit: str = CANONICAL_WIND_UNIT
    ts: int = 0
    frame_id: str = ""
    arrival_index: int = 0
    chunk_index: int = 0
    reference_kt: float | None = None
    swell_m: float | None = None
    cross_current_kt: float | None = None


@dataclass(frozen=True)
class CalibrationConfig:
    """Tunable calibration + adjudication policy (all deterministic)."""

    canonical_unit: str = CANONICAL_WIND_UNIT
    declared_bias_kt: float = 0.0
    declared_gain: float = 1.0
    bias_unit: str = CANONICAL_WIND_UNIT
    reference_wind_kt: float | None = None
    min_reference_pairs: int = 2
    small_sample_max_n: int = 8
    youth_hull_classes: tuple[str, ...] = DEFAULT_YOUTH_HULL_CLASSES
    prior_std_kt: float = 2.0
    spike_robust_z: float = 4.0
    spike_mad_floor_kt: float = 0.25
    spike_isolation_ratio: float = 0.65
    confirm_frames: int = 2
    caution_ratio: float = 0.85
    warn_ratio: float = 1.0
    extreme_ratio: float = 1.45
    physical_max_kt: float = DEFAULT_PHYSICAL_MAX_KT
    apply_spike_guard_to_youth: bool = True
    seed: int = 7713

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_unit": self.canonical_unit,
            "declared_bias_kt": self.declared_bias_kt,
            "declared_gain": self.declared_gain,
            "bias_unit": self.bias_unit,
            "reference_wind_kt": self.reference_wind_kt,
            "min_reference_pairs": self.min_reference_pairs,
            "small_sample_max_n": self.small_sample_max_n,
            "youth_hull_classes": list(self.youth_hull_classes),
            "prior_std_kt": self.prior_std_kt,
            "spike_robust_z": self.spike_robust_z,
            "spike_mad_floor_kt": self.spike_mad_floor_kt,
            "spike_isolation_ratio": self.spike_isolation_ratio,
            "confirm_frames": self.confirm_frames,
            "caution_ratio": self.caution_ratio,
            "warn_ratio": self.warn_ratio,
            "extreme_ratio": self.extreme_ratio,
            "physical_max_kt": self.physical_max_kt,
            "apply_spike_guard_to_youth": self.apply_spike_guard_to_youth,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "CalibrationConfig":
        if not raw:
            return cls()
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            if key not in known:
                continue
            if key == "youth_hull_classes" and value is not None:
                kwargs[key] = tuple(str(v) for v in value)
            else:
                kwargs[key] = value
        return cls(**kwargs)


@dataclass(frozen=True)
class CalibrationModel:
    """Estimated affine mapping ``x_canon = gain * w_true + bias``."""

    source: str
    gain: float
    bias_kt: float
    reference_pair_count: int = 0
    scalar_reference_kt: float | None = None
    residual_std_kt: float | None = None

    def apply(self, canonical_raw_kt: float) -> float:
        """Map a canonical-domain raw reading to calibrated true wind (kt)."""
        if abs(self.gain) < 1e-12:
            raise WindCalibrationError(
                "INVALID_CALIBRATION_GAIN", f"gain={self.gain} is degenerate"
            )
        return (float(canonical_raw_kt) - self.bias_kt) / self.gain

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "gain": self.gain,
            "bias_kt": self.bias_kt,
            "reference_pair_count": self.reference_pair_count,
            "scalar_reference_kt": self.scalar_reference_kt,
            "residual_std_kt": self.residual_std_kt,
            "formula": "w_cal = (x_canon_kt - bias_kt) / gain",
        }


@dataclass(frozen=True)
class WindMomentStats:
    """Mergeable sufficient statistics with both population and unbiased variance."""

    count: int
    mean: float
    m2: float
    sum_value: float
    min_value: float
    max_value: float
    variance_population: float
    variance_unbiased: float
    std_population: float
    std_unbiased: float
    is_constant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean_kt": self.mean,
            "m2": self.m2,
            "sum_kt": self.sum_value,
            "min_kt": self.min_value,
            "max_kt": self.max_value,
            "variance_population": self.variance_population,
            "variance_unbiased_ddof1": self.variance_unbiased,
            "std_population_kt": self.std_population,
            "std_unbiased_kt": self.std_unbiased,
            "is_constant": self.is_constant,
            "unbiased_convention": "Bessel ddof=1 for n>=2; 0.0 for n<2",
        }


@dataclass(frozen=True)
class CalibratedWindFrame:
    """One frame after unit canonicalization, calibration and spike screening."""

    arrival_index: int
    frame_id: str
    ts: int
    raw_value: float
    raw_unit: str
    canonical_raw_kt: float
    calibrated_kt: float
    robust_z: float
    is_spike: bool
    is_glitch: bool
    spike_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "arrival_index": self.arrival_index,
            "frame_id": self.frame_id,
            "ts": self.ts,
            "raw_value": self.raw_value,
            "raw_unit": self.raw_unit,
            "canonical_raw_kt": self.canonical_raw_kt,
            "calibrated_kt": self.calibrated_kt,
            "robust_z": self.robust_z,
            "is_spike": self.is_spike,
            "is_glitch": self.is_glitch,
            "spike_reason": self.spike_reason,
        }


@dataclass(frozen=True)
class GustAdjudication:
    """The system's autonomous warn-vs-release decision with full evidence."""

    action: str
    decision_code: str
    sensor_id: str
    sailor_id: str
    hull_class: str
    is_youth_fleet: bool
    sample_count: int
    ceiling_kt: float
    thresholds_kt: dict[str, float]
    center_median_kt: float
    mad_kt: float
    robust_sigma_kt: float
    mean_kt: float
    std_unbiased_kt: float
    peak_kt: float
    effective_gust_kt: float
    spike_frame_ids: tuple[str, ...]
    spike_arrival_indexes: tuple[int, ...]
    elevated_frame_count: int
    confirmed: bool
    watch_advisory: bool
    basis: tuple[str, ...] = field(default_factory=tuple)
    rule_trace: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    decision_id: str = ""

    @property
    def is_warning(self) -> bool:
        return self.action == ACTION_GUST_WARN

    @property
    def is_release(self) -> bool:
        return self.action == ACTION_RELEASE_CLEAR

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "decision_code": self.decision_code,
            "sensor_id": self.sensor_id,
            "sailor_id": self.sailor_id,
            "hull_class": self.hull_class,
            "is_youth_fleet": self.is_youth_fleet,
            "sample_count": self.sample_count,
            "ceiling_kt": self.ceiling_kt,
            "thresholds_kt": dict(self.thresholds_kt),
            "center_median_kt": self.center_median_kt,
            "mad_kt": self.mad_kt,
            "robust_sigma_kt": self.robust_sigma_kt,
            "mean_kt": self.mean_kt,
            "std_unbiased_kt": self.std_unbiased_kt,
            "peak_kt": self.peak_kt,
            "effective_gust_kt": self.effective_gust_kt,
            "spike_frame_ids": list(self.spike_frame_ids),
            "spike_arrival_indexes": list(self.spike_arrival_indexes),
            "elevated_frame_count": self.elevated_frame_count,
            "confirmed": self.confirmed,
            "watch_advisory": self.watch_advisory,
            "basis": list(self.basis),
            "rule_trace": [dict(t) for t in self.rule_trace],
            "decision_id": self.decision_id,
        }


@dataclass(frozen=True)
class WindCalibrationResult:
    """Complete calibration + adjudication output for one batch/session."""

    sensor_id: str
    sailor_id: str
    hull_class: str
    request_ts: int
    session_id: str
    config: CalibrationConfig
    model: CalibrationModel
    stats: WindMomentStats
    frames: tuple[CalibratedWindFrame, ...]
    unit_mix: dict[str, int]
    diagnostic_flags: tuple[str, ...]
    adjudication: GustAdjudication
    fingerprint: str
    chunk_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor_id": self.sensor_id,
            "sailor_id": self.sailor_id,
            "hull_class": self.hull_class,
            "request_ts": self.request_ts,
            "session_id": self.session_id,
            "canonical_unit": CANONICAL_WIND_UNIT,
            "chunk_count": self.chunk_count,
            "config": self.config.to_dict(),
            "calibration_model": self.model.to_dict(),
            "calibration_value_kt": self.model.bias_kt,
            "gain": self.model.gain,
            "stats": self.stats.to_dict(),
            "unit_mix": dict(self.unit_mix),
            "calibrated_readings": [f.to_dict() for f in self.frames],
            "calibrated_values_kt": [f.calibrated_kt for f in self.frames],
            "diagnostic_flags": list(self.diagnostic_flags),
            "adjudication": self.adjudication.to_dict(),
            "decision": self.adjudication.to_dict(),
            "decision_id": self.adjudication.decision_id,
            "fingerprint": self.fingerprint,
        }
