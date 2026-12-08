"""Online bay-mouth wind calibration: unit canonicalization, installation
bias/gain estimation, mergeable moments, chunk/order-invariant batches and
the autonomous gust-warning vs release adjudication with audit basis.

The module is pure standard library and follows the same contracts/service
split as the other eight domain subpackages.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import threading
from dataclasses import replace
from typing import Any, Iterable, Sequence

from ..sailor_ctx_prep.contracts import SUPPORTED_HULL_CLASSES
from .contracts import (
    ACTION_GUST_WARN,
    ACTION_RELEASE_CLEAR,
    CalibratedWindFrame,
    CalibrationConfig,
    CalibrationModel,
    CODE_BIAS_DECLARED,
    CODE_CHUNK_MERGE_CONSISTENT,
    CODE_GLITCH_QUARANTINED,
    CODE_IDENTITY,
    CODE_REFERENCE_BASELINE,
    CODE_REFERENCE_OLS,
    CODE_SMALL_SAMPLE_UNBIASED,
    CODE_SPIKE_ISOLATED,
    CODE_UNIT_MIXED_NORMALIZED,
    CODE_UNIT_SINGLE,
    DECISION_RELEASE_SMALL_SAMPLE,
    DECISION_RELEASE_SPARSE_YOUTH,
    DECISION_RELEASE_SPIKE,
    DECISION_RELEASE_WITHIN_ENVELOPE,
    DECISION_WARN_EXTREME,
    DECISION_WARN_MULTI_FRAME,
    DECISION_WARN_SINGLE_LARGE_SAMPLE,
    GustAdjudication,
    KNOTS_PER_MPS,
    WIND_UNIT_FACTORS,
    WindCalibrationError,
    WindMomentStats,
    WindReading,
    WindCalibrationResult,
)

__all__ = [
    "KNOTS_PER_MPS",
    "MPS_PER_KNOT",
    "WIND_UNIT_FACTORS",
    "WindReading",
    "CalibrationConfig",
    "CalibrationModel",
    "WindMomentStats",
    "CalibratedWindFrame",
    "GustAdjudication",
    "WindCalibrationResult",
    "MomentAccumulator",
    "JointMomentAccumulator",
    "OnlineWindCalibrator",
    "WindCalibrationService",
    "canonicalize_wind_value",
    "to_knots",
    "convert_wind_speed",
    "resolve_ceiling_kt",
    "parse_wind_readings",
    "build_calibration_config",
    "compute_wind_moment_stats",
    "calibrate_wind_readings",
    "adjudicate_gust",
    "max_result_drift",
    "semantic_fingerprint",
    "chunk_order_invariance_report",
    "persist_wind_decision",
]

MPS_PER_KNOT = 463.0 / 900.0
_EPS = 1e-12


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------


def unit_factor(unit: str | None) -> float:
    key = str(unit or "kt").strip().lower()
    if key not in WIND_UNIT_FACTORS:
        raise WindCalibrationError(
            "UNKNOWN_WIND_UNIT",
            f"unsupported wind unit {unit!r}; supported: {sorted(set(WIND_UNIT_FACTORS))}",
        )
    return WIND_UNIT_FACTORS[key]


def to_knots(value: float, unit: str | None = "kt") -> float:
    """Convert a wind speed in ``unit`` to canonical international knots."""
    num = float(value)
    if not math.isfinite(num):
        raise WindCalibrationError("NON_FINITE_WIND_VALUE", f"value={value!r} is not finite")
    return num * unit_factor(unit)


def canonicalize_wind_value(value: float, unit: str | None = "kt") -> float:
    """Alias for :func:`to_knots` used by callers that speak calibration."""
    return to_knots(value, unit)


def convert_wind_speed(value: float, from_unit: str, to_unit: str = "kt") -> float:
    return to_knots(value, from_unit) / unit_factor(to_unit)


# ---------------------------------------------------------------------------
# Mergeable sufficient statistics (Welford parallel merge)
# ---------------------------------------------------------------------------


class MomentAccumulator:
    """Single-pass count/sum/mean/M2/min/max with order-independent merge."""

    __slots__ = ("count", "sum_value", "mean", "m2", "min_value", "max_value")

    def __init__(self) -> None:
        self.count = 0
        self.sum_value = 0.0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_value = 0.0
        self.max_value = 0.0

    def add(self, value: float) -> None:
        x = float(value)
        if not math.isfinite(x):
            raise WindCalibrationError("NON_FINITE_WIND_VALUE", f"value={value!r}")
        self.count += 1
        self.sum_value += x
        if self.count == 1:
            self.mean = x
            self.m2 = 0.0
            self.min_value = x
            self.max_value = x
            return
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2
        if x < self.min_value:
            self.min_value = x
        if x > self.max_value:
            self.max_value = x

    def merge(self, other: "MomentAccumulator") -> "MomentAccumulator":
        if other.count == 0:
            return self
        if self.count == 0:
            self.count = other.count
            self.sum_value = other.sum_value
            self.mean = other.mean
            self.m2 = other.m2
            self.min_value = other.min_value
            self.max_value = other.max_value
            return self
        n_a = self.count
        n_b = other.count
        n = n_a + n_b
        delta = other.mean - self.mean
        # Parallel Welford merge for M2.
        self.m2 = self.m2 + other.m2 + delta * delta * (n_a * n_b / n)
        self.mean = self.mean + delta * (n_b / n)
        self.sum_value += other.sum_value
        self.count = n
        self.min_value = min(self.min_value, other.min_value)
        self.max_value = max(self.max_value, other.max_value)
        return self

    def snapshot(self) -> WindMomentStats:
        return compute_wind_moment_stats(
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            sum_value=self.sum_value,
            min_value=self.min_value if self.count else 0.0,
            max_value=self.max_value if self.count else 0.0,
        )


def compute_wind_moment_stats(
    values: Sequence[float] | None = None,
    *,
    count: int | None = None,
    mean: float = 0.0,
    m2: float = 0.0,
    sum_value: float | None = None,
    min_value: float = 0.0,
    max_value: float = 0.0,
) -> WindMomentStats:
    """Build stats either from raw values or from accumulated moments."""
    if values is not None:
        acc = MomentAccumulator()
        for v in values:
            acc.add(v)
        return acc.snapshot()
    n = int(count or 0)
    if n == 0:
        return WindMomentStats(
            count=0,
            mean=0.0,
            m2=0.0,
            sum_value=0.0,
            min_value=0.0,
            max_value=0.0,
            variance_population=0.0,
            variance_unbiased=0.0,
            std_population=0.0,
            std_unbiased=0.0,
            is_constant=True,
        )
    variance_pop = max(0.0, m2 / n)
    variance_unbiased = max(0.0, m2 / (n - 1)) if n >= 2 else 0.0
    return WindMomentStats(
        count=n,
        mean=mean,
        m2=m2,
        sum_value=float(sum_value if sum_value is not None else mean * n),
        min_value=min_value,
        max_value=max_value,
        variance_population=variance_pop,
        variance_unbiased=variance_unbiased,
        std_population=math.sqrt(variance_pop),
        std_unbiased=math.sqrt(variance_unbiased),
        is_constant=variance_pop <= 1e-18,
    )


class JointMomentAccumulator:
    """Mergeable moments for OLS pairs ``(x_canon_raw_kt, reference_kt)``."""

    __slots__ = ("count", "mean_x", "m2_x", "mean_y", "m2_y", "mxy")

    def __init__(self) -> None:
        self.count = 0
        self.mean_x = 0.0
        self.m2_x = 0.0
        self.mean_y = 0.0
        self.m2_y = 0.0
        self.mxy = 0.0

    def add_pair(self, x: float, y: float) -> None:
        x = float(x)
        y = float(y)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise WindCalibrationError("NON_FINITE_REFERENCE_PAIR", f"pair=({x},{y})")
        self.count += 1
        dx = x - self.mean_x
        new_mean_x = self.mean_x + dx / self.count
        dy = y - self.mean_y
        new_mean_y = self.mean_y + dy / self.count
        self.m2_x += dx * (x - new_mean_x)
        self.m2_y += dy * (y - new_mean_y)
        self.mxy += dx * (y - new_mean_y)
        self.mean_x = new_mean_x
        self.mean_y = new_mean_y

    def merge(self, other: "JointMomentAccumulator") -> "JointMomentAccumulator":
        if other.count == 0:
            return self
        if self.count == 0:
            self.count = other.count
            self.mean_x = other.mean_x
            self.m2_x = other.m2_x
            self.mean_y = other.mean_y
            self.m2_y = other.m2_y
            self.mxy = other.mxy
            return self
        n_a, n_b = self.count, other.count
        n = n_a + n_b
        dx = other.mean_x - self.mean_x
        dy = other.mean_y - self.mean_y
        self.m2_x += other.m2_x + dx * dx * (n_a * n_b / n)
        self.m2_y += other.m2_y + dy * dy * (n_a * n_b / n)
        self.mxy += other.mxy + dx * dy * (n_a * n_b / n)
        self.mean_x = self.mean_x + dx * (n_b / n)
        self.mean_y = self.mean_y + dy * (n_b / n)
        self.count = n
        return self

    def ols(self) -> tuple[float, float] | None:
        """Return ``(gain a, bias b)`` for ``x = a*y + b`` (x raw, y truth)."""
        if self.count < 2 or self.m2_y <= _EPS:
            return None
        slope = self.mxy / self.m2_y
        if not math.isfinite(slope) or abs(slope) < 1e-9:
            return None
        intercept = self.mean_x - slope * self.mean_y
        return slope, intercept


# ---------------------------------------------------------------------------
# Payload parsing
# ---------------------------------------------------------------------------

_READING_VALUE_KEYS = ("value", "raw_value", "wind", "wind_kt", "gust_kt", "speed", "speed_kt", "v")
_READING_UNIT_KEYS = ("unit", "units", "u", "wind_unit", "speed_unit")
_READING_TS_KEYS = ("ts", "timestamp", "time", "observed_at")
_READING_ID_KEYS = ("frame_id", "id", "seq", "frame", "frame_seq")
_READING_REF_KEYS = ("reference_kt", "reference", "ref_kt", "truth_kt", "reference_wind_kt")


def _first_key(item: dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in item and item[key] is not None:
            return item[key]
    return default


def parse_wind_readings(payload: dict[str, Any]) -> list[WindReading]:
    """Parse the tolerant JSON/request shape used by the HTTP/CLI entry.

    Accepted layouts:
      * ``{"readings": [{"value": 7.2, "unit": "m/s", ...}, ...]}``
      * ``{"readings": [10.0, 11.0, ...], "wind_unit": "kt"}``
      * ``{"chunks": [[...], [...]]}`` (flattened, chunk_index retained)
      * ``{"telemetry_seq": [[gust, swell, current], ...], "valid_mask": [...]}``
    Top-level ``references`` aligns by flattened index.
    """
    raw_chunks = payload.get("chunks")
    if raw_chunks is not None:
        if not isinstance(raw_chunks, (list, tuple)):
            raise WindCalibrationError("INVALID_CHUNKS", "chunks must be a list of reading lists")
        raw_items: list[Any] = []
        chunk_indexes: list[int] = []
        for ci, chunk in enumerate(raw_chunks):
            if not isinstance(chunk, (list, tuple)):
                raise WindCalibrationError("INVALID_CHUNK", f"chunk {ci} must be a list")
            for item in chunk:
                raw_items.append(item)
                chunk_indexes.append(ci)
    else:
        raw_items = list(payload.get("readings") or payload.get("frames") or payload.get("observations") or [])
        chunk_indexes = [0] * len(raw_items)

    if not raw_items and payload.get("telemetry_seq") is not None:
        seq = payload.get("telemetry_seq") or []
        mask = payload.get("valid_mask")
        raw_items = []
        chunk_indexes = []
        for idx, frame in enumerate(seq):
            if mask is not None and int(mask[idx]) == 0:
                continue
            raw_items.append(
                {
                    "value": frame[0],
                    "unit": payload.get("gust_unit", payload.get("wind_unit", "kt")),
                    "ts": payload.get("request_ts", 0),
                    "frame_id": f"tel-{idx}",
                    "swell_m": frame[1] if len(frame) > 1 else None,
                    "cross_current_kt": frame[2] if len(frame) > 2 else None,
                }
            )
            chunk_indexes.append(0)

    top_unit = str(payload.get("wind_unit") or payload.get("unit") or "kt")
    top_refs = payload.get("references")
    readings: list[WindReading] = []
    for arrival, item in enumerate(raw_items):
        chunk_idx = chunk_indexes[arrival] if arrival < len(chunk_indexes) else 0
        if isinstance(item, (int, float)):
            value = float(item)
            unit = top_unit
            ts = int(payload.get("request_ts", 0) or 0)
            frame_id = f"f{arrival:04d}"
            ref = top_refs[arrival] if isinstance(top_refs, (list, tuple)) and arrival < len(top_refs) else None
            swell = current = None
        elif isinstance(item, dict):
            if item.get("valid", True) is False or item.get("valid_flag") == 0:
                continue
            value = float(_first_key(item, _READING_VALUE_KEYS))
            unit = str(_first_key(item, _READING_UNIT_KEYS, top_unit) or top_unit)
            ts = int(_first_key(item, _READING_TS_KEYS, 0) or 0)
            frame_id = str(_first_key(item, _READING_ID_KEYS, f"f{arrival:04d}") or f"f{arrival:04d}")
            ref_raw = _first_key(item, _READING_REF_KEYS)
            if ref_raw is None and isinstance(top_refs, (list, tuple)) and arrival < len(top_refs):
                ref_raw = top_refs[arrival]
            ref = float(ref_raw) if ref_raw is not None else None
            swell_raw = item.get("swell_m", item.get("swell"))
            curr_raw = item.get("cross_current_kt", item.get("current_kt"))
            swell = float(swell_raw) if swell_raw is not None else None
            current = float(curr_raw) if curr_raw is not None else None
        else:
            raise WindCalibrationError("INVALID_READING", f"reading #{arrival} has unsupported type {type(item)!r}")
        readings.append(
            WindReading(
                value=value,
                unit=unit,
                ts=ts,
                frame_id=frame_id,
                arrival_index=arrival,
                chunk_index=chunk_idx,
                reference_kt=ref,
                swell_m=swell,
                cross_current_kt=current,
            )
        )
    return readings


def build_calibration_config(payload: dict[str, Any]) -> CalibrationConfig:
    """Build config from a request, resolving bias/unit aliases into canonical kt."""
    raw_config = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    cfg = CalibrationConfig.from_dict(raw_config)

    bias_raw = _first_key(
        payload,
        ("installation_bias_kt", "bias_kt", "offset_kt", "installation_offset_kt", "bias", "offset"),
    )
    if bias_raw is not None:
        bias_unit = str(
            payload.get("bias_unit")
            or payload.get("offset_unit")
            or payload.get("installation_bias_unit")
            or cfg.bias_unit
            or "kt"
        )
        cfg = replace(cfg, declared_bias_kt=float(bias_raw), bias_unit=bias_unit)

    gain_raw = _first_key(payload, ("installation_gain", "calibration_gain", "gain"))
    if gain_raw is not None:
        gain = float(gain_raw)
        if not math.isfinite(gain) or gain <= 0.0:
            raise WindCalibrationError("INVALID_CALIBRATION_GAIN", f"gain={gain_raw} must be finite and > 0")
        cfg = replace(cfg, declared_gain=gain)

    ref_baseline = _first_key(
        payload, ("reference_wind_kt", "reference_baseline_kt", "calibration_reference_kt", "known_wind_kt")
    )
    if ref_baseline is not None:
        cfg = replace(cfg, reference_wind_kt=float(ref_baseline))

    if "small_sample_max_n" in payload:
        cfg = replace(cfg, small_sample_max_n=int(payload["small_sample_max_n"]))
    if "seed" in payload:
        cfg = replace(cfg, seed=int(payload["seed"]))
    return cfg


def resolve_ceiling_kt(hull_class: str | None, max_wind_kt: float | int | None) -> float:
    """Fleet wind ceiling in kt, reusing the hull capability table."""
    key = str(hull_class or "").strip()
    meta = SUPPORTED_HULL_CLASSES.get(key, {"hull_wind_limit_kt": 18.0})
    hull_limit = float(meta["hull_wind_limit_kt"])
    if max_wind_kt is None:
        return hull_limit
    try:
        requested = float(max_wind_kt)
    except (TypeError, ValueError):
        return hull_limit
    if not math.isfinite(requested) or requested <= 0.0:
        return hull_limit
    return min(requested, hull_limit)


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


# ---------------------------------------------------------------------------
# Calibration model estimation
# ---------------------------------------------------------------------------


def _estimate_model(
    readings: Sequence[WindReading],
    canonical_x: Sequence[float],
    config: CalibrationConfig,
) -> tuple[CalibrationModel, list[str]]:
    flags: list[str] = []
    pairs = [
        (x, r.reference_kt)
        for x, r in zip(canonical_x, readings)
        if r.reference_kt is not None and math.isfinite(float(r.reference_kt))
    ]
    if len(pairs) >= max(1, config.min_reference_pairs):
        joint = JointMomentAccumulator()
        for x, y in pairs:
            joint.add_pair(x, float(y))
        ols = joint.ols()
        if ols is not None:
            gain, bias = ols
            resid = 0.0
            if len(pairs) > 2:
                ss_res = sum((y - (gain * x + bias)) ** 2 for x, y in pairs)
                resid = math.sqrt(max(0.0, ss_res) / max(1, len(pairs) - 2))
            return (
                CalibrationModel(
                    source=CODE_REFERENCE_OLS,
                    gain=gain,
                    bias_kt=bias,
                    reference_pair_count=len(pairs),
                    residual_std_kt=resid,
                ),
                [CODE_REFERENCE_OLS],
            )
        flags.append("REFERENCE_OLS_DEGENERATE_FALLBACK")

    if config.reference_wind_kt is not None:
        acc = MomentAccumulator()
        for x in canonical_x:
            acc.add(x)
        bias = acc.mean - float(config.reference_wind_kt)
        return (
            CalibrationModel(
                source=CODE_REFERENCE_BASELINE,
                gain=1.0,
                bias_kt=bias,
                scalar_reference_kt=float(config.reference_wind_kt),
            ),
            [CODE_REFERENCE_BASELINE],
        )

    bias_canon = to_knots(config.declared_bias_kt, config.bias_unit)
    gain = config.declared_gain
    explicitly_calibrated = abs(bias_canon) > 1e-12 or abs(gain - 1.0) > 1e-12
    source = CODE_BIAS_DECLARED if explicitly_calibrated else CODE_IDENTITY
    if explicitly_calibrated:
        flags.append(CODE_BIAS_DECLARED)
    else:
        flags.append(CODE_IDENTITY)
    return CalibrationModel(source=source, gain=gain, bias_kt=bias_canon), flags


# ---------------------------------------------------------------------------
# Spike screening + autonomous adjudication
# ---------------------------------------------------------------------------


def _screen_spikes(
    readings: Sequence[WindReading],
    calibrated: Sequence[float],
    config: CalibrationConfig,
    warn_kt: float,
) -> dict[int, tuple[float, bool, str]]:
    """Return arrival_index -> (robust_z, is_glitch, reason) for spike frames."""
    n = len(calibrated)
    if n == 0:
        return {}
    median = _median(calibrated)
    abs_dev = sorted(abs(y - median) for y in calibrated)
    mad = _median(abs_dev)
    if mad > _EPS:
        robust_sigma = 1.4826 * mad
    else:
        stats = compute_wind_moment_stats(calibrated)
        fallback_sigma = stats.std_unbiased if n >= 2 else config.prior_std_kt
        robust_sigma = max(fallback_sigma, config.spike_mad_floor_kt)
    robust_sigma = max(robust_sigma, config.spike_mad_floor_kt)

    chronological = sorted(
        range(n), key=lambda i: (readings[i].ts, readings[i].arrival_index)
    )
    neighbors: dict[int, list[float]] = {}
    for pos, idx in enumerate(chronological):
        neigh: list[float] = []
        if pos > 0:
            neigh.append(calibrated[chronological[pos - 1]])
        if pos + 1 < n:
            neigh.append(calibrated[chronological[pos + 1]])
        neighbors[idx] = neigh

    flagged: dict[int, tuple[float, bool, str]] = {}
    for i, y in enumerate(calibrated):
        z = (y - median) / robust_sigma
        is_glitch = y > config.physical_max_kt
        robust_outlier = z >= config.spike_robust_z or (y - median) >= config.spike_robust_z * robust_sigma
        if not (robust_outlier or is_glitch):
            continue
        neigh_vals = neighbors[i]
        if neigh_vals:
            neighbor_max = max(neigh_vals)
            isolated = neighbor_max < warn_kt and neighbor_max < y * config.spike_isolation_ratio
        else:
            isolated = True
        if not isolated:
            continue
        if is_glitch:
            reason = f"{CODE_GLITCH_QUARANTINED}: calibrated={y:.3f}kt > physical_max={config.physical_max_kt:.1f}kt"
        else:
            reason = (
                f"{CODE_SPIKE_ISOLATED}: robust_z={z:.2f}>= {config.spike_robust_z:.1f}, "
                f"median={median:.2f}kt, sigma={robust_sigma:.2f}kt, isolated_in_time"
            )
        flagged[readings[i].arrival_index] = (z, is_glitch, reason)
    return flagged


def _decision_id(
    sensor_id: str,
    sailor_id: str,
    code: str,
    calibrated: Sequence[float],
    thresholds: dict[str, float],
    request_ts: int = 0,
) -> str:
    payload = json.dumps(
        {
            "sensor": sensor_id,
            "sailor": sailor_id,
            "code": code,
            "request_ts": int(request_ts or 0),
            "values": [round(float(y), 12) for y in calibrated],
            "thresholds": {k: round(v, 9) for k, v in sorted(thresholds.items())},
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "DEC-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12].upper()


def adjudicate_gust(
    *,
    sensor_id: str,
    sailor_id: str,
    hull_class: str,
    max_wind_kt: float | int | None,
    readings: Sequence[WindReading],
    calibrated: Sequence[float],
    stats: WindMomentStats,
    spike_map: dict[int, tuple[float, bool, str]],
    config: CalibrationConfig,
    request_ts: int = 0,
) -> GustAdjudication:
    """Deterministic evidence-weighted warn/release adjudication."""
    ceiling = resolve_ceiling_kt(hull_class, max_wind_kt)
    thresholds = {
        "caution_kt": ceiling * config.caution_ratio,
        "warn_kt": ceiling * config.warn_ratio,
        "extreme_kt": ceiling * config.extreme_ratio,
    }
    warn_kt = thresholds["warn_kt"]
    extreme_kt = thresholds["extreme_kt"]
    caution_kt = thresholds["caution_kt"]

    n = len(calibrated)
    median = _median(calibrated)
    abs_dev = sorted(abs(y - median) for y in calibrated)
    mad = _median(abs_dev)
    robust_sigma = max(1.4826 * mad if mad > _EPS else stats.std_unbiased or config.prior_std_kt,
                       config.spike_mad_floor_kt)

    spike_indexes = sorted(spike_map.keys())
    spike_ids = tuple(
        next((r.frame_id for r in readings if r.arrival_index == ai), f"f{ai:04d}")
        for ai in spike_indexes
    )
    spike_set = set(spike_indexes)
    non_spike_values = [
        y for i, y in enumerate(calibrated) if readings[i].arrival_index not in spike_set
    ]
    effective_values = non_spike_values if non_spike_values else list(calibrated)
    peak_kt = max(calibrated) if calibrated else 0.0
    effective_gust = max(effective_values) if effective_values else 0.0
    elevated = [y for y in effective_values if y >= warn_kt]
    elevated_count = len(elevated)
    confirmed = elevated_count >= config.confirm_frames
    is_youth = str(hull_class or "").strip().lower() in {
        str(c).strip().lower() for c in config.youth_hull_classes
    }
    small_sample = n <= config.small_sample_max_n

    trace: list[dict[str, Any]] = []

    def record(rule: str, fired: bool, detail: str) -> bool:
        trace.append({"rule": rule, "fired": bool(fired), "detail": detail})
        return fired

    record(
        "unit_canonicalization",
        True,
        f"{n} frames canonicalized to knots via per-frame unit factors",
    )
    record(
        "unbiased_small_sample_stats",
        small_sample,
        (
            f"n={n}<= {config.small_sample_max_n}: Bessel ddof=1 std="
            f"{stats.std_unbiased:.3f}kt (population std={stats.std_population:.3f}kt)"
        ),
    )
    record(
        "spike_quarantine",
        bool(spike_indexes),
        f"quarantined arrival indexes={spike_indexes}; robust median={median:.2f}kt, MAD={mad:.3f}kt",
    )
    record(
        "extreme_envelope_check",
        effective_gust >= extreme_kt,
        f"effective_gust={effective_gust:.2f}kt vs extreme={extreme_kt:.2f}kt "
        f"(ceiling={ceiling:.2f}kt * {config.extreme_ratio})",
    )
    record(
        "multi_frame_confirmation",
        confirmed,
        f"{elevated_count} non-spike frames >= warn={warn_kt:.2f}kt; "
        f"need {config.confirm_frames} for confirmation",
    )
    record(
        "single_elevated_large_sample",
        elevated_count == 1 and not small_sample,
        f"elevated_count={elevated_count}, n={n} > small_sample_max_n={config.small_sample_max_n}",
    )
    crossing_all_spikes = bool(elevated_count == 0 and any(y >= warn_kt for y in calibrated))
    record(
        "only_spike_crosses_warn",
        crossing_all_spikes,
        "every frame crossing the warn line is a quarantined isolated spike/glitch",
    )

    basis: list[str] = []
    action = ACTION_RELEASE_CLEAR
    code = DECISION_RELEASE_WITHIN_ENVELOPE
    watch = False

    extreme_fired = effective_gust >= extreme_kt
    multi_fired = confirmed
    single_large_fired = elevated_count == 1 and not small_sample

    if extreme_fired:
        action = ACTION_GUST_WARN
        code = DECISION_WARN_EXTREME
        basis.append(
            f"保预警：去尖峰后的有效阵风峰值 {effective_gust:.2f} kt 越过硬极端包络 "
            f"{extreme_kt:.2f} kt（艇型上限 {ceiling:.1f} kt × {config.extreme_ratio}），"
            "极端风况不因单帧规则延迟。"
        )
    elif multi_fired:
        action = ACTION_GUST_WARN
        code = DECISION_WARN_MULTI_FRAME
        basis.append(
            f"保预警：{elevated_count} 个非尖峰帧达到/超过预警线 {warn_kt:.2f} kt"
            f"（确认门限 {config.confirm_frames} 帧），阵风具有时间持续性。"
        )
    elif single_large_fired:
        action = ACTION_GUST_WARN
        code = DECISION_WARN_SINGLE_LARGE_SAMPLE
        basis.append(
            f"保预警：样本量 n={n} 充足（>{config.small_sample_max_n}），"
            f"单帧有效阵风 {effective_gust:.2f} kt 越过预警线 {warn_kt:.2f} kt 且非统计尖峰。"
        )
    elif crossing_all_spikes and spike_indexes:
        action = ACTION_RELEASE_CLEAR
        if is_youth and small_sample and config.apply_spike_guard_to_youth:
            code = DECISION_RELEASE_SPARSE_YOUTH
            basis.append(
                f"保放行：青少年艇队（{hull_class}）有效样本仅 n={n}，"
                f"唯一越线帧 {spike_indexes} 被稳健 MAD 规则判定为孤立单帧尖峰/毛刺并隔离；"
                f"无相邻帧佐证，无偏样本标准差 {stats.std_unbiased:.2f} kt，"
                f"稳健中心 {median:.2f} kt 远低于预警线 {warn_kt:.2f} kt，不能因单帧尖峰误封。"
            )
        else:
            code = DECISION_RELEASE_SPIKE
            basis.append(
                f"保放行：越线证据全部来自被隔离的孤立尖峰 {spike_indexes}；"
                f"去尖峰有效阵风 {effective_gust:.2f} kt 低于预警线 {warn_kt:.2f} kt。"
            )
        watch = True
        basis.append("留置观察：保留原始尖峰帧与判定依据，后续相邻帧若持续越线将自动升级为预警。")
    elif small_sample:
        if is_youth:
            code = DECISION_RELEASE_SPARSE_YOUTH
            basis.append(
                f"保放行：青少年稳向板艇 {hull_class} 样本稀少（n={n} <= {config.small_sample_max_n}），"
                f"按 Bessel 无偏口径 std={stats.std_unbiased:.2f} kt；"
                f"有效阵风 {effective_gust:.2f} kt 未获 {config.confirm_frames} 帧持续确认，"
                "收紧阈值会误封该艇队，故先行放行并加密观察。"
            )
        else:
            code = DECISION_RELEASE_SMALL_SAMPLE
            basis.append(
                f"保放行：小样本艇队 n={n} 按无偏口径处理（ddof=1），"
                f"有效阵风 {effective_gust:.2f} kt 未达到多帧确认门限，证据不足以拦截。"
            )
        watch = effective_gust >= caution_kt
    else:
        code = DECISION_RELEASE_WITHIN_ENVELOPE
        basis.append(
            f"保放行：校准后稳健中心 {median:.2f} kt、有效阵风 {effective_gust:.2f} kt "
            f"均在艇型安全包络内（ caution={caution_kt:.2f}, warn={warn_kt:.2f}, extreme={extreme_kt:.2f} kt）。"
        )

    decision_id = _decision_id(
        sensor_id, sailor_id, code, calibrated, thresholds, request_ts=request_ts
    )
    return GustAdjudication(
        action=action,
        decision_code=code,
        sensor_id=sensor_id,
        sailor_id=sailor_id,
        hull_class=str(hull_class or ""),
        is_youth_fleet=is_youth,
        sample_count=n,
        ceiling_kt=ceiling,
        thresholds_kt=thresholds,
        center_median_kt=median,
        mad_kt=mad,
        robust_sigma_kt=robust_sigma,
        mean_kt=stats.mean,
        std_unbiased_kt=stats.std_unbiased,
        peak_kt=peak_kt,
        effective_gust_kt=effective_gust,
        spike_frame_ids=spike_ids,
        spike_arrival_indexes=tuple(spike_indexes),
        elevated_frame_count=elevated_count,
        confirmed=confirmed,
        watch_advisory=watch,
        basis=tuple(basis),
        rule_trace=tuple(trace),
        decision_id=decision_id,
    )


# ---------------------------------------------------------------------------
# Whole-batch calibration (the reference oracle shared by sessions/chunks)
# ---------------------------------------------------------------------------


def calibration_fingerprint(
    model: CalibrationModel, calibrated: Sequence[float], config: CalibrationConfig
) -> str:
    payload = json.dumps(
        {
            "source": model.source,
            "gain": round(model.gain, 12),
            "bias": round(model.bias_kt, 12),
            "values": [round(float(y), 12) for y in calibrated],
            "warn_ratio": config.warn_ratio,
            "extreme_ratio": config.extreme_ratio,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "WCAL-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16].upper()


def calibrate_wind_readings(
    readings: Sequence[WindReading],
    config: CalibrationConfig | None = None,
    *,
    sensor_id: str = "BAY-MOUTH-01",
    sailor_id: str = "ANON",
    hull_class: str = "",
    max_wind_kt: float | int | None = None,
    request_ts: int = 0,
    session_id: str = "",
    chunk_count: int = 1,
) -> WindCalibrationResult:
    if not readings:
        raise WindCalibrationError("EMPTY_WIND_READINGS", "at least one wind reading is required")
    config = config or CalibrationConfig()

    unit_mix: dict[str, int] = {}
    canonical_x: list[float] = []
    for r in readings:
        factor = unit_factor(r.unit)  # validates unknown units
        unit_mix[str(r.unit).strip().lower()] = unit_mix.get(str(r.unit).strip().lower(), 0) + 1
        x = float(r.value) * factor
        if not math.isfinite(x):
            raise WindCalibrationError("NON_FINITE_WIND_VALUE", f"reading {r.frame_id}")
        canonical_x.append(x)

    model, model_flags = _estimate_model(readings, canonical_x, config)
    calibrated = [model.apply(x) for x in canonical_x]
    stats = compute_wind_moment_stats(calibrated)

    ceiling = resolve_ceiling_kt(hull_class, max_wind_kt)
    warn_kt = ceiling * config.warn_ratio
    spike_map = _screen_spikes(readings, calibrated, config, warn_kt)

    frames: list[CalibratedWindFrame] = []
    flags: list[str] = list(model_flags)
    mixed_units = len(unit_mix) > 1 or any(u not in ("kt", "kts", "knot", "knots", "kn") for u in unit_mix)
    if len(unit_mix) > 1:
        flags.append(CODE_UNIT_MIXED_NORMALIZED)
    elif mixed_units:
        flags.append(f"{CODE_UNIT_SINGLE}:{next(iter(unit_mix))}->kt")
    if stats.count <= config.small_sample_max_n:
        flags.append(CODE_SMALL_SAMPLE_UNBIASED)

    for i, r in enumerate(readings):
        z = 0.0
        spike_info = spike_map.get(r.arrival_index)
        is_spike = spike_info is not None
        is_glitch = bool(spike_info and spike_info[1])
        reason = spike_info[2] if spike_info else ""
        if is_spike:
            z = spike_info[0]
            flags.append(CODE_GLITCH_QUARANTINED if is_glitch else CODE_SPIKE_ISOLATED)
        frames.append(
            CalibratedWindFrame(
                arrival_index=r.arrival_index,
                frame_id=r.frame_id,
                ts=r.ts,
                raw_value=float(r.value),
                raw_unit=r.unit,
                canonical_raw_kt=canonical_x[i],
                calibrated_kt=calibrated[i],
                robust_z=z,
                is_spike=is_spike,
                is_glitch=is_glitch,
                spike_reason=reason,
            )
        )

    adjudication = adjudicate_gust(
        sensor_id=sensor_id,
        sailor_id=sailor_id,
        hull_class=hull_class,
        max_wind_kt=max_wind_kt,
        readings=readings,
        calibrated=calibrated,
        stats=stats,
        spike_map=spike_map,
        config=config,
        request_ts=request_ts,
    )
    fingerprint = calibration_fingerprint(model, calibrated, config)
    return WindCalibrationResult(
        sensor_id=sensor_id,
        sailor_id=sailor_id,
        hull_class=str(hull_class or ""),
        request_ts=int(request_ts or 0),
        session_id=session_id,
        config=config,
        model=model,
        stats=stats,
        frames=tuple(frames),
        unit_mix=dict(sorted(unit_mix.items())),
        diagnostic_flags=tuple(dict.fromkeys(flags)),
        adjudication=adjudication,
        fingerprint=fingerprint,
        chunk_count=chunk_count,
    )


def max_result_drift(a: WindCalibrationResult, b: WindCalibrationResult) -> float:
    """Max absolute drift across calibration values, stats and frame values."""
    drift = abs(a.model.bias_kt - b.model.bias_kt)
    drift = max(drift, abs(a.model.gain - b.model.gain))
    drift = max(drift, abs(a.stats.mean - b.stats.mean))
    drift = max(drift, abs(a.stats.variance_unbiased - b.stats.variance_unbiased))
    va = sorted(f.calibrated_kt for f in a.frames)
    vb = sorted(f.calibrated_kt for f in b.frames)
    if len(va) == len(vb):
        for x, y in zip(va, vb):
            drift = max(drift, abs(x - y))
    else:
        drift = float("inf")
    return drift


def semantic_fingerprint(result: WindCalibrationResult) -> str:
    """Order-independent content fingerprint (same wind multiset -> same id).

    Arrival permutations must not change the calibration semantics even though
    the ordered timeline fingerprint intentionally differs.
    """
    payload = json.dumps(
        {
            # The semantic result: recovered wind multiset plus the adjudication.
            # The calibration parameters (bias/gain) intentionally are NOT part
            # of this hash: different installation shifts absorb the translation
            # and must converge to the same calibrated wind.
            "values": [round(float(y), 12) for y in sorted(f.calibrated_kt for f in result.frames)],
            "action": result.adjudication.action,
            "decision": result.adjudication.decision_code,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "WSEM-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16].upper()


# ---------------------------------------------------------------------------
# Chunk / out-of-order invariance report
# ---------------------------------------------------------------------------


def chunk_order_invariance_report(
    payload: dict[str, Any],
    *,
    readings: Sequence[WindReading] | None = None,
    config: CalibrationConfig | None = None,
    seed: int | None = None,
    permutations: int = 6,
) -> dict[str, Any]:
    """Compare the whole-batch calibration against chunked/shuffled arrivals.

    Every variant funnels through the same :func:`calibrate_wind_readings`
    oracle (or its mergeable moments), so the reported drift must be at the
    floating-point rounding floor.
    """
    config = config or build_calibration_config(payload)
    readings = list(readings) if readings is not None else parse_wind_readings(payload)
    seed = int(seed if seed is not None else config.seed)
    context = dict(
        sensor_id=str(payload.get("sensor_id", "BAY-MOUTH-01")),
        sailor_id=str(payload.get("sailor_id", "ANON")),
        hull_class=str(payload.get("hull_class", "")),
        max_wind_kt=payload.get("max_wind_kt"),
        request_ts=int(payload.get("request_ts", 0) or 0),
    )
    batch = calibrate_wind_readings(readings, config, **context)  # type: ignore[arg-type]
    batch_semantic = semantic_fingerprint(batch)

    variants: list[dict[str, Any]] = []

    def add_variant(name: str, variant_readings: Sequence[WindReading], chunks: int) -> None:
        res = calibrate_wind_readings(variant_readings, config, chunk_count=chunks, **context)  # type: ignore[arg-type]
        drift = max_result_drift(batch, res)
        sem_fp = semantic_fingerprint(res)
        variants.append(
            {
                "name": name,
                "chunk_count": chunks,
                "max_drift": drift,
                "bias_kt": res.model.bias_kt,
                "gain": res.model.gain,
                "mean_kt": res.stats.mean,
                "decision_code": res.adjudication.decision_code,
                "fingerprint": res.fingerprint,
                "semantic_fingerprint": sem_fp,
                "matches_batch": drift < 1e-9 and sem_fp == batch_semantic,
            }
        )

    # Explicit chunks from the request, fed through the stateful session.
    raw_chunks = payload.get("chunks")
    if isinstance(raw_chunks, (list, tuple)) and raw_chunks:
        session = OnlineWindCalibrator(config=config, **context)  # type: ignore[arg-type]
        for ci, chunk in enumerate(raw_chunks):
            chunk_readings = parse_wind_readings({"readings": chunk, **{k: payload[k] for k in ("wind_unit", "unit") if k in payload}})
            session.ingest(chunk_readings)
        session_res = session.finalize()
        drift = max_result_drift(batch, session_res)
        sem_fp = semantic_fingerprint(session_res)
        variants.append(
            {
                "name": "explicit_chunks_streaming_session",
                "chunk_count": len(raw_chunks),
                "max_drift": drift,
                "bias_kt": session_res.model.bias_kt,
                "gain": session_res.model.gain,
                "mean_kt": session_res.stats.mean,
                "decision_code": session_res.adjudication.decision_code,
                "fingerprint": session_res.fingerprint,
                "semantic_fingerprint": sem_fp,
                "matches_batch": drift < 1e-9 and sem_fp == batch_semantic,
            }
        )

    # Deterministic random chunkings of the same multiset.
    rng = random.Random(seed)
    n = len(readings)
    for variant_idx in range(permutations):
        shuffled = list(readings)
        rng.shuffle(shuffled)
        # Re-assign arrival indexes to reflect the shuffled arrival order.
        shuffled = [replace(r, arrival_index=i) for i, r in enumerate(shuffled)]
        n_chunks = 1 + variant_idx % max(1, min(4, n))
        boundaries = sorted(rng.sample(range(1, n), k=min(n_chunks - 1, n - 1))) if n > 1 else []
        groups: list[list[WindReading]] = []
        start = 0
        for b in boundaries + [n]:
            groups.append(shuffled[start:b])
            start = b
        if not groups:
            groups = [shuffled]
        session = OnlineWindCalibrator(config=config, **context)  # type: ignore[arg-type]
        for gi, group in enumerate(groups):
            session.ingest([replace(r, chunk_index=gi) for r in group])
        res = session.finalize()
        drift = max_result_drift(batch, res)
        sem_fp = semantic_fingerprint(res)
        variants.append(
            {
                "name": f"shuffled_chunking_{variant_idx + 1}",
                "chunk_count": len(groups),
                "max_drift": drift,
                "bias_kt": res.model.bias_kt,
                "gain": res.model.gain,
                "mean_kt": res.stats.mean,
                "decision_code": res.adjudication.decision_code,
                "fingerprint": res.fingerprint,
                "semantic_fingerprint": sem_fp,
                "matches_batch": drift < 1e-9 and sem_fp == batch_semantic,
            }
        )

    max_drift = max((v["max_drift"] for v in variants), default=0.0)
    all_match = all(v["matches_batch"] for v in variants) if variants else True
    return {
        "batch_fingerprint": batch.fingerprint,
        "batch_semantic_fingerprint": batch_semantic,
        "batch_bias_kt": batch.model.bias_kt,
        "batch_gain": batch.model.gain,
        "max_drift": max_drift,
        "tolerance": 1e-9,
        "consistent": all_match and max_drift < 1e-9,
        "code": CODE_CHUNK_MERGE_CONSISTENT if all_match else "WIND_CHUNK_DRIFT_DETECTED",
        "variants": variants,
    }


# ---------------------------------------------------------------------------
# Stateful online session
# ---------------------------------------------------------------------------


class OnlineWindCalibrator:
    """Streaming calibrator: ingest chunks in any arrival order; finalize
    returns the exact whole-batch-equivalent result."""

    def __init__(
        self,
        *,
        sensor_id: str = "BAY-MOUTH-01",
        sailor_id: str = "ANON",
        hull_class: str = "",
        max_wind_kt: float | int | None = None,
        request_ts: int = 0,
        session_id: str = "",
        config: CalibrationConfig | None = None,
    ) -> None:
        self.sensor_id = sensor_id
        self.sailor_id = sailor_id
        self.hull_class = hull_class
        self.max_wind_kt = max_wind_kt
        self.request_ts = request_ts
        self.session_id = session_id or "WIND-SES-" + hashlib.sha256(
            f"{sensor_id}:{sailor_id}:{id(self)}".encode()
        ).hexdigest()[:10].upper()
        self.config = config or CalibrationConfig()
        self._readings: list[WindReading] = []
        self.chunk_count = 0
        self._moment = MomentAccumulator()

    def ingest(self, readings: Sequence[WindReading | dict[str, Any] | float]) -> WindCalibrationResult:
        parsed: list[WindReading] = []
        for item in readings:
            if isinstance(item, WindReading):
                r = item
            else:
                parsed_item = parse_wind_readings({"readings": [item]})
                r = parsed_item[0]
            arrival = len(self._readings) + len(parsed)
            if r.arrival_index == 0 and not r.frame_id:
                r = replace(r, arrival_index=arrival, frame_id=f"f{arrival:04d}")
            else:
                r = replace(r, arrival_index=arrival)
            parsed.append(r)
        self._readings.extend(parsed)
        for r in parsed:
            self._moment.add(to_knots(r.value, r.unit))
        self.chunk_count += 1
        return self.finalize()

    add_chunk = ingest

    def merge(self, other: "OnlineWindCalibrator") -> "OnlineWindCalibrator":
        """Merge another session's readings (distributed chunk reduction)."""
        merged = OnlineWindCalibrator(
            sensor_id=self.sensor_id,
            sailor_id=self.sailor_id,
            hull_class=self.hull_class,
            max_wind_kt=self.max_wind_kt,
            request_ts=self.request_ts,
            config=self.config,
        )
        merged._readings = list(self._readings) + list(other._readings)
        merged.chunk_count = self.chunk_count + other.chunk_count
        merged._moment.merge(self._moment)
        merged._moment.merge(other._moment)
        return merged

    def moment_snapshot(self) -> WindMomentStats:
        return self._moment.snapshot()

    def finalize(self) -> WindCalibrationResult:
        return calibrate_wind_readings(
            self._readings,
            self.config,
            sensor_id=self.sensor_id,
            sailor_id=self.sailor_id,
            hull_class=self.hull_class,
            max_wind_kt=self.max_wind_kt,
            request_ts=self.request_ts,
            session_id=self.session_id,
            chunk_count=self.chunk_count,
        )

    def snapshot(self) -> WindCalibrationResult:
        return self.finalize()


# ---------------------------------------------------------------------------
# Persistence helper (audit basis)
# ---------------------------------------------------------------------------


def persist_wind_decision(store: Any, result: WindCalibrationResult | dict[str, Any],
                          created_at: int | None = None) -> str:
    """Persist the adjudication + full evidence JSON through RegattaStore."""
    payload = result.to_dict() if isinstance(result, WindCalibrationResult) else dict(result)
    decision = payload.get("adjudication") or payload.get("decision") or {}
    decision_id = str(decision.get("decision_id") or payload.get("decision_id") or "")
    ts = int(created_at if created_at is not None else payload.get("request_ts") or 0)
    store.append_wind_calibration_decision(
        decision_id=decision_id,
        sensor_id=str(payload.get("sensor_id", "")),
        sailor_id=str(payload.get("sailor_id", "")),
        hull_class=str(payload.get("hull_class", "")),
        action=str(decision.get("action", "")),
        decision_code=str(decision.get("decision_code", "")),
        calibration_source=str((payload.get("calibration_model") or {}).get("source", "")),
        bias_kt=float(payload.get("calibration_value_kt") or 0.0),
        gain=float(payload.get("gain") or 1.0),
        sample_count=int((payload.get("stats") or {}).get("count", 0)),
        payload=payload,
        created_at=ts,
    )
    return decision_id


# ---------------------------------------------------------------------------
# Facade used by the HTTP/CLI entry points
# ---------------------------------------------------------------------------

#: Process-wide session registry so the stateless HTTP dispatch (a fresh
#: service per request) can still accumulate chunked uploads by session_id.
_GLOBAL_WIND_SESSIONS: dict[str, "OnlineWindCalibrator"] = {}
_GLOBAL_WIND_SESSION_LOCK = threading.Lock()


class WindCalibrationService:
    """Facade with one-shot calibration, chunk-invariance audit, sessions
    and the bridge to the existing CourseSafetyRanker."""

    def __init__(self, config: CalibrationConfig | None = None,
                 sessions: dict[str, "OnlineWindCalibrator"] | None = None) -> None:
        self.default_config = config
        self._sessions = sessions if sessions is not None else _GLOBAL_WIND_SESSIONS
        self._lock = _GLOBAL_WIND_SESSION_LOCK

    # -- core ---------------------------------------------------------------
    def calibrate(self, payload: dict[str, Any]) -> WindCalibrationResult:
        config = self.default_config or build_calibration_config(payload)
        readings = parse_wind_readings(payload)
        return calibrate_wind_readings(
            readings,
            config,
            sensor_id=str(payload.get("sensor_id", "BAY-MOUTH-01")),
            sailor_id=str(payload.get("sailor_id", "ANON")),
            hull_class=str(payload.get("hull_class", "")),
            max_wind_kt=payload.get("max_wind_kt"),
            request_ts=int(payload.get("request_ts", 0) or 0),
            chunk_count=len(payload.get("chunks") or []) if isinstance(payload.get("chunks"), (list, tuple)) else 1,
        )

    def calibrate_dict(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.calibrate(payload).to_dict()

    def invariance_report(self, payload: dict[str, Any]) -> dict[str, Any]:
        return chunk_order_invariance_report(payload)

    # -- sessions for chunked HTTP upload ----------------------------------
    def open_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        config = build_calibration_config(payload)
        session = OnlineWindCalibrator(
            sensor_id=str(payload.get("sensor_id", "BAY-MOUTH-01")),
            sailor_id=str(payload.get("sailor_id", "ANON")),
            hull_class=str(payload.get("hull_class", "")),
            max_wind_kt=payload.get("max_wind_kt"),
            request_ts=int(payload.get("request_ts", 0) or 0),
            session_id=str(payload.get("session_id") or ""),
            config=config,
        )
        with self._lock:
            self._sessions[session.session_id] = session
        response: dict[str, Any] = {"session_id": session.session_id, "chunk_count": 0}
        initial = payload.get("readings") or payload.get("chunk")
        if initial is not None:
            result = session.ingest(parse_wind_readings({"readings": initial}))
            response["result"] = result.to_dict()
            response["chunk_count"] = session.chunk_count
        return response

    def ingest_session(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise WindCalibrationError("UNKNOWN_CALIBRATION_SESSION", f"session {session_id!r} not found")
        chunk = payload.get("chunk", payload.get("readings", []))
        if isinstance(chunk, dict):
            chunk = [chunk]
        readings = parse_wind_readings({"readings": chunk})
        result = session.ingest(readings)
        return {"session_id": session_id, "chunk_count": session.chunk_count, "result": result.to_dict()}

    def finalize_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise WindCalibrationError("UNKNOWN_CALIBRATION_SESSION", f"session {session_id!r} not found")
        return {"session_id": session_id, "result": session.finalize().to_dict()}

    # -- ranking bridge: unit/bias-invariant scoring through the real ranker -
    def rank_with_calibration(
        self,
        payload: dict[str, Any],
        policy: Any | None = None,
        policy_path: str | None = None,
    ) -> dict[str, Any]:
        from ..course_safety_ranker import CourseSafetyRanker
        from ..regatta_policy_vault import RegattaPolicyVault
        from ..regatta_store import RegattaStore
        from ..sailor_ctx_prep import SailorContextPreparer

        wind_payload = payload.get("wind") if isinstance(payload.get("wind"), dict) else payload
        cal_result = self.calibrate(wind_payload)

        sailor_payload = payload["sailor"]
        candidates_raw = payload.get("candidates", [])
        preparer = SailorContextPreparer()
        ctx = preparer.prepare_single(sailor_payload)

        # Normalize each candidate gust's native unit first.  Candidates may
        # carry a per-item ``gust_unit`` tag (mixed feed) or fall back to the
        # request-wide ``candidate_gust_unit`` (default canonical kt).
        candidate_unit_default = str(
            wind_payload.get("candidate_gust_unit")
            or payload.get("candidate_gust_unit")
            or "kt"
        )
        normalized_raw: list[dict[str, Any]] = []
        for item in candidates_raw:
            if not isinstance(item, dict):
                normalized_raw.append(item)
                continue
            adjusted_item = dict(item)
            gust_raw = float(adjusted_item.get("gust_kt", 12.0))
            item_unit = str(
                adjusted_item.get("gust_unit")
                or adjusted_item.get("wind_unit")
                or adjusted_item.get("unit")
                or candidate_unit_default
            )
            adjusted_item["gust_kt"] = to_knots(gust_raw, item_unit)
            normalized_raw.append(adjusted_item)
        candidates = preparer.parse_candidates(normalized_raw)

        if bool(payload.get("calibrate_candidate_gust", True)):
            adjusted = []
            for cand in candidates:
                calibrated_gust = cal_result.model.apply(cand.gust_kt)
                adjusted.append(replace(cand, gust_kt=calibrated_gust))
            candidates = tuple(adjusted)

        if policy is None:
            vault = RegattaPolicyVault(RegattaStore(":memory:"), default_policy_path=policy_path)
            policy = vault.active_policy()
        rank_out = CourseSafetyRanker().rank_candidates(ctx, candidates, policy)

        return {
            "wind_calibration": cal_result.to_dict(),
            "sailor_id": ctx.sailor_id,
            "hull_class": ctx.hull_class,
            "policy_version": policy.version,
            "config_hash": policy.config_hash,
            "ranking_status": rank_out.status_code,
            "ordered_course_ids": [item.course_id for item in rank_out.accepted_courses],
            "accepted": [
                {
                    "course_id": item.course_id,
                    "zone_id": item.zone_id,
                    "beaufort_band": item.beaufort_band,
                    "calibrated_logit": item.calibrated_logit,
                    "calibrated_prob": item.calibrated_prob,
                    "is_ood": item.is_ood,
                    "rejection_reason": item.rejection_reason,
                }
                for item in rank_out.accepted_courses
            ],
            "rejected": [
                {
                    "course_id": item.course_id,
                    "zone_id": item.zone_id,
                    "calibrated_gust_kt": item.gust_kt,
                    "is_ood": item.is_ood,
                    "rejection_reason": item.rejection_reason,
                }
                for item in rank_out.rejected_courses
            ],
            "decision_action": cal_result.adjudication.action,
            "decision_code": cal_result.adjudication.decision_code,
            "decision_id": cal_result.adjudication.decision_id,
            "decision_basis": list(cal_result.adjudication.basis),
        }


# Convenience aliases following the repo's Facade naming habit.
WindCalibrator = WindCalibrationService
BayMouthWindCalibrator = WindCalibrationService
WindUnitBiasCalibrator = WindCalibrationService

# Functional aliases for callers that prefer verb-first names.
calibrate_wind = calibrate_wind_readings
calibrate_wind_batch = calibrate_wind_readings
adjudicate_wind = adjudicate_gust
