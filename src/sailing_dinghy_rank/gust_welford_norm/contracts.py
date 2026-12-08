"""Contracts for Welford single-pass marine telemetry normalization."""

from __future__ import annotations

from dataclasses import dataclass

TELEMETRY_CHANNEL_NAMES: tuple[str, ...] = ("gust_kt", "swell_m", "cross_current_kt")

DEFAULT_REFERENCE_MEANS: tuple[float, float, float] = (14.5, 0.85, 1.1)
DEFAULT_REFERENCE_STDS: tuple[float, float, float] = (4.2, 0.32, 0.45)


@dataclass(frozen=True)
class ChannelWelfordStats:
    channel: str
    count: int
    mean: float
    m2: float
    variance: float
    std: float
    is_constant: bool


@dataclass(frozen=True)
class WelfordNormRequest:
    sailor_id: str
    telemetry_seq: tuple[tuple[float, float, float], ...]
    valid_mask: tuple[int, ...]
    eps: float = 1e-8
    use_reference_scale: bool = False


@dataclass(frozen=True)
class NormalizedTelemetryFrame:
    sailor_id: str
    channel_stats: tuple[ChannelWelfordStats, ...]
    normalized_seq: tuple[tuple[float, float, float], ...]
    pooled_z_vector: tuple[float, float, float]
    valid_count: int
    diagnostic_flags: tuple[str, ...]
