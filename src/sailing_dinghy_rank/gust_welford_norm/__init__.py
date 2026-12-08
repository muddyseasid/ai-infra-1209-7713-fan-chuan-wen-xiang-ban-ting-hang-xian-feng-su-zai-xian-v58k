"""Single-pass Welford gust and swell feature normalizer with batch-invariant masking."""

from .contracts import (
    ChannelWelfordStats,
    NormalizedTelemetryFrame,
    TELEMETRY_CHANNEL_NAMES,
    WelfordNormRequest,
)
from .service import (
    GustWelfordNormalizer,
    compute_welford_channel_stats,
    normalize_telemetry_batch,
    normalize_telemetry_sequence,
)

__all__ = [
    "ChannelWelfordStats",
    "NormalizedTelemetryFrame",
    "TELEMETRY_CHANNEL_NAMES",
    "WelfordNormRequest",
    "GustWelfordNormalizer",
    "compute_welford_channel_stats",
    "normalize_telemetry_batch",
    "normalize_telemetry_sequence",
]
