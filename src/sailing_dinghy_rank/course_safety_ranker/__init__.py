"""Shifted-Softmax course safety scoring, temperature calibration, and OOD rejection."""

from .contracts import (
    CourseRankOutput,
    CourseScoreItem,
    OODTelemetryProbe,
    StalePolicyCacheError,
)
from .service import (
    CourseSafetyRanker,
    compute_free_energy_score,
    shifted_log_sum_exp,
    shifted_softmax,
)

__all__ = [
    "CourseRankOutput",
    "CourseScoreItem",
    "OODTelemetryProbe",
    "StalePolicyCacheError",
    "CourseSafetyRanker",
    "compute_free_energy_score",
    "shifted_log_sum_exp",
    "shifted_softmax",
]
