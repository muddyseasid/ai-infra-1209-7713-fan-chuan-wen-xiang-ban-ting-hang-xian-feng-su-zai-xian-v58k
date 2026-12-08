"""Bay-mouth wind vane online calibration and gust adjudication subsystem.

Public entry points:

* :class:`WindCalibrationService` / :class:`WindCalibrator` — facade used by
  the HTTP route ``POST /api/wind/calibrate`` and the CLI ``calibrate-wind``.
* :class:`OnlineWindCalibrator` — stateful chunk/order tolerant streaming
  session whose finalize result equals the whole-batch calibration.
* :func:`calibrate_wind_readings` — pure whole-batch reference oracle.
* :func:`chunk_order_invariance_report` — chunking / out-of-order drift audit.
* :func:`WindCalibrationService.rank_with_calibration` — bridge to the existing
  :class:`~sailing_dinghy_rank.course_safety_ranker.CourseSafetyRanker` so
  unit/bias-invariant wind calibration drives score and order invariance.
"""

from .contracts import (
    ACTION_GUST_WARN,
    ACTION_RELEASE_CLEAR,
    CANONICAL_WIND_UNIT,
    DEFAULT_YOUTH_HULL_CLASSES,
    KNOTS_PER_MPS,
    MPS_PER_KNOT,
    WIND_UNIT_FACTORS,
    CalibratedWindFrame,
    CalibrationConfig,
    CalibrationModel,
    GustAdjudication,
    WindCalibrationError,
    WindMomentStats,
    WindReading,
    WindCalibrationResult,
)
from .service import (
    BayMouthWindCalibrator,
    JointMomentAccumulator,
    MomentAccumulator,
    OnlineWindCalibrator,
    WindCalibrationService,
    WindCalibrator,
    WindUnitBiasCalibrator,
    adjudicate_wind,
    calibrate_wind,
    calibrate_wind_batch,
    canonicalize_wind_value,
    chunk_order_invariance_report,
    compute_wind_moment_stats,
    convert_wind_speed,
    max_result_drift,
    semantic_fingerprint,
    parse_wind_readings,
    build_calibration_config,
    calibrate_wind_readings,
    adjudicate_gust,
    persist_wind_decision,
    resolve_ceiling_kt,
    to_knots,
)

__all__ = [
    # constants / codes
    "CANONICAL_WIND_UNIT",
    "KNOTS_PER_MPS",
    "MPS_PER_KNOT",
    "WIND_UNIT_FACTORS",
    "DEFAULT_YOUTH_HULL_CLASSES",
    "ACTION_GUST_WARN",
    "ACTION_RELEASE_CLEAR",
    # contracts
    "WindReading",
    "CalibrationConfig",
    "CalibrationModel",
    "WindMomentStats",
    "CalibratedWindFrame",
    "GustAdjudication",
    "WindCalibrationResult",
    "WindCalibrationError",
    # statistics / engines
    "MomentAccumulator",
    "JointMomentAccumulator",
    "OnlineWindCalibrator",
    "WindCalibrationService",
    "WindCalibrator",
    "BayMouthWindCalibrator",
    "WindUnitBiasCalibrator",
    # functions
    "to_knots",
    "canonicalize_wind_value",
    "convert_wind_speed",
    "resolve_ceiling_kt",
    "parse_wind_readings",
    "build_calibration_config",
    "compute_wind_moment_stats",
    "calibrate_wind_readings",
    "calibrate_wind",
    "calibrate_wind_batch",
    "adjudicate_gust",
    "adjudicate_wind",
    "max_result_drift",
    "semantic_fingerprint",
    "chunk_order_invariance_report",
    "persist_wind_decision",
]
