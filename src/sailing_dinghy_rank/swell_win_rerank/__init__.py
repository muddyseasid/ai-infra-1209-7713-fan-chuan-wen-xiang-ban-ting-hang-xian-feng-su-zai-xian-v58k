"""Half-open swell window filtering, time-validity reranking, and policy hash verification."""

from .contracts import (
    RerankedCourseSlot,
    StaleRerankPolicyError,
    SwellRerankReport,
    WindowBlockedCourse,
)
from .service import (
    SwellWindowReranker,
    half_open_windows_overlap,
    point_in_half_open_window,
)

__all__ = [
    "RerankedCourseSlot",
    "StaleRerankPolicyError",
    "SwellRerankReport",
    "WindowBlockedCourse",
    "SwellWindowReranker",
    "half_open_windows_overlap",
    "point_in_half_open_window",
]
