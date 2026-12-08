"""Compatibility alias package for the bay-mouth wind calibration subsystem.

The canonical implementation lives in
:mod:`sailing_dinghy_rank.wind_calibration`; this package re-exports its
contracts and service so alternate entry naming keeps working.
"""

from ..wind_calibration import *  # noqa: F401,F403
from ..wind_calibration import contracts as contracts  # noqa: F401
from ..wind_calibration import service as service  # noqa: F401
from ..wind_calibration.contracts import *  # noqa: F401,F403
from ..wind_calibration.service import *  # noqa: F401,F403
