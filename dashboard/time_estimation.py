"""Compatibility wrapper for queue time estimation services.

New code should import ``dashboard.services.queues.time_estimation`` directly.
This module remains so older dashboard imports keep working during the
reorganization.
"""

from dashboard.services.queues.time_estimation import *  # noqa: F401,F403
