"""Compatibility wrapper for GPU monitoring services.

New code should import ``dashboard.services.system.gpu`` directly. This module
remains so older dashboard imports keep working during the reorganization.
"""

from dashboard.services.system.gpu import *  # noqa: F401,F403
