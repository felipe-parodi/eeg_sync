"""Compatibility re-exports for code-version helpers (implemented in ``portal.update``)."""

from portal.update import (
    DEPLOY_BRANCH,
    GIT_TIMEOUT_S,
    CodeVersion,
    read_code_version,
    update_waiting,
)

__all__ = [
    "DEPLOY_BRANCH",
    "GIT_TIMEOUT_S",
    "CodeVersion",
    "read_code_version",
    "update_waiting",
]
