"""Which code the portal runs, and whether newer code is waiting.

A running Python server keeps the code it started with. The portal records
the checked-out branch and commit when it starts and compares them every
minute; when ``master`` has moved (``git pull``, or ``portal-update``), it
asks for its own restart, which happens as soon as no job is running.

Only ``master`` counts. The portal runs from the same folder people develop
in, so commits or branch switches on any other branch must never restart it
onto unfinished code.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

DEPLOY_BRANCH = "master"
GIT_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class CodeVersion:
    """The checked-out branch and commit.

    Attributes:
        branch: Branch name (``"HEAD"`` when detached).
        commit: Full commit hash.
    """

    branch: str
    commit: str


def _git_output(repo_root: Path, *args: str) -> str | None:
    """Run a read-only git command and return its stdout, or None on failure."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def read_code_version(repo_root: Path) -> CodeVersion | None:
    """Read the checked-out branch and commit.

    Args:
        repo_root: The portal's repository folder.

    Returns:
        The version, or None when git or the repository is unavailable.
    """
    branch = _git_output(Path(repo_root), "rev-parse", "--abbrev-ref", "HEAD")
    commit = _git_output(Path(repo_root), "rev-parse", "HEAD")
    if branch is None or commit is None:
        return None
    return CodeVersion(branch=branch, commit=commit)


def update_waiting(started: CodeVersion | None, current: CodeVersion | None) -> bool:
    """True when the deploy branch is checked out at a commit the portal lacks.

    Args:
        started: Version the portal started with.
        current: Version checked out now.

    Returns:
        Whether the portal should restart onto the current code.
    """
    if started is None or current is None:
        return False
    return current.branch == DEPLOY_BRANCH and current.commit != started.commit
