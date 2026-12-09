"""Bring the portal up to date with GitHub in one step.

Usage::

    uv run portal-update

Pulls the latest ``master`` and asks the running portal to restart onto it.
The restart waits until no job is uploading, queued or running; the public
link stays the same. (The portal also notices a plain ``git pull`` on master
by itself within about a minute; this command just does both at once.)

Refuses, without changing anything, when the portal folder is on another
branch or has local commits that are not on GitHub.
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from portal import app as portal_app
from portal.code_version import DEPLOY_BRANCH, read_code_version

GIT_PULL_TIMEOUT_S = 120.0


@dataclass
class UpdateResult:
    """Outcome of ``update_portal``.

    Attributes:
        status: ``"updated"``, ``"up_to_date"`` or ``"refused"``.
        message: Plain-language summary for the person running the command.
        commits: One line per new commit (newest first) when updated.
    """

    status: str
    message: str
    commits: list[str] = field(default_factory=list)


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=GIT_PULL_TIMEOUT_S,
        check=False,
    )


def update_portal(repo_root: Path) -> UpdateResult:
    """Fast-forward ``master`` from GitHub and request a restart if it moved.

    Args:
        repo_root: The portal's repository folder.

    Returns:
        What happened, in plain words.
    """
    repo_root = Path(repo_root)
    before = read_code_version(repo_root)
    if before is None:
        return UpdateResult(
            "refused", f"{repo_root} is not a git folder, or git is not installed."
        )
    if before.branch != DEPLOY_BRANCH:
        return UpdateResult(
            "refused",
            f'The portal folder is on branch "{before.branch}", not '
            f'"{DEPLOY_BRANCH}". Nothing was changed. Switch back with '
            f"`git checkout {DEPLOY_BRANCH}` and run this again.",
        )
    pull = _git(repo_root, "pull", "--ff-only")
    if pull.returncode != 0:
        detail = (pull.stderr or pull.stdout).strip()
        return UpdateResult(
            "refused",
            "Could not update from GitHub, so nothing was changed. This usually "
            "means the folder has local changes or commits that are not on "
            f"GitHub. Git said:\n{detail}",
        )
    after = read_code_version(repo_root)
    if after is None or after.commit == before.commit:
        return UpdateResult("up_to_date", "Already up to date; no restart needed.")
    log = _git(repo_root, "log", "--oneline", f"{before.commit}..{after.commit}")
    commits = [line for line in log.stdout.splitlines() if line.strip()]
    portal_app.request_restart()
    if portal_app.portal_is_idle():
        when = "No job is running, so the portal restarts within about 10 seconds."
    else:
        when = "A job is running; the portal restarts as soon as it finishes."
    return UpdateResult(
        "updated",
        f"Updated to {after.commit[:7]} ({len(commits)} new commit"
        f"{'' if len(commits) == 1 else 's'}). Restart requested. {when} "
        "The public link stays the same.",
        commits,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the update and print the outcome.

    Args:
        argv: Command-line arguments.

    Returns:
        0 when updated or already current, 1 when refused.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--repo",
        type=Path,
        default=portal_app.REPO_ROOT,
        help="Portal repository folder (default: this one).",
    )
    args = parser.parse_args(argv)
    result = update_portal(args.repo)
    print(result.message)
    for line in result.commits:
        print(f"  {line}")
    return 1 if result.status == "refused" else 0


if __name__ == "__main__":
    raise SystemExit(main())
