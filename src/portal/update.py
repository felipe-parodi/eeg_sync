"""Portal code-version tracking, one-step ``portal-update``, and restart CLI."""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

DEPLOY_BRANCH = "master"
GIT_TIMEOUT_S = 10.0
GIT_PULL_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class CodeVersion:
    """Checked-out git branch and commit hash."""

    branch: str
    commit: str


@dataclass
class UpdateResult:
    """Outcome of ``update_portal`` (``updated``, ``up_to_date``, or ``refused``)."""

    status: str
    message: str
    commits: list[str] = field(default_factory=list)


def _git(
    repo_root: Path, *args: str, timeout: float = GIT_PULL_TIMEOUT_S
) -> subprocess.CompletedProcess[str]:
    """Run a git command in ``repo_root`` without raising on non-zero exit."""
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def git_run(repo_root: Path, *args: str, timeout: float = GIT_TIMEOUT_S) -> str | None:
    """Run a read-only git command and return stripped stdout, or None on failure."""
    try:
        result = _git(repo_root, *args, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def read_code_version(repo_root: Path) -> CodeVersion | None:
    """Read the checked-out branch and commit, or None if unavailable."""
    root = Path(repo_root)
    branch = git_run(root, "rev-parse", "--abbrev-ref", "HEAD")
    commit = git_run(root, "rev-parse", "HEAD")
    if branch is None or commit is None:
        return None
    return CodeVersion(branch=branch, commit=commit)


def update_waiting(started: CodeVersion | None, current: CodeVersion | None) -> bool:
    """True when ``DEPLOY_BRANCH`` is checked out at a commit newer than ``started``."""
    if started is None or current is None:
        return False
    return current.branch == DEPLOY_BRANCH and current.commit != started.commit


def _request_restart_message(for_cli: bool = False) -> str:
    """Request a portal restart and return a plain-language timing note."""
    from portal import app as portal_app

    portal_app.request_restart()
    if portal_app.portal_is_idle():
        return (
            "Restart requested. No job is running, so the portal restarts within ~10 s."
            if for_cli
            else "No job is running, so the portal restarts within about 10 seconds."
        )
    if for_cli:
        return (
            "Restart requested. A job is running; the portal will restart as soon "
            "as it finishes (jobs waiting for parent labels do not block it)."
        )
    return "A job is running; the portal restarts as soon as it finishes."


def update_portal(repo_root: Path) -> UpdateResult:
    """Fast-forward ``master`` from GitHub and request a restart if it moved."""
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
    when = _request_restart_message(for_cli=False)
    plural = "" if len(commits) == 1 else "s"
    return UpdateResult(
        "updated",
        f"Updated to {after.commit[:7]} ({len(commits)} new commit{plural}). "
        f"Restart requested. {when} The public link stays the same.",
        commits,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``portal-update``."""
    from portal import app as portal_app

    parser = argparse.ArgumentParser(description="Update the portal from GitHub.")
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


def restart_main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``python -m portal.restart``."""
    from portal import app as portal_app

    parser = argparse.ArgumentParser(
        description="Ask the running portal to restart when idle."
    )
    parser.add_argument("--cancel", action="store_true", help="Withdraw the request.")
    args = parser.parse_args(argv)
    if args.cancel:
        portal_app.restart_flag_path().unlink(missing_ok=True)
        print("Restart request withdrawn.")
        return
    print(_request_restart_message(for_cli=True))


if __name__ == "__main__":
    raise SystemExit(main())
