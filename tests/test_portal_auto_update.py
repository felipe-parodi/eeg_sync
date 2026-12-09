"""The portal restarts itself onto new code, and ``portal-update`` deploys it.

The running portal keeps the code it started with. It now watches the
checked-out commit: when ``master`` moves (``git pull``), it asks for its own
restart, which happens as soon as no job is running. Commits or branch
switches on any other branch never trigger it, because the portal runs from
the same folder people develop in.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import portal.app as portal_app
from portal import update
from portal.code_version import CodeVersion, read_code_version, update_waiting

# --- helpers ----------------------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    """Run git in ``cwd`` with a fixed identity and return its stdout."""
    result = subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "init.defaultBranch=master",
            *args,
        ],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _commit(repo: Path, name: str, text: str) -> str:
    (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", f"change {name}")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repos(tmp_path: Path) -> tuple[Path, Path]:
    """An ``origin`` repo and a ``portal`` clone of it, both on master.

    Returns:
        ``(origin, portal)`` working folders.
    """
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q")
    _commit(origin, "app.py", "v1")
    portal = tmp_path / "portal"
    _git(tmp_path, "clone", "-q", str(origin), str(portal))
    return origin, portal


@pytest.fixture
def job_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "jobs"
    root.mkdir()
    monkeypatch.setattr(portal_app, "JOB_ROOT", root)
    monkeypatch.delenv("PORTAL_AUTO_RESTART", raising=False)
    return root


# --- reading the code version -------------------------------------------------


def test_read_code_version_gives_branch_and_commit(repos) -> None:
    _, portal = repos

    version = read_code_version(portal)

    assert version == CodeVersion("master", _git(portal, "rev-parse", "HEAD"))


def test_read_code_version_none_outside_git(tmp_path: Path) -> None:
    assert read_code_version(tmp_path) is None


# --- when an update is waiting ------------------------------------------------


def test_new_master_commit_is_an_update() -> None:
    assert update_waiting(CodeVersion("master", "a"), CodeVersion("master", "b"))


def test_same_commit_is_not_an_update() -> None:
    assert not update_waiting(CodeVersion("master", "a"), CodeVersion("master", "a"))


def test_other_branches_never_trigger() -> None:
    # Someone checks out or commits to a feature branch in the portal folder.
    assert not update_waiting(CodeVersion("master", "a"), CodeVersion("feat/x", "b"))
    assert not update_waiting(CodeVersion("feat/x", "a"), CodeVersion("feat/x", "b"))


def test_back_to_master_from_a_branch_is_an_update() -> None:
    assert update_waiting(CodeVersion("feat/x", "a"), CodeVersion("master", "b"))


def test_unknown_version_is_not_an_update() -> None:
    assert not update_waiting(None, CodeVersion("master", "b"))
    assert not update_waiting(CodeVersion("master", "a"), None)


# --- the watcher --------------------------------------------------------------


def test_watcher_requests_restart_when_master_moves(repos, job_root) -> None:
    origin, portal = repos
    started = read_code_version(portal)
    _commit(origin, "app.py", "v2")
    _git(portal, "pull", "-q", "--ff-only")

    requested = portal_app.check_for_code_update(started, portal)

    assert requested
    assert portal_app.restart_flag_path().exists()


def test_watcher_quiet_without_new_code(repos, job_root) -> None:
    _, portal = repos
    started = read_code_version(portal)

    assert not portal_app.check_for_code_update(started, portal)
    assert not portal_app.restart_flag_path().exists()


def test_watcher_ignores_feature_branch_work(repos, job_root) -> None:
    _, portal = repos
    started = read_code_version(portal)
    _git(portal, "checkout", "-q", "-b", "feat/half-done")
    _commit(portal, "app.py", "work in progress")

    assert not portal_app.check_for_code_update(started, portal)
    assert not portal_app.restart_flag_path().exists()


def test_watcher_can_be_turned_off(
    repos, job_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin, portal = repos
    started = read_code_version(portal)
    _commit(origin, "app.py", "v2")
    _git(portal, "pull", "-q", "--ff-only")
    monkeypatch.setenv("PORTAL_AUTO_RESTART", "0")

    assert not portal_app.check_for_code_update(started, portal)
    assert not portal_app.restart_flag_path().exists()


def test_watcher_does_not_rewrite_a_pending_request(repos, job_root) -> None:
    origin, portal = repos
    started = read_code_version(portal)
    flag = portal_app.request_restart()
    flag.write_text("earlier request", encoding="utf-8")
    _commit(origin, "app.py", "v2")
    _git(portal, "pull", "-q", "--ff-only")

    assert not portal_app.check_for_code_update(started, portal)
    assert flag.read_text(encoding="utf-8") == "earlier request"


def test_fresh_start_drops_a_leftover_restart_request(job_root) -> None:
    # A request left from before this start is already satisfied: the
    # portal just started with the newest code.
    portal_app.request_restart()

    portal_app.clear_restart_request()

    assert not portal_app.restart_flag_path().exists()


# --- portal-update ------------------------------------------------------------


def test_update_pulls_and_requests_restart(repos, job_root) -> None:
    origin, portal = repos
    new_commit = _commit(origin, "app.py", "v2")

    result = update.update_portal(portal)

    assert result.status == "updated"
    assert _git(portal, "rev-parse", "HEAD") == new_commit
    assert any("change app.py" in line for line in result.commits)
    assert portal_app.restart_flag_path().exists()


def test_update_when_already_current(repos, job_root) -> None:
    _, portal = repos

    result = update.update_portal(portal)

    assert result.status == "up_to_date"
    assert not portal_app.restart_flag_path().exists()


def test_update_refuses_on_another_branch(repos, job_root) -> None:
    origin, portal = repos
    _git(portal, "checkout", "-q", "-b", "feat/x")
    _commit(origin, "app.py", "v2")

    result = update.update_portal(portal)

    assert result.status == "refused"
    assert "feat/x" in result.message
    assert "master" in result.message
    assert _git(portal, "rev-parse", "--abbrev-ref", "HEAD") == "feat/x"
    assert not portal_app.restart_flag_path().exists()


def test_update_refuses_when_branches_have_diverged(repos, job_root) -> None:
    origin, portal = repos
    _commit(origin, "app.py", "v2 on GitHub")
    local = _commit(portal, "other.py", "local commit not on GitHub")

    result = update.update_portal(portal)

    assert result.status == "refused"
    assert _git(portal, "rev-parse", "HEAD") == local
    assert not portal_app.restart_flag_path().exists()


def test_update_main_exit_codes(repos, job_root, capsys) -> None:
    origin, portal = repos
    _commit(origin, "app.py", "v2")

    assert update.main(["--repo", str(portal)]) == 0
    assert "restart" in capsys.readouterr().out.lower()

    _git(portal, "checkout", "-q", "-b", "feat/x")
    assert update.main(["--repo", str(portal)]) == 1


def test_restart_loop_exits_onto_new_master_code(
    repos, job_root, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    origin, portal = repos
    started = read_code_version(portal)
    _commit(origin, "app.py", "v2")
    _git(portal, "pull", "-q", "--ff-only")
    monkeypatch.setattr(portal_app, "REPO_ROOT", portal)
    monkeypatch.setattr(portal_app, "RESTART_POLL_S", 0.01)
    monkeypatch.setattr(portal_app, "CODE_CHECK_S", 0.0)
    monkeypatch.setattr(portal_app, "portal_is_idle", lambda: True)
    exits: list[int] = []

    def fake_exit(code: int) -> None:
        exits.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(portal_app.os, "_exit", fake_exit)

    with pytest.raises(SystemExit):
        asyncio.run(
            asyncio.wait_for(portal_app._restart_when_idle_loop(started), timeout=20)
        )

    assert exits == [portal_app.RESTART_EXIT_CODE]
