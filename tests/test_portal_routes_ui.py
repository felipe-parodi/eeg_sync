"""Route, template, XSS escaping, report file serving, and results zip download tests."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import portal.app as pa
import portal.jobs as pj
import tests.factories as tf
from tests.conftest import EVIL, EVIL_ESCAPED, csrf_token_for

JOB_ID = "job-001"
OLD_LAYOUT = "C:/old/layout/video_inference/output/portal_jobs"


def _has(text, pipe_needles):
    for n in pipe_needles.split("|"):
        assert n in text, n


def _ids(text, names):
    for name in names.split():
        assert f'id="{name}"' in text


def _job(root, jid, state="complete", msg="Done.", **kw):
    return tf.make_portal_job(
        root, jid, state=state, message=msg, with_config=False, **kw
    )


def _zip_job(root, jid, sid, *, state="complete", zip_bytes=b"PK-zip", stale=True):
    extra = {"result_zip": f"{OLD_LAYOUT}/{jid}/{sid}_results.zip"} if stale else None
    return tf.make_portal_job(
        root, jid, sid, state=state, status_extra=extra, zip_bytes=zip_bytes
    )


def _finished_job(root, block_name="storybook"):
    jdir = tf.make_portal_job(
        root,
        JOB_ID,
        "1012",
        message=f"Done {EVIL}",
        log_text=f"step 1 ok\n{EVIL} & done\n",
    )
    sdir = root / "1012"
    sdir.mkdir(parents=True, exist_ok=True)
    rows = [
        ("camera_a", block_name, 0.21, True),
        ("camera_b", "grocery", 0.9, False),
    ]
    df = pd.DataFrame(
        rows, columns=["camera_id", "block", "coverage_both", "low_coverage"]
    )
    df.insert(0, "session_id", "1012")
    df.to_csv(sdir / "session_metrics.csv", index=False)
    return jdir


def _anchor_job(root):
    extra = {"annotate_url": f"/jobs/{JOB_ID}/annotate"}
    jdir = _job(root, JOB_ID, "awaiting_annotation", "Label.", status_extra=extra)
    cam = jdir / "anchors" / "camera_a"
    cam.mkdir(parents=True)
    tracks = [
        {"track_id": 1, "color_bgr": [0, 255, 0]},
        {"track_id": 2, "color_bgr": [0, 165, 255]},
    ]
    entry = {
        "anchor_idx": 0,
        "image_filename": f'anchor_000.jpg"{EVIL}',
        "frame_idx": 10,
        "timestamp_s": 1.25,
        "tracks": tracks,
    }
    (cam / "manifest.json").write_text(json.dumps([entry]), encoding="utf-8")
    return jdir


def _gaze_job(root):
    tf.make_camera_dir(
        root / "1012",
        "camera_a",
        n_frames=120,
        fps=6.0,
        start_s=100.0,
        with_tracks=True,
    )
    jdir = _job(root, JOB_ID)
    blk = [{"name": EVIL, "start_s": 100.0, "end_s": 119.0}]
    cfg = {
        "session_id": "1012",
        "frame_rate": 6.0,
        "blocks_by_camera": {"camera_a": blk},
    }
    (jdir / "job_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return jdir


@pytest.fixture
def report_session(portal_env):
    s = tf.make_session_dir(portal_env, "1019v3", (0.9,))
    html = (
        "<!doctype html><html><head><title>r</title></head>"
        '<body class="r"><h1>Session report</h1>'
        '<img src="camera_a/fig.png"></body></html>'
    )
    (s / "report.html").write_text(html, encoding="utf-8")
    (s / "camera_a" / "fig.png").write_bytes(b"\x89PNG fake")
    (s / "camera_a" / "overlay_storybook.mp4").write_bytes(bytes(range(256)))
    (s / "camera_a" / "gaze_heatmaps.npz").write_bytes(b"npz")
    (s / "camera_a" / "notes.py").write_text("x = 1", encoding="utf-8")
    (s / "camera_a" / "note.html").write_text("<body>x</body>", encoding="utf-8")
    other = tf.make_session_dir(portal_env, "other", (0.9,))
    (other / "secret.csv").write_text("secret\n", encoding="utf-8")
    return s


def test_overall_session_verdict():
    u3 = [0.9] * 3
    cases = [
        ({"coverage_both": [0.5, 0.9, 0.75]}, ("ok", "Looks OK")),
        ({"coverage_both": [0.49, 0.9]}, ("check", "Check 1 block")),
        ({"coverage_both": [0.1, 0.9, 0.2]}, ("check", "Check 2 blocks")),
        ({"coverage_both": [float("nan"), 0.9]}, ("check", "Check 1 block")),
        ({"coverage_both": []}, ("insufficient", "Not enough data")),
        ({"block": ["b1"]}, ("insufficient", "Not enough data")),
        (
            {
                "coverage_both": u3,
                "quality_verdict": ["usable", "check", "insufficient"],
            },
            ("insufficient", "Not enough data"),
        ),
        (
            {"coverage_both": u3, "quality_verdict": ["usable", "Check", "usable"]},
            ("check", "Check"),
        ),
        ({"coverage_both": u3, "quality_verdict": ["usable"] * 3}, ("ok", "Looks OK")),
    ]
    for data, expected in cases:
        assert pa.overall_session_verdict(pd.DataFrame(data)) == expected


def test_session_rows_and_task_override(portal_env, monkeypatch):
    p = portal_env
    old = tf.make_session_dir(p, "1019v3", (0.9,), cameras=("camera_a", "camera_b"))
    new = tf.make_session_dir(p, "1020v3", (0.2, 0.8))
    os.utime(old / "session_metrics.csv", (1_000_000_000, 1_000_000_000))
    os.utime(new / "session_metrics.csv", (1_700_000_000, 1_700_000_000))
    pj.write_status(p / "portal_jobs" / "job-1", {"state": "running"})
    (p / "session_20260101_1200").mkdir()
    (p / "all_sessions.csv").write_text("a\n1\n", encoding="utf-8")

    rows = pa.session_rows()
    assert [r["session_id"] for r in rows] == ["1020v3", "1019v3"]
    by = {r["session_id"]: r for r in rows}
    assert by["1019v3"]["cameras"] == ["A", "B"]
    assert by["1019v3"]["verdict_kind"] == "ok"
    assert by["1020v3"]["verdict_label"] == "Check 1 block"
    assert by["1020v3"]["processed"]

    s4 = tf.make_session_dir(
        p, "1019v4", (0.05, 0.08, 0.36), quality=("insufficient",) * 3
    )
    trow = dict(
        session_id="1019v4",
        camera_id="camera_a",
        task="grocery",
        quality_verdict="check",
    )
    pd.DataFrame([trow]).to_csv(s4 / "task_metrics.csv", index=False)
    assert {r["session_id"]: r for r in pa.session_rows()}["1019v4"][
        "verdict_label"
    ] == "Check"

    monkeypatch.setattr(pa, "OUTPUT_ROOT", p / "nope")
    assert pa.session_rows() == []


def test_job_times_dates_and_report_step(client, portal_env, tmp_path):
    jid = "20261121_180741_1018v4_11d48406"
    job = _job(portal_env, jid)
    ts = datetime(2026, 11, 21, 19, 2, 5).timestamp()
    os.utime(job / "status.json", (ts, ts))
    t = pa.job_times(job, "complete")
    assert t["submitted"] == "21 Nov 2026, 18:07"
    assert t["updated_label"] == "Finished"
    assert t["updated"] == "21 Nov 2026, 19:02"

    u = pa.job_times(_job(portal_env, "a-done", "running"), "running")
    assert u["submitted"] == "" and u["updated_label"] == "Last update"
    assert "21 Nov 2026, 18:07" in client.get("/").text
    assert "21 Nov 2026, 18:07" in client.get(f"/jobs/{jid}").text

    blk = [pj.SessionBlock("grocery", 0.0, 60.0)]
    cfg = tf.make_job_config(
        tmp_path, job_id="j", session_id="1019v3", two_cameras=False, blocks=blk
    )
    cmd = pj.build_session_report_step(cfg).argv
    assert Path(cmd[cmd.index("--all-sessions-root") + 1]) == tmp_path / "output"


def test_login_page_and_protected_routes(anon_client, report_session, portal_env):
    r = anon_client.get("/login")
    assert r.status_code == 200 and 'id="logout-button"' not in r.text
    _has(
        r.text,
        '<title>Login</title>|Video Processing Portal|<form method="post" action="/login">|id="password"',
    )

    _zip_job(portal_env, "j1", "1019v3")
    (portal_env / "all_sessions_task_metrics.csv").write_text("x\n", encoding="utf-8")
    paths = [
        "/",
        "/new",
        "/sessions/1019v3",
        "/sessions/1019v3/files/camera_a/fig.png",
        "/sessions/1019v3/download",
        "/metrics/all_sessions_task_metrics.csv",
    ]
    for path in paths:
        resp = anon_client.get(path, follow_redirects=False)
        assert resp.status_code == 303 and resp.headers["location"] == "/login", path


def test_home_empty_populated_zips_pinning_and_escaping(client, portal_env):
    p = portal_env
    empty = client.get("/").text
    _has(
        empty,
        'No processed sessions yet.|No jobs yet.|id="logout-button"|'
        f"{pa.PORTAL_DISPLAY_NAME}|{csrf_token_for(client)}|"
        'href="/metrics/all_sessions_task_metrics.csv"|Download study task table',
    )

    tf.make_session_dir(p, "1019v3", (0.9, 0.95))
    tf.make_session_dir(p, "1020v3", (0.1, 0.2, 0.9))
    tf.make_session_dir(p, "odd&name'x", (0.9,))
    _zip_job(p, "j1019", "1019v3", zip_bytes=b"x" * 3_000_000)
    (p / "session_20260101_1200").mkdir()
    _job(p, "a-done", "complete", "Finished.")
    _job(p, "b-run", "running", "Finding people.")
    _job(p, "c-wait", "awaiting_annotation", "Label please.")
    _job(p, "d-xss", "failed", EVIL)

    resp = client.get("/")
    assert resp.status_code == 200
    txt = resp.text
    _has(
        txt,
        '<title>Sessions</title>|href="/sessions/1019v3"|href="/sessions/1020v3"|'
        'href="/sessions/1019v3/download"|3.0 MB|Looks OK|Check 2 blocks|'
        'href="/new"|New session|href="/metrics/all_sessions.csv"|'
        "Download all sessions table|What the results contain|Movement synchrony|"
        'href="/jobs/b-run"|href="/jobs/c-wait"|Finding people.|Running|'
        f"Waiting for you|Done|{EVIL_ESCAPED}|odd&amp;name&#39;x",
    )
    assert "session_20260101_1200" not in txt
    assert 'href="/sessions/1020v3/download"' not in txt
    assert (
        EVIL not in txt and "odd&name'x" not in txt and 'href="/sessions/odd' not in txt
    )
    assert txt.index("/jobs/b-run") < txt.index("/jobs/a-done")
    assert txt.index("/jobs/c-wait") < txt.index("/jobs/a-done")


def test_new_session_page_renders_upload_form_and_drag_targets(client):
    resp = client.get("/new")
    assert resp.status_code == 200
    t = resp.text
    _ids(
        t,
        "upload-form logout-button session_id blocks_text_a blocks_text_b exclusions_text_a exclusions_text_b upload-status upload-progress",
    )
    _has(
        t,
        "<title>New session</title>|Video Processing Portal|"
        'data-file-input="video_a"|data-file-input="video_b"|'
        'id="video_a" class="file-input-native" name="video_a" type="file" accept=|'
        'id="video_b" class="file-input-native" name="video_b" type="file" accept=|'
        "Drop GoPro Video A here|Drop GoPro Video B here|Choose at least one GoPro video|"
        'Video A tasks|Video B tasks|src="/static/index.js"|'
        f'const CSRF_TOKEN = "{csrf_token_for(client)}";',
    )


def test_job_detail_log_annotate_and_gaze_pages(client, portal_env):
    p = portal_env
    _finished_job(p, block_name=EVIL)
    det = client.get(f"/jobs/{JOB_ID}")
    assert det.status_code == 200 and EVIL not in det.text
    _has(
        det.text,
        f"<title>Job {JOB_ID}</title>|Both people tracked, per block|21%|90%|"
        f'Low: check the overlay clips|href="/jobs/{JOB_ID}/gaze-label"|'
        f'href="/jobs/{JOB_ID}/log"|href="/"|Done {EVIL_ESCAPED}|<td>{EVIL_ESCAPED}</td>',
    )

    log = client.get(f"/jobs/{JOB_ID}/log")
    assert log.status_code == 200 and EVIL not in log.text
    _has(log.text, f"<title>Job Log</title>|<pre>|step 1 ok|{EVIL_ESCAPED} &amp; done")

    _job(p, "j-xss", "<b>failed</b>", f"{EVIL}.mov")
    xss = client.get("/jobs/j-xss").text
    assert EVIL not in xss and f"{EVIL_ESCAPED}.mov" in xss
    assert "&lt;b&gt;failed&lt;/b&gt;" in xss

    _job(p, "j-run", "running", "Tracking poses.")
    run = client.get("/jobs/j-run").text
    _has(
        run,
        'This page updates by itself while the job runs.|<script src="/static/job.js"></script>',
    )
    assert "/annotate" not in run
    assert client.get("/jobs/j-run/log").status_code == 404
    assert client.get("/jobs/j-run/annotate").status_code == 404

    _anchor_job(p)
    assert f'href="/jobs/{JOB_ID}/annotate"' in client.get(f"/jobs/{JOB_ID}").text
    ann = client.get(f"/jobs/{JOB_ID}/annotate")
    assert ann.status_code == 200 and EVIL not in ann.text
    _has(
        ann.text,
        f"<title>Annotate {JOB_ID}</title>|annotate-form|/jobs/{JOB_ID}/annotations|"
        'class="anchor-card"|class="track-btn"|class="skip-btn"|'
        "Track 1 is parent|Track 2 is parent|frame 10 (t=1.25s)|"
        "background: rgba(0,255,0,0.12); color: #17202a;|"
        "background: rgba(255,165,0,0.12); color: #17202a;|"
        f"Submit annotations and continue processing|{csrf_token_for(client)}",
    )

    _gaze_job(p)
    gaze = client.get(f"/jobs/{JOB_ID}/gaze-label")
    assert gaze.status_code == 200
    assert "alert(1)</script>" not in gaze.text and 'style="color:' not in gaze.text
    _ids(gaze.text, "labeler cards save gaze-data")
    _has(
        gaze.text,
        f"<title>Gaze labels {JOB_ID}</title>|What are they looking at? ({JOB_ID})|"
        'The other person\'s face|"image_name": "frame_|/gaze-frames/|'
        'class="card gaze-intro"|class="annotate-progress" id="progress"|'
        f"{csrf_token_for(client)}",
    )


def test_static_assets_and_restrictions(client, anon_client, portal_env, tmp_path):
    _finished_job(portal_env)
    refs = lambda txt: re.findall(r'(?:href|src)="(/static/[^"]+)"', txt)  # noqa: E731
    login = anon_client.get("/login")
    assert login.status_code == 200
    assert all(anon_client.get(h).status_code == 200 for h in refs(login.text))

    for page in ("/login", "/", "/new", f"/jobs/{JOB_ID}", f"/jobs/{JOB_ID}/log"):
        r = client.get(page)
        assert r.status_code == 200
        assert all(client.get(h).status_code == 200 for h in refs(r.text))

    css = anon_client.get("/static/portal.css")
    js = anon_client.get("/static/index.js")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert anon_client.get("/static/missing.js").status_code == 404
    assert anon_client.get("/static/../app.py").status_code == 404

    sdir = Path(pa.__file__).with_name("static")
    assert sdir.is_dir()
    assert {f.suffix for f in sdir.rglob("*") if f.is_file()} <= {".css", ".js"}

    cdir = tmp_path / "custom_static"
    cdir.mkdir()
    for nm, body in (
        ("site.css", "body{}"),
        ("page.js", "1;"),
        ("secret.py", "x=1"),
        ("notes.html", "<p>x</p>"),
    ):
        (cdir / nm).write_text(body, encoding="utf-8")
    mini = FastAPI()
    mini.mount("/static", pa.PortalStaticFiles(directory=cdir), name="static")
    mc = TestClient(mini)
    assert mc.get("/static/site.css").status_code == 200
    assert mc.get("/static/page.js").status_code == 200
    for bad in ("/static/secret.py", "/static/notes.html", "/static/"):
        assert mc.get(bad).status_code == 404


def test_session_report_bar_files_and_study_table(client, report_session, portal_env):
    redir = client.get("/sessions/1019v3", follow_redirects=False)
    assert redir.status_code in (302, 303, 307)
    assert redir.headers["location"] == "/sessions/1019v3/files/report.html"

    no_zip = client.get("/sessions/1019v3/files/report.html").text
    assert "portal-bar" in no_zip and "/sessions/1019v3/download" not in no_zip

    _zip_job(portal_env, "j1019", "1019v3", zip_bytes=b"x" * 1_200_000)
    on_disk = (report_session / "report.html").read_text(encoding="utf-8")
    rep = client.get("/sessions/1019v3/files/report.html")
    assert rep.status_code == 200 and rep.headers["content-type"].startswith(
        "text/html"
    )
    _has(
        rep.text,
        'src="camera_a/fig.png"|href="/sessions/1019v3/download"|1.2 MB|href="/"',
    )
    assert rep.text.index("portal-bar") < rep.text.index("<h1>Session report</h1>")
    assert (report_session / "report.html").read_text("utf-8") == on_disk
    assert "portal-bar" not in on_disk

    assert (
        client.get("/sessions/1019v3/files/camera_a/note.html").text == "<body>x</body>"
    )
    fig = client.get("/sessions/1019v3/files/camera_a/fig.png")
    assert fig.status_code == 200 and fig.content == b"\x89PNG fake"
    assert fig.headers["content-type"].startswith("image/png")

    clip = client.get(
        "/sessions/1019v3/files/camera_a/overlay_storybook.mp4",
        headers={"Range": "bytes=0-9"},
    )
    assert clip.status_code == 206 and clip.content == bytes(range(10))
    assert clip.headers["content-type"].startswith("video/mp4")

    assert client.get("/metrics/all_sessions_task_metrics.csv").status_code == 404
    csv_txt = "session_id,camera_id,task\n1019v3,camera_a,grocery\n"
    (portal_env / "all_sessions_task_metrics.csv").write_text(csv_txt, encoding="utf-8")
    csv = client.get("/metrics/all_sessions_task_metrics.csv")
    assert csv.status_code == 200 and csv.headers["content-type"].startswith("text/csv")
    assert "all_sessions_task_metrics.csv" in csv.headers["content-disposition"]
    assert "1019v3,camera_a,grocery" in csv.text


def test_session_files_reject_bad_paths_and_escapes(client, report_session):
    bad = (
        "/sessions/1019v3/files/..%2Fother%2Fsecret.csv "
        "/sessions/1019v3/files/camera_a%2F..%2F..%2Fother%2Fsecret.csv "
        "/sessions/1019v3/files/%2E%2E/other/secret.csv "
        "/sessions/1019v3/files/camera_a/notes.py "
        "/sessions/1019v3/files/camera_a/gaze_heatmaps.npz "
        "/sessions/1019v3/files/camera_a/missing.png "
        "/sessions/1019v3/files/camera_a /sessions/nope/files/report.html "
        "/sessions/portal_jobs/files/report.html /sessions/nope"
    ).split()
    for path in bad:
        assert client.get(path, follow_redirects=False).status_code == 404, path
    secret = report_session.parent / "other" / "secret.csv"
    assert client.get(f"/sessions/1019v3/files/{secret.as_posix()}").status_code == 404
    link = report_session / "camera_a" / "linked.csv"
    try:
        link.symlink_to(secret)
    except OSError:
        pytest.skip("creating symlinks is not permitted here")
    assert client.get("/sessions/1019v3/files/camera_a/linked.csv").status_code == 404


def test_result_zip_path_resolution(tmp_path):
    j1 = _zip_job(tmp_path, "20261121_163407_1011v4_cf", "1011v4", stale=True)
    assert not Path(pj.read_status(j1)["result_zip"]).exists()
    assert pj.result_zip_path(j1) == j1 / "1011v4_results.zip"
    j2 = _zip_job(tmp_path, "j2", "1012v4", stale=False)
    assert pj.result_zip_path(j2) == j2 / "1012v4_results.zip"
    j3 = _zip_job(tmp_path, "j3", "1013v4", stale=False)
    (j3 / "job_config.json").unlink()
    win = r"C:\old\portal_jobs\j3\1013v4_results.zip"
    pj.write_status(j3, {"state": "complete", "result_zip": win})
    assert pj.result_zip_path(j3) == j3 / "1013v4_results.zip"

    assert (
        pj.result_zip_path(_zip_job(tmp_path, "j4", "1014v4", zip_bytes=None)) is None
    )

    outside = tmp_path / "elsewhere.zip"
    outside.write_bytes(b"secret")
    j5 = _zip_job(tmp_path, "j5", "1015v4", zip_bytes=None, stale=False)
    pj.write_status(j5, {"state": "complete", "result_zip": str(outside)})
    assert pj.result_zip_path(j5) is None


def test_job_and_session_zip_downloads(client, portal_env):
    p = portal_env
    _zip_job(p, "j1011", "1011v4", zip_bytes=b"x" * 2_500_000)
    _has(
        client.get("/jobs/j1011").text,
        'href="/jobs/j1011/download"|Download results zip|2.5 MB',
    )
    dl = client.get("/jobs/j1011/download")
    assert dl.status_code == 200 and len(dl.content) == 2_500_000
    assert "1011v4_results.zip" in dl.headers["content-disposition"]

    _zip_job(p, "j_nozip", "1011v4", zip_bytes=None)
    assert client.get("/jobs/j_nozip/download").status_code == 404
    assert "Download results zip" not in client.get("/jobs/j_nozip").text

    tf.make_session_dir(p, "1016v4")
    _zip_job(p, "20261101_000000_1016v4_a", "1016v4", zip_bytes=b"old run")
    _zip_job(p, "20261121_000000_1016v4_b", "1016v4", zip_bytes=b"new run")
    _zip_job(p, "20261125_000000_other_c", "other", zip_bytes=b"other")
    sdl = client.get("/sessions/1016v4/download")
    assert sdl.status_code == 200 and sdl.content == b"new run"
    assert "1016v4_results.zip" in sdl.headers["content-disposition"]

    tf.make_session_dir(p, "1017v4")
    _zip_job(p, "20261101_000000_1017v4_a", "1017v4", zip_bytes=b"old run")
    _zip_job(p, "20261121_000000_1017v4_b", "1017v4", state="failed", zip_bytes=None)
    assert client.get("/sessions/1017v4/download").status_code == 404
    assert client.get("/sessions/nope/download").status_code == 404
