"""Tests for job progress, failure messages, anchor/gaze labels, and optional check clips."""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import portal.app as pa
import portal.jobs as pj
import tests.factories as tf
import video_analysis.visualize_pose_tracks as viz
from gaze_analysis.config import SessionBlock as GazeBlock
from portal import gaze_labels as gl
from portal import run_log
from tests.conftest import csrf_headers_for

JOB_ID = "job-001"
RAW_CMD = "Command '['python', '-m', 'video_analysis.pose_metrics']' returned"
LABEL_PAYLOAD = {
    "annotations": {
        "camera_a": [
            {"anchor_idx": 1, "parent_track_id": 1, "child_track_id": 0},
            {"anchor_idx": 2, "skipped": True},
        ]
    }
}


def _has(text, pipe_needles):
    for n in pipe_needles.split("|"):
        assert n in text, n


@pytest.fixture(autouse=True)
def _stub_probes(monkeypatch):
    monkeypatch.setattr(pj, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(run_log, "_git_commit", lambda: "abc123")
    monkeypatch.setattr(run_log, "_gpu_names", lambda: [])


@pytest.fixture
def launches(monkeypatch):
    seen: list[str] = []
    stub = lambda jid, _d: seen.append(jid)  # noqa: E731
    monkeypatch.setattr(pa, "resume_portal_job_phase2_background", stub)
    return seen


def _jdir(root):
    return root / "portal_jobs" / JOB_ID


def _failed_job(root):
    err = subprocess.CalledProcessError(
        1, ["python", "-m", "video_analysis.pose_metrics"]
    )
    jdir = _jdir(root)
    pj.write_status(jdir, pj.failed_status("pose metrics camera_a", err))
    lines = [f"log line {i}" for i in range(50)] + [RAW_CMD + " <b>x</b>"]
    (jdir / "job.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return jdir


def _anchor_job(root, state="awaiting_annotation"):
    jdir = tf.make_portal_job(root, JOB_ID, state=state, message="x", with_config=False)
    cam = jdir / "anchors" / "camera_a"
    cam.mkdir(parents=True)
    b0, b1 = [863.0, 280.5, 959.0, 533.5], [538.5, 0.0, 706.5, 463.75]
    tr = [
        {"track_id": 0, "bbox_xyxy": b0, "color_bgr": [0, 255, 0]},
        {"track_id": 1, "bbox_xyxy": b1, "color_bgr": [0, 165, 255]},
    ]
    ent = [
        dict(
            anchor_idx=i,
            image_filename=f"anchor_{i:02d}.jpg",
            frame_idx=10 * i,
            timestamp_s=float(i),
            tracks=tr,
        )
        for i in (1, 2, 3)
    ]
    (cam / "manifest.json").write_text(json.dumps(ent), encoding="utf-8")
    return jdir


def _prep_phase2(tmp_path, monkeypatch, steps):
    cfg = tf.make_job_config(
        tmp_path, job_id=JOB_ID, include_gaze=False, parallel_cameras=False
    )
    cfg.job_dir.mkdir(parents=True, exist_ok=True)
    cfg.session_output_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pj, "achieved_session_frame_rate", lambda c: 5.0)
    monkeypatch.setattr(pj, "resolve_anchors_json_paths", lambda c: {})
    monkeypatch.setattr(
        pj, "build_phase2_steps", lambda c, anchors_json_by_camera=None: steps
    )
    return cfg


def _clip_camera(tmp_path, tracked_from_s):
    pytest.importorskip("cv2")
    cam = tf.make_camera_dir(
        tmp_path, "camera_a", n_frames=10, fps=5.0, image_size=(80, 60), with_jpegs=True
    )
    tcols = "frame_idx timestamp_s track_id track_label bbox_x1 bbox_y1 bbox_x2 bbox_y2 track_confidence".split()
    rows = [
        (0, t, 0, "parent", 1, 1, 20, 40, 0.9)
        for t in np.arange(tracked_from_s, tracked_from_s + 2, 0.2)
    ]
    pd.DataFrame(rows, columns=tcols).to_csv(cam / "tracks.csv", index=False)
    pcols = "timestamp_s track_id keypoint_name x_m y_m z_m keypoint_confidence".split()
    pd.DataFrame(columns=pcols).to_csv(cam / "pose.csv", index=False)
    return cam


def _post_labels(c, payload):
    return c.post(
        f"/jobs/{JOB_ID}/annotations", json=payload, headers=csrf_headers_for(c)
    )


def test_every_pipeline_step_maps_to_a_stage(tmp_path):
    cfg = tf.make_job_config(tmp_path, job_id=JOB_ID, include_gaze=True)
    extra = (
        "uploading|queued|finalize uploads|compression|extract anchors|"
        "awaiting annotation|phase 2 queued|refine keypoints camera_a|session report|results zip"
    ).split("|")
    steps = pj.build_phase1_steps(cfg) + pj.build_phase2_steps(cfg)
    for name in [s.name for s in steps] + extra:
        info = pj.describe_step(name)
        assert info["stage"] in pj.JOB_STAGE_KEYS, name
        assert info["message"] != "Working.", name
    exp = {"stage": "", "message": "Working.", "failure": "processing"}
    assert pj.describe_step("something new") == exp


@pytest.mark.parametrize(
    ("step", "stage", "msg"),
    [
        ("compression", "prepare", "Making the videos smaller for processing."),
        ("pose inference", "find_people", "Finding the people in every frame."),
        ("awaiting annotation", "label_parent", "Waiting for you"),
        ("filter tracks camera_a", "track_refine", "Video A: Following the parent"),
        ("smooth tracks camera_b", "track_refine", "Video B: Smoothing movement."),
        ("pose metrics camera_a", "measure", "Video A: Measuring movement."),
        ("overlay video camera_a story (end)", "measure", "Video A: Making short"),
        ("gaze inference camera_b", "measure", "Video B: Estimating where"),
        ("session report", "report", "Writing the session report."),
    ],
)
def test_describe_step_gives_stage_and_plain_message(step, stage, msg):
    info = pj.describe_step(step)
    assert info["stage"] == stage and info["message"].startswith(msg)


def test_friendly_failure_messages_and_support_contact(monkeypatch):
    cpe = subprocess.CalledProcessError(
        1, ["python", "-m", "video_analysis.pose_metrics"]
    )
    msg = pj.friendly_failure_message("pose metrics camera_a", cpe)
    assert msg.startswith("The job stopped while measuring movement for Video A.")
    assert "Command" not in msg and "python" not in msg

    ve = ValueError("The two videos ended up at different frames per second.")
    assert pj.friendly_failure_message("compression", ve) == (
        "The job stopped while preparing the videos. "
        "The two videos ended up at different frames per second."
    )

    monkeypatch.delenv("PORTAL_SUPPORT_CONTACT", raising=False)
    assert pj.friendly_failure_message("compression", cpe).endswith(
        "send them to Felipe."
    )
    monkeypatch.setenv("PORTAL_SUPPORT_CONTACT", "Dr. <Lab> Admin")
    assert pj.friendly_failure_message("compression", cpe).endswith(
        "send them to Dr. <Lab> Admin."
    )


def test_status_json_auth_missing_and_states(client, anon_client, portal_env):
    p = portal_env
    pj.write_status(_jdir(p), {"state": "running"})
    resp = anon_client.get(f"/jobs/{JOB_ID}/status.json", follow_redirects=False)
    assert resp.status_code in {303, 401}
    assert client.get("/jobs/nope/status.json").status_code == 404

    cams = {
        "camera_a": "Video A: Measuring movement.",
        "camera_b": "Video B: Smoothing movement.",
    }
    st_run = pj.running_status("pose metrics camera_a", phase=2, cameras=cams)
    pj.write_status(_jdir(p), st_run)
    run = client.get(f"/jobs/{JOB_ID}/status.json").json()
    assert run["state"] == "running" and run["polling"] is True
    assert run["stage"] == "measure" and run["chip_label"] == "Running"
    assert run["message"] == "Working on both videos at the same time."
    assert [s["key"] for s in run["stages"]] == list(pj.JOB_STAGE_KEYS)
    exp = dict(zip(pj.JOB_STAGE_KEYS, "done done done done done current todo".split()))
    assert {s["key"]: s["status"] for s in run["stages"]} == exp
    assert run["cameras"] == [
        {"video": "Video A", "message": cams["camera_a"]},
        {"video": "Video B", "message": cams["camera_b"]},
    ]
    assert run["annotate_url"] is None and "log_tail" not in run

    pj.write_status(_jdir(p), {"state": "awaiting_annotation"})
    wait = client.get(f"/jobs/{JOB_ID}/status.json").json()
    assert wait["polling"] is False
    assert wait["annotate_url"] == f"/jobs/{JOB_ID}/annotate"
    assert [s["key"] for s in wait["stages"] if s["status"] == "current"] == [
        "label_parent"
    ]

    pj.write_status(_jdir(p), {"state": "complete", "stage": "report"})
    done = client.get(f"/jobs/{JOB_ID}/status.json").json()
    assert done["polling"] is False
    assert {s["status"] for s in done["stages"]} == {"done"}


def test_failed_job_status_json_and_page_details(client, portal_env, monkeypatch):
    monkeypatch.setenv("PORTAL_SUPPORT_CONTACT", "<b>Lab</b>")
    _failed_job(portal_env)

    body = client.get(f"/jobs/{JOB_ID}/status.json").json()
    assert body["state"] == "failed" and "Command" not in body["message"]
    assert body["message"].startswith("The job stopped while measuring movement")
    assert "returned non-zero exit status" in body["error"]
    tail = body["log_tail"].splitlines()
    assert len(tail) == pa.FAILURE_LOG_LINES and tail[-1].startswith(RAW_CMD)
    prog = {s["key"]: s["status"] for s in body["stages"]}
    assert prog["measure"] == "failed" and prog["track_refine"] == "done"
    assert prog["report"] == "todo"

    txt = client.get(f"/jobs/{JOB_ID}").text
    head = txt.split('id="job-message"', 1)[1].split("</p>", 1)[0]
    _has(
        head,
        "The job stopped while measuring movement for Video A.|send them to &lt;b&gt;Lab&lt;/b&gt;.",
    )
    assert "Command" not in head and "/static/job.js" not in txt
    assert "<summary>Show technical details</summary>" in txt
    details = txt.split("<details", 1)[1].split("</details>", 1)[0]
    _has(details, "returned non-zero exit status|log line 49|&lt;b&gt;x&lt;/b&gt;")
    assert "log line 5\n" not in details


def test_job_page_stages_notes_and_results_button(client, portal_env):
    p = portal_env
    s = tf.make_session_dir(p, "P001c", (0.9,), blocks=("free_play",))
    jdir = tf.make_portal_job(p, JOB_ID, "P001c", status_extra={"stage": "report"})
    pj.add_job_note(jdir, "Check clip not made (Video A, story).")

    no_rep = client.get(f"/jobs/{JOB_ID}").text
    assert "Open results" not in no_rep
    _has(no_rep, "<h3>Notes</h3>|Check clip not made (Video A, story).")

    (s / "report.html").write_text("<html></html>", encoding="utf-8")
    _has(
        client.get(f"/jobs/{JOB_ID}").text,
        'class="button-link" href="/sessions/P001c"|Open results',
    )

    pj.write_status(jdir, pj.running_status("pose inference", phase=1))
    run = client.get(f"/jobs/{JOB_ID}").text
    _has(
        run,
        'class="stage stage--current" data-stage="find_people"|'
        'class="stage stage--done" data-stage="prepare"|'
        'class="stage stage--todo" data-stage="report"|'
        "Finding the people in every frame.",
    )
    assert "Phase 1 step" not in run and "Open results" not in run


@pytest.mark.parametrize(
    ("parallel", "failing", "stage", "phrase"),
    [
        (
            False,
            "pose metrics camera_a",
            "measure",
            "The job stopped while measuring movement for Video A.",
        ),
        (
            True,
            "smooth tracks camera_a",
            "track_refine",
            "smoothing movement for Video A",
        ),
    ],
)
def test_phase2_failure_names_stage(
    tmp_path, monkeypatch, parallel, failing, stage, phrase
):
    cam2 = "camera_b" if parallel else "camera_a"
    steps = [
        pj.CommandStep("smooth tracks camera_a", ["x"], "camera_a"),
        pj.CommandStep(f"pose metrics {cam2}", ["x"], cam2),
    ]
    cfg = _prep_phase2(tmp_path, monkeypatch, steps)
    cfg.parallel_cameras = parallel

    def fake_run(step, cwd, log_path):
        if step.name == failing:
            raise subprocess.CalledProcessError(1, ["python", "-m", "pose_metrics"])

    monkeypatch.setattr(pj, "run_command_step", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        pj.resume_portal_job_phase2(cfg, tmp_path)

    st = pj.read_status(cfg.job_dir)
    assert st["state"] == "failed" and st["stage"] == stage
    assert st["failed_step"] == failing and phrase in st["message"]
    assert (
        "Command" not in st["message"]
        and "returned non-zero exit status" in st["error"]
    )


def test_background_wrapper_keeps_the_pipeline_failure_message(portal_env, monkeypatch):
    jdir = _jdir(portal_env)
    err = subprocess.CalledProcessError(1, ["python"])
    pj.write_status(jdir, pj.failed_status("pose inference", err))
    boom = lambda *a, **k: (_ for _ in ()).throw(err)  # noqa: E731
    monkeypatch.setattr(pa, "_run_with_job_lock", boom)
    pa.resume_portal_job_phase2_background(JOB_ID, jdir)
    st = pj.read_status(jdir)
    assert st["failed_step"] == "pose inference"
    assert "finding the people" in st["message"]


def test_overlay_steps_are_optional_and_failure_completes_job(tmp_path, monkeypatch):
    full = pj.build_phase2_steps(tf.make_job_config(tmp_path, job_id=JOB_ID))
    ov = [s for s in full if s.name.startswith("overlay video")]
    assert ov and all(s.optional for s in ov)
    assert not any(s.optional for s in full if s not in ov)

    steps = [
        pj.CommandStep("pose metrics camera_a", ["x"], "camera_a"),
        pj.CommandStep(
            "overlay video camera_a story (end)", ["x"], "camera_a", optional=True
        ),
        pj.CommandStep("gaze inference camera_a", ["x"], "camera_a"),
    ]
    cfg = _prep_phase2(tmp_path, monkeypatch, steps)
    ran: list[str] = []

    def fake_run(step, cwd, log_path):
        ran.append(step.name)
        if step.name.startswith("overlay video"):
            raise subprocess.CalledProcessError(1, ["python"])

    monkeypatch.setattr(pj, "run_command_step", fake_run)
    pj.resume_portal_job_phase2(cfg, tmp_path)

    st = pj.read_status(cfg.job_dir)
    assert st["state"] == "complete" and Path(st["result_zip"]).exists()
    assert ran[-2:] == ["gaze inference camera_a", "session report"]
    notes = pj.read_job_notes(cfg.job_dir)
    assert len(notes) == 1 and "Video A, story end clip" in notes[0]


def test_overlay_renders_raw_frames_and_rejects_past_video_end(tmp_path):
    def cfg(cam, start, end):
        return viz.VisualizationConfig(
            camera_dir=str(cam),
            output_video=str(cam / "clip.mp4"),
            pose_csv="pose.csv",
            tracks_csv="tracks.csv",
            start_time=start,
            end_time=end,
        )

    c1 = _clip_camera(tmp_path / "empty", tracked_from_s=100.0)
    res = viz.render_pose_track_video(cfg(c1, "0:00", "0:01.8"))
    assert res["rendered_frames"] == 10 and (c1 / "clip.mp4").stat().st_size > 0

    c2 = _clip_camera(tmp_path / "past", tracked_from_s=0.0)
    with pytest.raises(ValueError, match="No frames"):
        viz.render_pose_track_video(cfg(c2, "0:50", "1:00"))


def test_labels_accepted_once_and_second_submit_refused(client, portal_env, launches):
    jdir = _anchor_job(portal_env)
    assert _post_labels(client, LABEL_PAYLOAD).status_code == 200
    assert launches == [JOB_ID]
    ap = jdir / "anchors" / "camera_a" / "anchors.json"
    assert json.loads(ap.read_text("utf-8")) == [
        {"frame_idx": 10, "parent_track_id": 1, "child_track_id": 0},
        {"frame_idx": 20, "skipped": True},
    ]
    st = pj.read_status(jdir)
    assert st["state"] == "queued" and st["stage"] == "track_refine"

    second = _post_labels(client, LABEL_PAYLOAD)
    assert second.status_code == 409 and "already received" in second.json()["detail"]
    assert launches == [JOB_ID]


@pytest.mark.parametrize(
    "state", ["queued", "running", "complete", "failed", "uploading"]
)
def test_labels_refused_unless_waiting(client, portal_env, launches, state):
    jdir = _anchor_job(portal_env, state=state)
    resp = _post_labels(client, LABEL_PAYLOAD)
    assert resp.status_code == 409 and "Nothing was changed" in resp.json()["detail"]
    assert (
        launches == [] and not (jdir / "anchors" / "camera_a" / "anchors.json").exists()
    )
    assert pj.read_status(jdir)["state"] == state


@pytest.mark.parametrize(
    "payload", [{}, {"annotations": {}}, {"annotations": {"camera_a": []}}]
)
def test_empty_label_submission_is_refused(client, portal_env, launches, payload):
    jdir = _anchor_job(portal_env)
    resp = _post_labels(client, payload)
    assert resp.status_code == 409 and "No frames were labeled" in resp.json()["detail"]
    assert launches == [] and pj.read_status(jdir)["state"] == "awaiting_annotation"


def test_simultaneous_submits_launch_phase2_once(
    client, portal_env, launches, monkeypatch
):
    _anchor_job(portal_env)
    barrier, real_read = threading.Barrier(2, timeout=5), pa._read_anchor_manifests

    def synced(job_dir):
        m = real_read(job_dir)
        barrier.wait()  # synchronize both threads right before ANNOTATION_SUBMIT_LOCK
        return m

    monkeypatch.setattr(pa, "_read_anchor_manifests", synced)
    codes: list[int] = []

    def submit():
        other = TestClient(pa.app)
        other.cookies.set("portal_session", client.cookies["portal_session"])
        codes.append(_post_labels(other, LABEL_PAYLOAD).status_code)

    threads = [threading.Thread(target=submit) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(codes) == [200, 409] and launches == [JOB_ID]


def test_annotate_page_counter_boxes_new_tab_and_scripts(client, portal_env):
    jdir = _anchor_job(portal_env)
    txt = client.get(f"/jobs/{JOB_ID}/annotate").text
    _has(
        txt,
        'id="annotate-progress"|0 of 3 labeled|<h3>Video A</h3>|'
        'data-bbox="863,280.5,959,533.5"|data-bbox="538.5,0,706.5,463.75"|'
        f'<a href="/jobs/{JOB_ID}/anchors/camera_a/',
    )
    assert (
        txt.count('<svg aria-hidden="true"') == 3
        and txt.count('class="track-btn"') == 6
    )
    assert txt.count('class="skip-btn"') == 3
    assert txt.count('target="_blank" rel="noopener"') == 3

    mp = jdir / "anchors" / "camera_a" / "manifest.json"
    entries = json.loads(mp.read_text("utf-8"))
    for e in entries:
        for t in e["tracks"]:
            del t["bbox_xyxy"]
    mp.write_text(json.dumps(entries), encoding="utf-8")
    nb = client.get(f"/jobs/{JOB_ID}/annotate").text
    assert "data-bbox" not in nb and nb.count('class="track-btn"') == 6

    static = Path(pa.__file__).parent / "static"
    _has(
        (static / "annotate.js").read_text("utf-8"),
        "anchor_idx|parent_track_id|child_track_id|skipped|"
        'JSON.stringify({ annotations: payload })|form.dataset.csrfToken|"x-csrf-token": CSRF_TOKEN',
    )
    gaze_js = (static / "gaze_label.js").read_text("utf-8")
    _has(
        gaze_js,
        "frame_idx: Number(frame)|timestamp_s: it.timestamp_s|person,|target: v.target,|"
        'JSON.stringify({ labeler: document.getElementById("labeler").value, labels })|'
        '"x-csrf-token": D.csrf',
    )
    assert "point: v.point || null," in gaze_js


def _gaze_camera(tmp_path, n=600, child_from=0):
    cam = tf.make_camera_dir(tmp_path, "camera_a", n_frames=n, fps=6.0, start_s=100.0)
    cols = "frame_idx timestamp_s track_id track_label bbox_x1 bbox_y1 bbox_x2 bbox_y2 interpolated".split()
    rows = []
    for i in range(n):
        t = 100.0 + i / 6
        g = int(round(t * 6))
        rows.append((g, t, 0, "parent", 10, 10, 100, 300, False))
        if i >= child_from:
            rows.append((g, t, 1, "child", 200, 100, 260, 300, i % 50 == 0))
    pd.DataFrame(rows, columns=cols).to_csv(cam / "tracks_2d_smooth.csv", index=False)
    return cam


def test_gaze_labels_sampling_round_trip_and_targets(tmp_path):
    cam = _gaze_camera(tmp_path, child_from=300)
    blocks = [GazeBlock("a", 100.0, 150.0), GazeBlock("b", 150.0, 199.0)]
    items = gl.sample_gaze_label_frames(cam, blocks, frame_rate=6.0, n_frames=20)
    times = [it["timestamp_s"] for it in items]
    assert len(items) == 20 and times == sorted(times) and min(times) >= 150.0
    assert {it["block"] for it in items} == {"b"}
    assert items[0]["image_name"].startswith("frame_")
    assert set(items[0]["boxes"]) == {"parent", "child"}
    assert items == gl.sample_gaze_label_frames(
        cam, blocks, frame_rate=6.0, n_frames=20
    )

    lbl = {
        "frame_idx": 600,
        "timestamp_s": 100.0,
        "person": "child",
        "target": "partner_face",
        "point": [0.4, 0.3],
    }
    gl.save_gaze_labels(cam, [lbl], labeler="RA")
    assert gl.load_gaze_labels(cam) == [lbl]
    assert json.loads((cam / "gaze_labels.json").read_text("utf-8"))["labeler"] == "RA"
    assert "partner_face" in gl.GAZE_TARGETS
    assert all(isinstance(v, str) and v for v in gl.GAZE_TARGETS.values())

    for bad in (
        {"frame_idx": 1, "timestamp_s": 0.0, "person": "dog", "target": "object"},
        {"frame_idx": 1, "timestamp_s": 0.0, "person": "child", "target": "moon"},
        {
            "frame_idx": 1,
            "timestamp_s": 0.0,
            "person": "child",
            "target": "object",
            "point": [2.0, 0.1],
        },
    ):
        with pytest.raises(ValueError):
            gl.save_gaze_labels(tmp_path, [bad])
