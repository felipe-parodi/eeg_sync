"""Tests for portal job planning, execution, auth/CSRF, chunked uploads, and audit regressions."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import portal.app as pa
import portal.jobs as pj
import tests.factories as tf
from portal import run_log
from portal.gaze_labels import load_gaze_labels
from tests.conftest import make_fake_ffprobe

_REAL_CUDA_DEVICE_COUNT = pj._cuda_device_count


def _has(text, pipe_needles):
    for n in pipe_needles.split("|"):
        assert n in text, n


def _arg(argv, flag):
    return argv[argv.index(flag) + 1]


def _by_name(steps):
    return {s.name: s.argv for s in steps}


@pytest.fixture(autouse=True)
def _stub_probes(monkeypatch):
    monkeypatch.setattr(pj, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(run_log, "_git_commit", lambda: "abc123")
    monkeypatch.setattr(run_log, "_gpu_names", lambda: [])


def _meta(**kw):
    base = dict(
        job_id="job-001",
        created_at="2026-05-14T13:00:00",
        safe_session_id="P001c",
        blocks_text="free_play,1:00,2:00,green",
        exclusions_text="",
        video_a_name="gopro_a.mov",
        video_b_name="",
        video_a_size=1024,
        video_b_size=0,
        include_gaze=False,
    )
    base.update(kw)
    return pa.build_submission_metadata(**base)


def _write_ext(cfg, cam, fps):
    fdir = cfg.session_output_dir / cam / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    (fdir / "extraction_info.json").write_text(
        json.dumps({"achieved_frame_rate": fps}), encoding="utf-8"
    )


def _create_caches(cfg):
    for cam in ("camera_a", "camera_b"):
        p = cfg.session_output_dir / cam / "intermediate" / "detections.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")


def test_secrets_login_csrf_lock_and_legacy_route(portal_env, tmp_path, monkeypatch):
    mp = monkeypatch
    mp.delenv("PORTAL_PASSWORD", raising=False)
    mp.delenv("PORTAL_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="PORTAL_PASSWORD must be set"):
        pa.portal_password()
    with pytest.raises(RuntimeError, match="PORTAL_SECRET_KEY must be set"):
        pa.portal_secret_key()

    mp.setenv("PORTAL_PASSWORD", "test-password")
    mp.setenv("PORTAL_SECRET_KEY", "test-secret")
    mp.setenv("PORTAL_SESSION_TTL_SECONDS", "60")
    req_ip = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
    resp = pa.login(req_ip, "test-password")
    cookie = resp.headers["set-cookie"].lower()
    assert resp.status_code == 303 and len(pa.SESSION_TOKENS) == 1
    _has(cookie, "httponly|secure|samesite=strict|max-age=60")

    tok = pa.create_session_token()
    req = SimpleNamespace(
        cookies={"portal_session": tok},
        headers={"x-csrf-token": pa.csrf_token_for_session(tok)},
        url=SimpleNamespace(path="/uploads/init"),
    )
    assert pa.require_csrf(req) == tok
    for bad in ({}, {"x-csrf-token": "wrong"}):
        req.headers = bad
        with pytest.raises(pa.HTTPException) as err:
            pa.require_csrf(req)
        assert err.value.status_code == 403

    assert not any(getattr(r, "path", "") == "/submit" for r in pa.app.routes)
    seen: list[bool] = []
    pa._run_with_job_lock(tmp_path, lambda: seen.append(pa.JOB_RUN_LOCK.locked()))
    assert seen == [True] and not pa.JOB_RUN_LOCK.locked()


def test_chunked_job_failure_and_caller_csrf(portal_env, tmp_path, monkeypatch, capsys):
    jdir, udir = tmp_path / "job", tmp_path / "upload"
    jdir.mkdir()
    udir.mkdir()
    jid = "20260101_000000_PXXX_test"

    def _boom(*_a, **_k):
        raise RuntimeError("simulated subprocess failure")

    monkeypatch.setattr(pa, "_read_upload_meta", _boom)
    pa.run_chunked_portal_job(jid, udir, jdir)
    st = json.loads((jdir / "status.json").read_text("utf-8"))
    assert st["state"] == "failed" and "simulated subprocess failure" in st["error"]
    assert "simulated subprocess failure" not in st["message"]
    assert st["message"].startswith("The job stopped while")
    out = capsys.readouterr().out
    assert jid in out and "failed" in out.lower()

    first, second = pa.create_session_token(), pa.create_session_token()
    pa.SESSION_TOKENS[second].expires_at += 600
    cam = pa.JOB_ROOT / "job-001" / "anchors" / "camera_a"
    cam.mkdir(parents=True)
    tr = [{"track_id": 1, "color_bgr": [0, 255, 0]}]
    ent = dict(
        anchor_idx=0, image_filename="a.jpg", frame_idx=10, timestamp_s=1.25, tracks=tr
    )
    (cam / "manifest.json").write_text(json.dumps([ent]), encoding="utf-8")
    txt = pa.annotate_job("job-001", first).body.decode("utf-8")
    assert pa.csrf_token_for_session(first) in txt
    assert pa.csrf_token_for_session(second) not in txt


def test_submission_metadata_full_variants_and_limits(monkeypatch):
    assert pj.PORTAL_DEFAULT_MAX_PERSONS == 2
    m = _meta(
        exclusions_text="1:20,1:30,experimenter entered",
        video_b_name="gopro_b.mp4",
        video_b_size=2048,
        include_gaze=True,
    )
    assert m["portal_name"] == "Video Processing Portal"
    assert m["session_id"] == "P001c" and "email" not in m
    raw = m["raw_inputs"]
    assert (
        raw["analysis_blocks_text"]
        == raw["analysis_blocks_text_a"]
        == raw["analysis_blocks_text_b"]
        == "free_play,1:00,2:00,green"
    )
    assert raw["extra_person_windows_text"] == "1:20,1:30,experimenter entered"
    assert m["input_analysis_blocks"][0]["name"] == "free_play"
    assert m["extra_person_windows"][0]["reason"] == "experimenter entered"
    assert [b["name"] for b in m["analysis_blocks"]] == [
        "free_play_part1",
        "free_play_part2",
    ]
    assert m["videos"]["camera_a"]["original_filename"] == "gopro_a.mov"
    assert m["videos"]["camera_b"]["size_bytes"] == 2048
    assert m["analysis_blocks_by_camera"]["camera_a"][0]["name"] == "free_play_part1"
    assert m["analysis_blocks_by_camera"]["camera_b"][0]["name"] == "free_play_part1"
    p = m["processing"]
    assert p["include_gaze"] is True and p["analysis_window_only"] is True
    assert p["compression_encoders"] == ["h264_nvenc"] and p["max_persons"] == 2
    assert (
        p["frame_rate"] == pj.PORTAL_DEFAULT_FRAME_RATE
        and p["pose_model"] == pj.PORTAL_DEFAULT_MODEL_PATH
    )
    assert (
        p["tracker_backend"] == "offline" and p["tracker_name"] == "two_person_offline"
    )

    one = _meta()
    assert set(one["videos"]) == {"camera_a"} == set(one["analysis_blocks_by_camera"])
    with pytest.raises(ValueError, match="At least one GoPro video"):
        _meta(video_a_name="", video_a_size=0)
    monkeypatch.setenv("PORTAL_MAX_JOB_UPLOAD_BYTES", "100")
    with pytest.raises(ValueError, match="per-job limit"):
        _meta(video_a_size=101)
    monkeypatch.delenv("PORTAL_MAX_JOB_UPLOAD_BYTES")

    kw = dict(
        safe_session_id="1015",
        blocks_text="grocery,16:00,26:50",
        blocks_text_b="grocery,14:48,25:54",
        exclusions_text="18:06,18:21,experimenter entered",
        video_a_name="a.mp4",
        video_b_name="b.mp4",
        video_b_size=2048,
    )
    pc = _meta(**kw, exclusions_text_b="16:54,17:09,experimenter entered")
    assert [
        (b["start_s"], b["end_s"]) for b in pc["analysis_blocks_by_camera"]["camera_a"]
    ] == [(960.0, 1086.0), (1101.0, 1610.0)]
    assert [
        (b["start_s"], b["end_s"]) for b in pc["analysis_blocks_by_camera"]["camera_b"]
    ] == [(888.0, 1014.0), (1029.0, 1554.0)]
    assert pc["extra_person_windows_by_camera"]["camera_b"][0]["start_s"] == 1014.0
    assert (
        pc["raw_inputs"]["extra_person_windows_text_b"]
        == "16:54,17:09,experimenter entered"
    )

    eb = _meta(**kw, exclusions_text_b="")
    assert len(eb["analysis_blocks_by_camera"]["camera_a"]) == 2
    assert len(eb["analysis_blocks_by_camera"]["camera_b"]) == 1


def test_exclusions_ffmpeg_chunks_zip_and_readme(tmp_path):
    sp = pj.split_blocks_for_exclusions(
        [pj.SessionBlock("free_play", 100.0, 220.0, "green")],
        [pj.ExclusionWindow(130.0, 150.0, "e"), pj.ExclusionWindow(190.0, 260.0, "x")],
    )
    assert [(b.name, b.start_s, b.end_s) for b in sp] == [
        ("free_play_part1", 100.0, 130.0),
        ("free_play_part2", 150.0, 190.0),
    ]
    assert pj.CompressionSettings().encoder_order == ("h264_nvenc",)
    assert pj.PORTAL_DEFAULT_FRAME_RATE == 5.0
    assert pj.CompressionSettings().target_fps == 10.0

    cs = pj.CompressionSettings(target_fps=8.0, max_width=854, quality=34)
    cmd = pj.build_ffmpeg_compression_command(
        Path("raw.mov"), Path("compressed.mp4"), cs, encoder="h264_nvenc"
    )
    assert cmd[:5] == ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    assert "-hwaccel" in cmd and _arg(cmd, "-c:v") == "h264_nvenc"
    assert "fps=8.0,scale='min(854,iw)':-2" in cmd and cmd[-1] == "compressed.mp4"

    udir = tmp_path / "upload"
    fp = pj.final_upload_path_for(udir, "camera_b", "session.mp4")
    fp.parent.mkdir(parents=True)
    fp.write_bytes(b"abcdef")
    pj.mark_chunk_received(udir, "camera_b", 0, 3)
    pj.mark_chunk_received(udir, "camera_b", 1, 3)
    res = pj.validate_direct_chunked_upload(udir, "camera_b", "session.mp4", 2, 6)
    assert res == fp

    sdir = tmp_path / "output" / "P001c"
    cam = sdir / "camera_a"
    (cam / "frames").mkdir(parents=True)
    (cam / "intermediate").mkdir()
    for rel, body in (
        ("tracks_2d.csv", b"frame_idx,track_id\n"),
        ("overlay_free_play.mp4", b"\x00\x01\x02"),
        ("plot.png", b"\x89PNG"),
        ("frames/frame_000001.jpg", b"\xff\xd8\xff"),
        ("frames/frame_index.csv", b"frame_idx\n1\n"),
        ("intermediate/inference_raw.json", b"{}"),
    ):
        (cam / rel).write_bytes(body)
    mp = tmp_path / "job" / "submission_metadata.json"
    mp.parent.mkdir()
    mp.write_text('{"session_id": "P001c"}\n', encoding="utf-8")
    zp = tmp_path / "job" / "P001c_results.zip"
    pj.make_result_zip(
        sdir,
        zp,
        extra_files=[(mp, Path("P001c/portal_metadata/submission_metadata.json"))],
    )
    with ZipFile(zp) as zf:
        names = set(zf.namelist())
        req = "tracks_2d.csv|overlay_free_play.mp4".split("|")
        assert {f"P001c/camera_a/{r}" for r in req} <= names
        assert "P001c/portal_metadata/submission_metadata.json" in names
        assert not any("/frames/" in n or "/intermediate/" in n for n in names)
        ct = lambda p: zf.getinfo(f"P001c/camera_a/{p}").compress_type  # noqa: E731
        assert ct("tracks_2d.csv") == zipfile.ZIP_DEFLATED
        assert ct("overlay_free_play.mp4") == ct("plot.png") == zipfile.ZIP_STORED

    readme = pj.build_results_readme(tf.make_job_config(tmp_path, include_gaze=False))
    _has(
        readme,
        "# P001c|free_play|pose_3d_smooth.csv|tracks_2d_smooth.csv|tracks_2d_interpolated.csv|"
        "torso_distance_px|peak_lag_s|Positive = child follows parent|kp_000|nose|"
        "0 = parent|pd.read_csv|not meters|placeholder|interpolated|muted",
    )
    assert "position in meters" not in readme


def test_build_processing_and_phase1_steps(tmp_path):
    cfg = tf.make_job_config(tmp_path, include_gaze=False)
    p1, p2 = pj.build_phase1_steps(cfg), pj.build_phase2_steps(cfg)
    steps = pj.build_processing_steps(cfg)
    assert [s.name for s in steps] == [s.name for s in p1 + p2]
    assert [s.name for s in p1] == ["pose inference"]
    assert p1[0].argv[p1[0].argv.index("--tracker-backend") + 1] == "offline"
    assert "botsort" not in p1[0].argv and "--parallel-cameras" in p1[0].argv
    cfg.parallel_cameras = False
    assert "--parallel-cameras" not in pj.build_phase1_steps(cfg)[0].argv

    assert [s.name for s in steps[:5]] == [
        "pose inference",
        "filter tracks camera_a",
        "interpolate tracks camera_a",
        "smooth tracks camera_a",
        "pose metrics camera_a",
    ]
    joined = "\n".join(" ".join(s.argv) for s in steps)
    _has(
        joined,
        "--pose-input pose_3d_filtered.csv|--tracks-input tracks_2d_filtered.csv|"
        "--pose-input pose_3d_smooth.csv|--tracks-csv tracks_2d_smooth.csv|"
        "--analysis-windows-camera-a free_play,1:40,3:40|--analysis-windows-camera-b free_play,1:40,3:40",
    )

    only_a = pj.build_processing_steps(
        tf.make_job_config(tmp_path, two_cameras=False, include_gaze=False)
    )
    ja = "\n".join(" ".join(s.argv) for s in only_a)
    na = [s.name for s in only_a]
    assert "--video-a" in ja and "--video-b" not in ja
    assert "filter tracks camera_a" in na and "filter tracks camera_b" not in na

    blk_b = {"camera_b": [pj.SessionBlock("storybook", 200.0, 260.0, "blue")]}
    cfg_b = tf.make_job_config(
        tmp_path,
        video_a=None,
        video_b=tmp_path / "b.mp4",
        blocks=[],
        blocks_by_camera=blk_b,
        include_gaze=False,
    )
    only_b = pj.build_processing_steps(cfg_b)
    jb, nb = "\n".join(" ".join(s.argv) for s in only_b), [s.name for s in only_b]
    assert "--video-a" not in jb and "--video-b" in jb
    assert "--analysis-windows-camera-b storybook,3:20,4:20" in jb
    assert "filter tracks camera_a" not in nb and "filter tracks camera_b" in nb


def test_build_phase2_ordering_overlays_anchors_and_offline_modes(tmp_path):
    cfg = tf.make_job_config(tmp_path, include_gaze=False)
    steps = pj.build_phase2_steps(cfg)
    assert all(
        s.camera_id in {"camera_a", "camera_b"} and s.camera_id in s.name for s in steps
    )
    assert "--anchors-json" not in "\n".join(" ".join(s.argv) for s in steps)
    assert "video_analysis.track_filter" in _by_name(steps)["filter tracks camera_a"]

    ov = [s for s in steps if s.name.startswith("overlay video")]
    assert ov and all(_arg(s.argv, "--output-fps") == "5.0" for s in ov)
    assert pj.format_seconds_for_cli(59.9999999) == "1:00"

    aa, ab = tmp_path / "a.json", tmp_path / "b.json"
    by_a = _by_name(pj.build_phase2_steps(cfg, {"camera_a": aa, "camera_b": ab}))
    assert _arg(by_a["filter tracks camera_a"], "--anchors-json") == str(aa)
    assert _arg(by_a["filter tracks camera_b"], "--anchors-json") == str(ab)
    assert "--anchors-json" not in by_a["smooth tracks camera_a"]

    adir = cfg.job_dir / "anchors" / "camera_a"
    adir.mkdir(parents=True)
    (adir / "anchors.json").write_text("[]", encoding="utf-8")
    res = pj.resolve_anchors_json_paths(cfg)
    assert "camera_a" in res and res["camera_a"].exists() and "camera_b" not in res

    b1 = pj.SessionBlock("free_play", 100.0, 400.0)
    b2 = pj.SessionBlock("clap_synchrony", 500.0, 515.0)
    cfg_a = tf.make_job_config(
        tmp_path,
        two_cameras=False,
        frame_rate=8.0,
        include_gaze=False,
        blocks_by_camera={"camera_a": [b1, b2]},
    )
    sa = pj.build_phase2_steps(cfg_a)
    na, by = [s.name for s in sa], _by_name(sa)
    assert na.index("filter tracks camera_a") < na.index("interpolate tracks camera_a")
    assert na.index("interpolate tracks camera_a") < na.index("smooth tracks camera_a")
    req_i = "tracks_2d_filtered.csv pose_3d_filtered.csv tracks_2d_interpolated.csv pose_3d_interpolated.csv 8.0".split()
    assert set(req_i) <= set(by["interpolate tracks camera_a"])
    assert {"pose_3d_interpolated.csv", "tracks_2d_interpolated.csv"} <= set(
        by["smooth tracks camera_a"]
    )
    assert "pose_3d_filtered.csv" not in by["smooth tracks camera_a"]

    ov_a = {s.name: s.argv for s in sa if s.name.startswith("overlay video")}
    checks = [
        ("overlay video camera_a free_play", "overlay_free_play.mp4", {"1:40", "2:10"}),
        (
            "overlay video camera_a free_play (end)",
            "overlay_free_play_end.mp4",
            {"6:10", "6:40"},
        ),
        (
            "overlay video camera_a clap_synchrony",
            "overlay_clap_synchrony.mp4",
            {"8:20", "8:35"},
        ),
    ]
    assert set(ov_a) == {k for k, _, _ in checks}
    for key, suf, times in checks:
        assert any(a.endswith(suf) for a in ov_a[key]) and times <= set(ov_a[key])

    cfg_g = tf.make_job_config(tmp_path, include_gaze=True)
    _create_caches(cfg_g)
    sg = pj.build_phase2_steps(cfg_g, anchors_json_by_camera={"camera_a": aa})
    ng, byg = [s.name for s in sg], _by_name(sg)
    fa, fb = byg["filter tracks camera_a"], byg["filter tracks camera_b"]
    assert "video_inference.offline_assoc" in fa and _arg(fa, "--anchors-json") == str(
        aa
    )
    assert "video_inference.offline_assoc" in fb and "--anchors-json" not in fb
    assert ng.index("filter tracks camera_a") < ng.index("refine keypoints camera_a")
    assert ng.index("refine keypoints camera_a") < ng.index(
        "interpolate tracks camera_a"
    )
    assert "video_inference.topdown_refine" in byg["refine keypoints camera_a"]
    assert "pose_3d_refined.csv" in byg["interpolate tracks camera_a"]
    gdef = [s for s in sg if s.name.startswith("gaze inference")]
    assert len(gdef) == 2 and all("gaze_analysis.page_runner" in s.argv for s in gdef)

    cfg_g.refine_keypoints = False
    cfg_g.gaze_model = "gazelle"
    alt = pj.build_phase2_steps(cfg_g)
    assert "refine keypoints camera_a" not in [s.name for s in alt]
    galt = [s for s in alt if s.name.startswith("gaze inference")]
    assert all("gaze_analysis.gazelle_runner" in s.argv for s in galt)


def test_anchors_gaze_submission_table_and_frame_rate(
    portal_env, tmp_path, monkeypatch
):
    p = portal_env
    cfg = tf.make_job_config(p, include_gaze=False)
    for cam in ("camera_a", "camera_b"):
        (cfg.session_output_dir / cam).mkdir(parents=True)
        (cfg.session_output_dir / cam / "tracks_2d.csv").write_text(
            "frame_idx,timestamp_s,track_id\n", encoding="utf-8"
        )
    seen: list[str] = []

    def fake_extract(tracks_csv, source_video, output_dir, n_anchors, **_kw):
        seen.append(str(source_video))
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        return [
            SimpleNamespace(
                anchor_idx=i,
                frame_idx=i * 10,
                timestamp_s=float(i),
                image_filename=f"a_{i:02d}.jpg",
                tracks=[],
            )
            for i in range(1, n_anchors + 1)
        ]

    monkeypatch.setattr(
        "video_analysis.anchor_frames.extract_anchor_frames", fake_extract
    )
    assert pj.extract_job_anchor_frames(cfg, n_anchors=4) == {
        "camera_a": {"count": 4, "dir": str(cfg.job_dir / "anchors" / "camera_a")},
        "camera_b": {"count": 4, "dir": str(cfg.job_dir / "anchors" / "camera_b")},
    }
    assert set(seen) == {str(cfg.video_a), str(cfg.video_b)}

    man = [
        {
            "anchor_idx": 1,
            "frame_idx": 100,
            "tracks": [{"track_id": 5}, {"track_id": 7}],
        },
        {
            "anchor_idx": 2,
            "frame_idx": 200,
            "tracks": [{"track_id": 5}, {"track_id": 7}],
        },
    ]
    sub = [
        {"anchor_idx": 1, "parent_track_id": 5, "child_track_id": 7},
        {"anchor_idx": 2, "skipped": True},
    ]
    assert pa._convert_anchor_submission_to_filter_format(sub, man) == [
        {"frame_idx": 100, "parent_track_id": 5, "child_track_id": 7},
        {"frame_idx": 200, "skipped": True},
    ]
    for bad in (
        [{"anchor_idx": 1, "parent_track_id": 99, "child_track_id": 7}],
        [{"anchor_idx": 99, "parent_track_id": 5, "child_track_id": 7}],
    ):
        with pytest.raises(pa.HTTPException) as err:
            pa._convert_anchor_submission_to_filter_format(bad, man)
        assert err.value.status_code == 400

    (pa.JOB_ROOT / "job-001").mkdir(parents=True)
    with pytest.raises(pa.HTTPException) as err:
        pa.anchor_image("job-001", "camera_a", "anchor_01.jpg", None)
    assert err.value.status_code == 404
    adir = pa.JOB_ROOT / "job-001" / "anchors" / "camera_a"
    adir.mkdir(parents=True)
    (adir / "anchor_01.jpg").write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
    img = pa.anchor_image("job-001", "camera_a", "anchor_01.jpg", None)
    assert img.media_type == "image/jpeg" and Path(img.path).name == "anchor_01.jpg"

    tf.make_session_dir(p, "1010", (0.9,))
    tf.make_session_dir(p, "1012", (0.2,))
    ids = sorted(
        pd.read_csv(pa.download_all_sessions_table(None).path)["session_id"].astype(str)
    )
    assert ids == ["1010", "1012"]

    tf.make_camera_dir(
        p / "1012", "camera_a", n_frames=30, fps=6.0, start_s=100.0, with_tracks=True
    )
    jdir = tf.make_portal_job(p, "job-001", "1012", with_config=False)
    jcfg = {
        "session_id": "1012",
        "frame_rate": 6.0,
        "blocks_by_camera": {
            "camera_a": [{"name": "grocery", "start_s": 100.0, "end_s": 105.0}]
        },
    }
    (jdir / "job_config.json").write_text(json.dumps(jcfg), encoding="utf-8")
    entry = dict(
        frame_idx=600, timestamp_s=100.0, person="child", target="object", point=None
    )
    assert pa._save_gaze_label_submission(
        "job-001", {"labeler": "RA", "labels": {"camera_a": [entry]}}
    ) == {"camera_a": 1}
    assert load_gaze_labels(p / "1012" / "camera_a") == [entry]
    with pytest.raises(pa.HTTPException):
        pa._save_gaze_label_submission("job-001", {"labels": {"camera_z": [entry]}})

    cfg2 = tf.make_job_config(tmp_path / "fr", include_gaze=False)
    assert pj.achieved_session_frame_rate(cfg2) == cfg2.frame_rate
    _write_ext(cfg2, "camera_a", 5.0)
    _write_ext(cfg2, "camera_b", 5.0)
    assert pj.achieved_session_frame_rate(cfg2) == 5.0
    _write_ext(cfg2, "camera_b", 4.0)
    with pytest.raises(ValueError, match="frames per second"):
        pj.achieved_session_frame_rate(cfg2)
    _write_ext(cfg2, "camera_a", 4.0)
    cfg2.job_dir.mkdir(parents=True, exist_ok=True)
    rates: list[float] = []

    def stop_build(c, anchors_json_by_camera=None):
        rates.append(c.frame_rate)
        raise RuntimeError("stop")

    monkeypatch.setattr(pj, "build_phase2_steps", stop_build)
    monkeypatch.setattr(pj, "resolve_anchors_json_paths", lambda c: {})
    with pytest.raises(RuntimeError, match="stop"):
        pj.resume_portal_job_phase2(cfg2, tmp_path)
    assert rates == [4.0]


def test_run_steps_concurrent_failure_cancel_and_gpu_serialization(
    tmp_path, monkeypatch
):
    barrier = threading.Barrier(2, timeout=5)

    def fake_conc(step, cwd, log_path):
        if step.name.startswith("first"):
            barrier.wait()
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"== {step.name} ==\n")

    monkeypatch.setattr(pj, "run_command_step", fake_conc)
    seen: list[int] = []
    log = tmp_path / "job.log"
    csteps = [
        pj.CommandStep(f"{k} {c}", [], c)
        for c in ("camera_a", "camera_b")
        for k in ("first", "second")
    ]
    pj.run_steps(
        csteps,
        tmp_path,
        log,
        on_start=lambda i, n, s: seen.append(i),
        parallel_cameras=True,
    )
    txt = log.read_text("utf-8")
    assert sorted(seen) == [1, 2, 3, 4] and not list(tmp_path.glob("job.camera_*.log"))
    assert (
        txt.index("first camera_a")
        < txt.index("second camera_a")
        < txt.index("first camera_b")
    )

    ran: list[str] = []
    both, fail_a = threading.Barrier(2, timeout=5), threading.Event()

    def fake_fail(step, cwd, log_path):
        ran.append(step.name)
        if step.name in ("boom camera_a", "ok camera_b"):
            both.wait()
        if step.name == "boom camera_a":
            fail_a.set()
            raise subprocess.CalledProcessError(1, ["x"])
        if step.name == "ok camera_b":
            fail_a.wait(timeout=5)
            time.sleep(0.02)

    monkeypatch.setattr(pj, "run_command_step", fake_fail)
    fsteps = [
        pj.CommandStep("boom camera_a", [], "camera_a"),
        pj.CommandStep("after camera_a", [], "camera_a"),
        pj.CommandStep("ok camera_b", [], "camera_b"),
        pj.CommandStep("cancelled camera_b", [], "camera_b"),
    ]
    with pytest.raises(subprocess.CalledProcessError):
        pj.run_steps(fsteps, tmp_path, tmp_path / "fail.log", parallel_cameras=True)
    assert (
        "ok camera_b" in ran
        and "after camera_a" not in ran
        and "cancelled camera_b" not in ran
    )

    active = peak = 0
    lock = threading.Lock()

    def fake_gpu(step, cwd, log_path):
        nonlocal active, peak
        if step.gpu_heavy:
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.02)
            with lock:
                active -= 1

    monkeypatch.setattr(pj, "run_command_step", fake_gpu)
    gsteps = [
        pj.CommandStep(f"r {c}", [], c, gpu_heavy=True)
        for c in ("camera_a", "camera_b")
    ]
    pj.run_steps(gsteps, tmp_path, tmp_path / "gpu.log", parallel_cameras=True)
    assert peak == 1


def test_signed_cookie_api_401_rate_limit_and_headers(
    client, anon_client, portal_env, monkeypatch
):
    pa.REVOKED_TOKENS.clear()
    tok = pa.create_session_token()
    csrf = pa.csrf_token_for_session(tok)
    pa.SESSION_TOKENS.clear()
    assert pa.validate_session_token(tok) is True
    assert pa.csrf_token_for_session(tok) == csrf
    c = TestClient(pa.app)
    c.cookies.set("portal_session", tok)
    assert c.get("/").status_code == 200
    lo = c.post("/logout", headers={"X-CSRF-Token": csrf}, follow_redirects=False)
    assert lo.status_code == 303 and pa.validate_session_token(tok) is False

    pj.write_status(pa.JOB_ROOT / "job-1", {"state": "running"})
    ac = anon_client
    for method, url, kw in (
        ("get", "/jobs/job-1/status.json", {}),
        ("post", "/jobs/job-1/annotations", {"json": {"annotations": {}}}),
        ("post", "/jobs/job-1/gaze-labels", {"json": {"labels": {}}}),
        ("get", "/", {"headers": {"Accept": "application/json"}}),
    ):
        assert getattr(ac, method)(url, follow_redirects=False, **kw).status_code == 401

    home = client.get("/")
    assert home.headers["x-content-type-options"] == "nosniff"
    assert home.headers["x-frame-options"] == "DENY"
    for bad in ("/jobs/...", "/jobs/nonexistent-id", "/jobs/.../status.json"):
        assert client.get(bad).status_code == 404

    monkeypatch.setenv("PORTAL_PASSWORD", "correct-pass")

    def post_login(pw, ip):
        return anon_client.post(
            "/login",
            data={"password": pw},
            headers={"CF-Connecting-IP": ip},
            follow_redirects=False,
        )

    r1 = post_login("wrong", "198.51.100.10")
    assert r1.status_code == 303 and r1.headers["location"] == "/login?error=1"
    assert "Incorrect password" in anon_client.get("/login?error=1").text
    for _ in range(4):
        post_login("wrong", "198.51.100.10")
    assert post_login("correct-pass", "198.51.100.10").status_code == 429
    other = post_login("correct-pass", "198.51.100.99")
    assert other.status_code == 303 and other.headers["location"] == "/"


def test_upload_abort_frees_session_and_duplicate_finish_409(
    client, portal_env, csrf_headers, no_background_job, monkeypatch
):
    h, p = csrf_headers, portal_env
    monkeypatch.setattr(pj.subprocess, "run", make_fake_ffprobe(600.0))
    pay = dict(
        session_id="S100",
        video_a_name="a.mp4",
        video_a_size="5",
        blocks_text_a="play,0:00,1:00",
    )
    j1 = client.post("/uploads/init", data=pay, headers=h).json()["job_id"]
    assert client.post("/uploads/init", data=pay, headers=h).status_code == 409
    ab = client.post(f"/uploads/{j1}/abort", headers=h)
    assert ab.status_code == 200 and ab.json()["aborted"] is True
    assert not (p / "portal_uploads" / j1).exists()

    j2 = client.post("/uploads/init", data=pay, headers=h).json()["job_id"]
    ch = dict(
        data={"camera_id": "camera_a", "chunk_index": "0", "total_chunks": "1"},
        files={"chunk": ("a.mp4", b"12345", "video/mp4")},
        headers=h,
    )
    assert client.post(f"/uploads/{j2}/chunk", **ch).status_code == 200
    assert client.post(f"/uploads/{j2}/finish", headers=h).status_code == 200
    assert client.post(f"/uploads/{j2}/finish", headers=h).status_code == 409
    assert client.post(f"/uploads/{j2}/chunk", **ch).status_code == 409

    p2 = {**pay, "session_id": "S200"}
    j3 = client.post("/uploads/init", data=p2, headers=h).json()["job_id"]
    old = time.time() - 2 * pa.STALE_UPLOAD_S
    os.utime(p / "portal_jobs" / j3 / "status.json", (old, old))
    assert client.post("/uploads/init", data=p2, headers=h).status_code == 200


def test_cuda_device_count_and_multi_gpu_pinning(tmp_path, monkeypatch):
    mp = monkeypatch
    for avail, expected in ((True, 2), (False, 0)):
        cuda = SimpleNamespace(is_available=lambda a=avail: a, device_count=lambda: 2)
        mp.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
        assert _REAL_CUDA_DEVICE_COUNT() == expected
    mp.setitem(sys.modules, "torch", SimpleNamespace(cuda=None))
    assert _REAL_CUDA_DEVICE_COUNT() == 0

    mp.setattr(pj, "_cuda_device_count", lambda: 2)
    cfg = tf.make_job_config(tmp_path, include_gaze=True)
    _create_caches(cfg)

    p1 = pj.build_phase1_steps(cfg)
    assert [s.name for s in p1] == [
        "pose inference camera_a",
        "pose inference camera_b",
    ]
    assert p1[0].env == {"CUDA_VISIBLE_DEVICES": "0"}
    assert p1[1].env == {"CUDA_VISIBLE_DEVICES": "1"}

    p2 = {s.name: s for s in pj.build_phase2_steps(cfg)}
    assert p2["refine keypoints camera_a"].device == "cuda:0"
    assert p2["refine keypoints camera_b"].device == "cuda:1"
    assert _arg(p2["refine keypoints camera_a"].argv, "--device") == "cuda:0"
    assert _arg(p2["gaze inference camera_b"].argv, "--device") == "cuda:1"

    active = peak = 0
    lock, bar = threading.Lock(), threading.Barrier(2, timeout=5)

    def fake_run(step, cwd, log_path):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        bar.wait()
        time.sleep(0.01)
        with lock:
            active -= 1

    mp.setattr(pj, "run_command_step", fake_run)
    steps = [
        pj.CommandStep("r a", [], "camera_a", gpu_heavy=True, device="cuda:0"),
        pj.CommandStep("r b", [], "camera_b", gpu_heavy=True, device="cuda:1"),
    ]
    pj.run_steps(steps, tmp_path, tmp_path / "job.log", parallel_cameras=True)
    assert peak == 2


def test_run_portal_job_zero_anchors_and_corrupt_status(tmp_path, monkeypatch):
    mp = monkeypatch
    cfg = tf.make_job_config(tmp_path, two_cameras=False, include_gaze=False)
    assert cfg.video_a is not None
    cfg.video_a.write_bytes(b"small-video")
    cdir = tmp_path / "compressed"
    mp.setattr(pj, "COMPRESSED_DIR", cdir)
    mp.setattr(pj, "run_command_step", lambda *a, **k: None)
    mp.setattr(pj, "achieved_session_frame_rate", lambda c: 5.0)
    zero = {"camera_a": {"count": 0, "dir": str(tmp_path)}}
    mp.setattr(pj, "extract_job_anchor_frames", lambda c: zero)
    (cdir / cfg.job_id).mkdir(parents=True)
    (cdir / cfg.job_id / "temp.mp4").write_bytes(b"x")

    with pytest.raises(ValueError, match="no frames to label"):
        pj.run_portal_job(cfg, tmp_path)
    assert pj.read_status(cfg.job_dir)["state"] == "failed"
    assert not (cdir / cfg.job_id).exists()

    (cfg.job_dir / "status.json").write_text("{corrupt", encoding="utf-8")
    assert pj.read_status(cfg.job_dir)["state"] == "missing"
