"""Pure-CPU regression tests for PR 3: upload cleanup, CV26 wiring, intrusion pre-scan, and depth-gated gaze metrics.

Runs with zero torch/transformers/safetensors imports so GitHub CPU CI exercises
100% of these tests.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gaze_analysis.config import SessionBlock as GazeSessionBlock
from portal import jobs as portal_jobs
from portal.jobs import (
    CommandStep,
    PortalJobConfig,
    SessionBlock,
    build_intrusion_prescan_steps,
    build_phase2_steps,
    build_session_report_step,
    cleanup_job_uploads,
    cleanup_session_intermediates,
    default_model_path,
    describe_step,
    detect_cv26_models,
    job_config_to_dict,
    read_suspected_intrusions,
    resolve_upload_dir,
)
from video_analysis.gaze_metrics import (
    build_arg_parser as gaze_metrics_arg_parser,
)
from video_analysis.gaze_metrics import (
    compute_per_block_gaze_metrics,
)
from video_inference.intrusion_prescan import (
    FrameIntrusionInput,
    detect_intrusion_windows_from_frame_detections,
    format_mmss,
    write_suspected_intrusions,
)
from video_inference.intrusion_prescan import (
    build_arg_parser as prescan_arg_parser,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_job_config(
    tmp_path: Path,
    *,
    include_gaze: bool = False,
    upload_dir: Path | None = None,
    with_cache: bool = False,
) -> PortalJobConfig:
    job_id = "20261219_010000_P101_test"
    output_root = tmp_path / "data" / "output"
    job_dir = output_root / "portal_jobs" / job_id
    cfg = PortalJobConfig(
        job_id=job_id,
        session_id="P101",
        video_a=tmp_path / "camera_a.mp4",
        video_b=tmp_path / "camera_b.mp4",
        job_dir=job_dir,
        output_root=output_root,
        session_config_path=job_dir / "session_config.json",
        blocks=[
            SessionBlock(name="free_play", start_s=100.0, end_s=220.0, color="green")
        ],
        include_gaze=include_gaze,
        parallel_cameras=False,
        upload_dir=upload_dir,
    )
    if with_cache:
        for cam in ("camera_a", "camera_b"):
            cache = cfg.session_output_dir / cam / "intermediate" / "detections.npz"
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(b"npz")
    return cfg


def _populate_cv26_models(
    repo_root: Path, *, sam2_variant: str = "large", da3_variant: str = "cache"
) -> Path:
    models = repo_root / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "yolo26l-pose.pt").write_bytes(b"pt")
    (models / "hf_models" / "awiros-person-head").mkdir(parents=True, exist_ok=True)
    (models / "hf_models" / "siglip2-base-patch16-naflex").mkdir(
        parents=True, exist_ok=True
    )
    if sam2_variant == "large":
        (models / "hf_models" / "sam2.1-hiera-large").mkdir(parents=True, exist_ok=True)
    else:
        (models / "hf_models" / "sam2.1-hiera-base-plus").mkdir(
            parents=True, exist_ok=True
        )
    (models / "hf_models" / "vitpose-plus-large").mkdir(parents=True, exist_ok=True)
    if da3_variant == "cache":
        (models / "hf_cache" / "hub" / "models--depth-anything--DA3METRIC-LARGE").mkdir(
            parents=True, exist_ok=True
        )
    else:
        (models / "hf_models" / "DA3METRIC-LARGE").mkdir(parents=True, exist_ok=True)
    return models


# ---------------------------------------------------------------------------
# 1. Upload cleanup & disk retention
# ---------------------------------------------------------------------------


def test_cleanup_job_uploads_explicit_and_derived(tmp_path: Path) -> None:
    # Explicit upload_dir
    explicit_dir = tmp_path / "custom_uploads" / "job1"
    explicit_dir.mkdir(parents=True)
    (explicit_dir / "camera_a.mp4").write_bytes(b"video-bytes")
    cfg_explicit = _make_job_config(tmp_path, upload_dir=explicit_dir)
    assert resolve_upload_dir(cfg_explicit) == explicit_dir
    assert job_config_to_dict(cfg_explicit)["upload_dir"] == str(explicit_dir)
    assert cleanup_job_uploads(cfg_explicit) is True
    assert not explicit_dir.exists()
    # Second call is a clean no-op
    assert cleanup_job_uploads(cfg_explicit) is False

    # Derived upload_dir: output_root.parent / "uploads" / job_id
    cfg_derived = _make_job_config(tmp_path)
    derived_dir = cfg_derived.output_root.parent / "uploads" / cfg_derived.job_id
    derived_dir.mkdir(parents=True)
    (derived_dir / "camera_a.mp4").write_bytes(b"abc")
    assert resolve_upload_dir(cfg_derived) == derived_dir
    assert cleanup_job_uploads(cfg_derived) is True
    assert not derived_dir.exists()


def test_cleanup_session_intermediates_default_and_prune_frames(tmp_path: Path) -> None:
    session_dir = tmp_path / "output" / "P101"
    for cam in ("camera_a", "camera_b"):
        inter = session_dir / cam / "intermediate"
        frames = session_dir / cam / "frames"
        inter.mkdir(parents=True)
        frames.mkdir(parents=True)
        (inter / "inference_raw.json").write_bytes(b"x" * 120)
        (inter / "detections.npz").write_bytes(b"keep-cache")
        (frames / "frame_000001.jpg").write_bytes(b"\xff\xd8" + b"0" * 50)
        (frames / "frame_000002.jpg").write_bytes(b"\xff\xd8" + b"1" * 50)
        (frames / "frame_index.csv").write_text(
            "frame_idx,timestamp_s,image_name\n", encoding="utf-8"
        )
        (frames / "extraction_info.json").write_text("{}", encoding="utf-8")

    # Default: prune_frames=False removes only inference_raw.json
    stats_default = cleanup_session_intermediates(session_dir, prune_frames=False)
    assert stats_default["raw_json_removed"] == 2
    assert stats_default["frames_removed"] == 0
    assert stats_default["bytes_freed"] == 240
    for cam in ("camera_a", "camera_b"):
        assert not (session_dir / cam / "intermediate" / "inference_raw.json").exists()
        assert (session_dir / cam / "intermediate" / "detections.npz").exists()
        assert len(list((session_dir / cam / "frames").glob("*.jpg"))) == 2
        assert (session_dir / cam / "frames" / "frame_index.csv").exists()

    # Opt-in: prune_frames=True removes *.jpg while keeping index & metadata
    stats_prune = cleanup_session_intermediates(session_dir, prune_frames=True)
    assert stats_prune["raw_json_removed"] == 0
    assert stats_prune["frames_removed"] == 4
    assert stats_prune["bytes_freed"] == 4 * 52
    for cam in ("camera_a", "camera_b"):
        assert list((session_dir / cam / "frames").glob("*.jpg")) == []
        assert (session_dir / cam / "frames" / "frame_index.csv").exists()
        assert (session_dir / cam / "frames" / "extraction_info.json").exists()
        assert (session_dir / cam / "intermediate" / "detections.npz").exists()


def test_phase2_success_cleans_uploads_and_intermediates_and_respects_prune_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _run_phase2(prune_env: str | None) -> tuple[PortalJobConfig, Path]:
        sub = tmp_path / f"run_{prune_env or 'default'}"
        upload_dir = sub / "data" / "uploads" / "20261219_010000_P101_test"
        upload_dir.mkdir(parents=True)
        (upload_dir / "camera_a.mp4").write_bytes(b"big-upload")

        cfg = _make_job_config(sub, upload_dir=upload_dir)
        cfg.job_dir.mkdir(parents=True, exist_ok=True)
        cam_dir = cfg.session_output_dir / "camera_a"
        (cam_dir / "intermediate").mkdir(parents=True)
        (cam_dir / "frames").mkdir(parents=True)
        (cam_dir / "intermediate" / "inference_raw.json").write_text(
            "{}", encoding="utf-8"
        )
        (cam_dir / "frames" / "frame_000001.jpg").write_bytes(b"\xff\xd8jpg")
        (cam_dir / "tracks_2d_smooth.csv").write_text(
            "frame_idx,track_id\n", encoding="utf-8"
        )

        if prune_env is None:
            monkeypatch.delenv("PORTAL_PRUNE_FRAMES_AFTER_DONE", raising=False)
        else:
            monkeypatch.setenv("PORTAL_PRUNE_FRAMES_AFTER_DONE", prune_env)

        monkeypatch.setattr(portal_jobs, "achieved_session_frame_rate", lambda c: 5.0)
        monkeypatch.setattr(portal_jobs, "resolve_anchors_json_paths", lambda c: {})
        monkeypatch.setattr(
            portal_jobs,
            "build_phase2_steps",
            lambda c, anchors_json_by_camera=None: [
                CommandStep("pose metrics camera_a", ["x"], "camera_a")
            ],
        )
        monkeypatch.setattr(
            portal_jobs, "run_command_step", lambda step, cwd, log_path: None
        )
        portal_jobs.resume_portal_job_phase2(cfg, sub)
        return cfg, upload_dir

    # Default env: upload_dir, inference_raw.json, and frame JPEGs are pruned
    cfg_default, up_default = _run_phase2(None)
    assert not up_default.exists()
    assert not (
        cfg_default.session_output_dir
        / "camera_a"
        / "intermediate"
        / "inference_raw.json"
    ).exists()
    assert not (
        cfg_default.session_output_dir / "camera_a" / "frames" / "frame_000001.jpg"
    ).exists()

    # PORTAL_PRUNE_FRAMES_AFTER_DONE=0: opt-out keeps frame JPEGs
    cfg_keep, up_keep = _run_phase2("0")
    assert not up_keep.exists()
    assert (
        cfg_keep.session_output_dir / "camera_a" / "frames" / "frame_000001.jpg"
    ).exists()


def test_phase2_failure_preserves_upload_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload_dir = tmp_path / "data" / "uploads" / "20261219_010000_P101_test"
    upload_dir.mkdir(parents=True)
    (upload_dir / "camera_a.mp4").write_bytes(b"must-stay")
    cfg = _make_job_config(tmp_path, upload_dir=upload_dir)
    cfg.job_dir.mkdir(parents=True, exist_ok=True)
    cfg.session_output_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(portal_jobs, "achieved_session_frame_rate", lambda c: 5.0)
    monkeypatch.setattr(portal_jobs, "resolve_anchors_json_paths", lambda c: {})
    monkeypatch.setattr(
        portal_jobs,
        "build_phase2_steps",
        lambda c, anchors_json_by_camera=None: [
            CommandStep("pose metrics camera_a", ["x"], "camera_a")
        ],
    )

    def boom(step, cwd, log_path):
        raise subprocess.CalledProcessError(1, ["python"])

    monkeypatch.setattr(portal_jobs, "run_command_step", boom)
    with pytest.raises(subprocess.CalledProcessError):
        portal_jobs.resume_portal_job_phase2(cfg, tmp_path)

    # Uploads must NOT be deleted when Phase 2 fails
    assert upload_dir.exists()
    assert (upload_dir / "camera_a.mp4").exists()


def test_build_session_report_step_passes_latest_only(tmp_path: Path) -> None:
    cfg = _make_job_config(tmp_path)
    step = build_session_report_step(cfg)
    assert "--latest-only" in step.argv
    assert "--all-sessions-root" in step.argv


# ---------------------------------------------------------------------------
# 2. Automated Phase-1 3-person intrusion pre-scan & annotate.html banner
# ---------------------------------------------------------------------------


def _dyad_boxes() -> list[list[float]]:
    # Parent on left, child in middle (well separated on 854x480 frame)
    return [
        [60.0, 80.0, 220.0, 420.0],
        [300.0, 180.0, 420.0, 420.0],
    ]


def test_intrusion_prescan_detects_moving_experimenter_and_formats_mmss() -> None:
    assert format_mmss(1866.0) == "31:06"
    assert format_mmss(1876.0) == "31:16"

    frames: list[FrameIntrusionInput] = []
    # Normal 2-person frames before and after; moving experimenter from 1866..1876s
    for idx, ts in enumerate(range(1860, 1884, 2)):
        boxes = list(_dyad_boxes())
        scores = [0.95, 0.90]
        p_bank = [0.92, 0.88]
        if 1866 <= ts <= 1876:
            shift = (ts - 1866) * 14.0  # moves 140 px across frame (> 0.025 * diag)
            boxes.append([540.0 + shift, 90.0, 660.0 + shift, 400.0])
            scores.append(0.84)
            p_bank.append(0.82)
        frames.append(
            FrameIntrusionInput(
                timestamp_s=float(ts),
                frame_idx=idx * 10,
                person_boxes=np.array(boxes, dtype=np.float32),
                person_scores=np.array(scores, dtype=np.float32),
                p_bank=np.array(p_bank, dtype=np.float32),
            )
        )

    windows = detect_intrusion_windows_from_frame_detections(
        frames, camera_id="camera_b", image_size=(854, 480)
    )
    assert len(windows) == 1
    win = windows[0]
    assert win["camera_id"] == "camera_b"
    assert win["start_s"] == 1866.0
    assert win["end_s"] == 1876.0
    assert win["start_mmss"] == "31:06"
    assert win["end_mmss"] == "31:16"
    assert win["peak_people"] == 3
    assert win["n_hits"] == 6


def test_intrusion_prescan_rejects_clutter_duplicates_stationary_blips_and_excluded() -> (
    None
):
    # 1. SigLIP 2 clutter gate rejects low p_bank (< 0.40) and low margin
    clutter_frames = [
        {
            "timestamp_s": float(t),
            "person_boxes": _dyad_boxes()
            + [[560.0 + t * 10.0, 90.0, 680.0 + t * 10.0, 400.0]],
            "person_scores": [0.95, 0.90, 0.85],
            "p_bank": [0.92, 0.90, 0.35],  # below 0.40
        }
        for t in range(0, 12, 2)
    ]
    assert (
        detect_intrusion_windows_from_frame_detections(
            clutter_frames, camera_id="camera_a"
        )
        == []
    )

    margin_frames = [
        {
            "timestamp_s": float(t),
            "person_boxes": _dyad_boxes()
            + [[560.0 + t * 10.0, 90.0, 680.0 + t * 10.0, 400.0]],
            "person_scores": [0.95, 0.90, 0.85],
            "p_bank": [0.92, 0.90, 0.65],
            "margin": [2.0, 1.8, 0.1],  # below min_margin=0.5
        }
        for t in range(0, 12, 2)
    ]
    assert (
        detect_intrusion_windows_from_frame_detections(
            margin_frames, camera_id="camera_a", min_margin=0.5
        )
        == []
    )

    # 2. Spatial dyad separation rejects duplicate nested box on parent (ioa >= 0.40)
    dup_frames = [
        {
            "timestamp_s": float(t),
            "person_boxes": _dyad_boxes()
            + [[80.0 + (t % 4) * 5.0, 110.0, 200.0, 310.0]],
            "person_scores": [0.95, 0.90, 0.80],
            "p_bank": [0.95, 0.92, 0.90],
        }
        for t in range(0, 12, 2)
    ]
    assert (
        detect_intrusion_windows_from_frame_detections(dup_frames, camera_id="camera_a")
        == []
    )

    # 3. Stationary dark coat (e.g. P002/camA): high p_bank, separated from dyad,
    #    but box center barely moves (std < 0.025 * diag ~= 24.5 px)
    coat_frames = [
        {
            "timestamp_s": float(t),
            "person_boxes": _dyad_boxes()
            + [[680.0 + (t % 2) * 2.0, 120.0, 790.0 + (t % 2) * 2.0, 380.0]],
            "person_scores": [0.95, 0.90, 0.78],
            "p_bank": [0.94, 0.90, 0.72],
        }
        for t in range(0, 20, 2)
    ]
    assert (
        detect_intrusion_windows_from_frame_detections(
            coat_frames, camera_id="camera_a", image_size=(854, 480)
        )
        == []
    )

    # 4. Single-frame blip & 2 sparse non-contiguous blips are rejected
    blip_frames = []
    for t in range(0, 20, 2):
        boxes = list(_dyad_boxes())
        scores = [0.95, 0.90]
        p_bank = [0.95, 0.92]
        if t in (4, 12):  # 2 isolated hits separated by clean frames at 6, 8, 10
            boxes.append([560.0 + t * 10.0, 100.0, 680.0 + t * 10.0, 390.0])
            scores.append(0.85)
            p_bank.append(0.85)
        blip_frames.append(
            {
                "timestamp_s": float(t),
                "person_boxes": boxes,
                "person_scores": scores,
                "p_bank": p_bank,
            }
        )
    assert (
        detect_intrusion_windows_from_frame_detections(
            blip_frames, camera_id="camera_a"
        )
        == []
    )

    # 5. Exclusion filtering skips spans already covered by extra_person_windows
    moving_frames = [
        {
            "timestamp_s": float(t),
            "person_boxes": _dyad_boxes()
            + [[520.0 + (t - 100) * 12.0, 90.0, 640.0 + (t - 100) * 12.0, 400.0]],
            "person_scores": [0.95, 0.90, 0.85],
            "p_bank": [0.94, 0.92, 0.86],
        }
        for t in range(100, 112, 2)
    ]
    assert (
        detect_intrusion_windows_from_frame_detections(
            moving_frames,
            camera_id="camera_a",
            extra_person_windows=[(98.0, 115.0)],
        )
        == []
    )


def test_intrusion_prescan_keeps_moving_person_alongside_stationary_coat() -> None:
    frames = []
    for t in range(0, 16, 2):
        boxes = list(_dyad_boxes())
        scores = [0.95, 0.90]
        p_bank = [0.94, 0.92]
        # Stationary coat on far right throughout
        boxes.append([740.0, 100.0, 830.0, 340.0])
        scores.append(0.75)
        p_bank.append(0.60)
        # Moving experimenter between t=4..10s on upper-mid-right
        if 4 <= t <= 10:
            shift = (t - 4) * 20.0
            boxes.append([460.0 + shift, 70.0, 560.0 + shift, 380.0])
            scores.append(0.88)
            p_bank.append(0.85)
        frames.append(
            {
                "timestamp_s": float(t),
                "person_boxes": boxes,
                "person_scores": scores,
                "p_bank": p_bank,
            }
        )

    windows = detect_intrusion_windows_from_frame_detections(
        frames, camera_id="camera_a", image_size=(854, 480)
    )
    assert len(windows) == 1
    assert windows[0]["start_s"] == 4.0
    assert windows[0]["end_s"] == 10.0


def test_write_and_read_suspected_intrusions_merges_cameras(tmp_path: Path) -> None:
    out_path = tmp_path / "suspected_intrusions.json"
    write_suspected_intrusions(
        out_path,
        [
            {
                "camera_id": "camera_a",
                "start_s": 60.0,
                "end_s": 70.0,
                "start_mmss": "01:00",
                "end_mmss": "01:10",
                "peak_people": 3,
                "n_hits": 6,
            }
        ],
        camera_id="camera_a",
        merge_existing=True,
    )
    write_suspected_intrusions(
        out_path,
        [
            {
                "camera_id": "camera_b",
                "start_s": 1866.0,
                "end_s": 1876.0,
                "start_mmss": "31:06",
                "end_mmss": "31:16",
                "peak_people": 3,
                "n_hits": 6,
            }
        ],
        camera_id="camera_b",
        merge_existing=True,
    )
    loaded = read_suspected_intrusions(tmp_path)
    assert [w["camera_id"] for w in loaded] == ["camera_a", "camera_b"]

    # Prescan CLI arg parser smoke check
    args = prescan_arg_parser().parse_args(
        [
            "--camera-dir",
            str(tmp_path / "camera_a"),
            "--awiros-model",
            str(tmp_path / "awiros"),
            "--siglip2-model",
            str(tmp_path / "siglip2"),
            "--merge-output",
        ]
    )
    assert args.sample_step_s == 2.0
    assert args.p_bank_thr == 0.40
    assert args.merge_output is True


def test_annotate_template_renders_friendly_intrusion_banner_only_when_present() -> (
    None
):
    from jinja2 import Environment, FileSystemLoader

    templates_dir = Path(portal_jobs.__file__).resolve().parent / "templates"
    env = Environment(loader=FileSystemLoader(str(templates_dir)), autoescape=True)
    tmpl = env.get_template("annotate.html")
    base_ctx = {
        "title": "Annotate",
        "portal_name": "Video Processing Portal",
        "header_csrf": "",
        "job_id": "job-123",
        "total_cards": 1,
        "csrf_token": "tok",
        "cameras": [
            {
                "camera_id": "camera_b",
                "label": "Video B",
                "cards": [
                    {
                        "anchor_idx": 0,
                        "image_filename": "anchor_00.jpg",
                        "frame_idx": 10,
                        "timestamp": "31.00",
                        "tracks": [{"track_id": 1, "rgb": "0,255,0", "bbox": ""}],
                    }
                ],
            }
        ],
    }

    # Hidden when undefined or empty
    html_none = tmpl.render(**base_ctx)
    assert "intrusion-banner" not in html_none
    assert "Heads up:" not in html_none

    html_empty = tmpl.render(**base_ctx, suspected_intrusions=[])
    assert "intrusion-banner" not in html_empty

    # Single suspected intrusion renders plain-language banner above form
    html_one = tmpl.render(
        **base_ctx,
        suspected_intrusions=[
            {
                "camera_id": "camera_b",
                "start_s": 1866.0,
                "end_s": 1876.0,
                "start_mmss": "31:06",
                "end_mmss": "31:16",
                "peak_people": 3,
                "n_hits": 6,
            }
        ],
    )
    assert "intrusion-banner" in html_one
    assert "Heads up:" in html_one
    assert "Video B" in html_one
    assert "31:06" in html_one and "31:16" in html_one
    assert html_one.index("intrusion-banner") < html_one.index("id='annotate-form'")

    # Multiple suspected intrusions render list
    html_many = tmpl.render(
        **base_ctx,
        suspected_intrusions=[
            {"camera_id": "camera_a", "start_mmss": "02:10", "end_mmss": "02:20"},
            {"camera_id": "camera_b", "start_mmss": "31:06", "end_mmss": "31:16"},
        ],
    )
    assert "Video A around 02:10" in html_many
    assert "Video B around 31:06" in html_many


# ---------------------------------------------------------------------------
# 3. Zero-shot 2026 CV stack wiring in portal/jobs.py
# ---------------------------------------------------------------------------


def test_detect_cv26_models_and_default_model_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PORTAL_CV26_ENABLED", raising=False)
    empty_root = tmp_path / "empty_repo"
    empty_root.mkdir()
    assert detect_cv26_models(empty_root) == {
        "yolo26": None,
        "awiros": None,
        "siglip2": None,
        "sam2": None,
        "vitpose": None,
        "da3": None,
    }
    assert default_model_path(empty_root) == "yolo11l-pose.pt"

    # Fallback hierarchy when yolo11l-pose-dense.pt exists without yolo26
    (empty_root / "models").mkdir()
    (empty_root / "models" / "yolo11l-pose-dense.pt").write_bytes(b"pt")
    assert default_model_path(empty_root) == str(
        empty_root / "models" / "yolo11l-pose-dense.pt"
    )

    # Populated CV26 models: prefers yolo26l-pose.pt and resolves every key
    full_root = tmp_path / "full_repo"
    _populate_cv26_models(full_root, sam2_variant="large", da3_variant="cache")
    (full_root / "models" / "yolo11l-pose-dense.pt").write_bytes(b"pt")
    found = detect_cv26_models(full_root)
    assert all(
        found[k] is not None
        for k in ("yolo26", "awiros", "siglip2", "sam2", "vitpose", "da3")
    )
    assert found["sam2"].name == "sam2.1-hiera-large"
    assert found["da3"].name == "models--depth-anything--DA3METRIC-LARGE"
    assert default_model_path(full_root) == str(
        full_root / "models" / "yolo26l-pose.pt"
    )

    # PORTAL_CV26_ENABLED=0 disables yolo26 preference cleanly
    monkeypatch.setenv("PORTAL_CV26_ENABLED", "0")
    assert default_model_path(full_root) == str(
        full_root / "models" / "yolo11l-pose-dense.pt"
    )

    # Alternate fallback paths for sam2-base-plus and hf_models/DA3METRIC-LARGE
    monkeypatch.setenv("PORTAL_CV26_ENABLED", "auto")
    alt_root = tmp_path / "alt_repo"
    _populate_cv26_models(alt_root, sam2_variant="base", da3_variant="hf_models")
    alt_found = detect_cv26_models(alt_root)
    assert alt_found["sam2"].name == "sam2.1-hiera-base-plus"
    assert alt_found["da3"].name == "DA3METRIC-LARGE"


def test_cv26_wiring_auto_enables_with_weights_and_falls_back_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PORTAL_CV26_ENABLED", raising=False)
    cfg = _make_job_config(tmp_path, include_gaze=True, with_cache=True)

    # Without local CV26 weights: zero CV26 steps or flags
    empty_root = tmp_path / "no_models"
    empty_root.mkdir()
    assert build_intrusion_prescan_steps(cfg, repo_root=empty_root) == []
    plain_steps = build_phase2_steps(cfg, repo_root=empty_root)
    plain_by_name = {s.name: s for s in plain_steps}
    assert "--siglip2-clutter-gate" not in plain_by_name["filter tracks camera_a"].argv
    assert "close contact camera_a" not in plain_by_name
    assert "--depth-gate" not in plain_by_name["gaze metrics camera_a"].argv

    # With local CV26 weights: all 4 CV26 hooks auto-enable
    full_root = tmp_path / "with_models"
    _populate_cv26_models(full_root)
    prescan_steps = build_intrusion_prescan_steps(cfg, repo_root=full_root)
    assert [s.name for s in prescan_steps] == [
        "intrusion prescan camera_a",
        "intrusion prescan camera_b",
    ]
    assert all(s.optional and s.gpu_heavy for s in prescan_steps)
    assert describe_step("intrusion prescan camera_a")["stage"] == "find_people"

    cv26_steps = build_phase2_steps(cfg, repo_root=full_root)
    cv26_names = [s.name for s in cv26_steps]
    cv26_by_name = {s.name: s for s in cv26_steps}

    filter_step = cv26_by_name["filter tracks camera_a"]
    assert "--siglip2-clutter-gate" in filter_step.argv
    assert "--siglip2-model" in filter_step.argv
    assert filter_step.gpu_heavy is True

    assert "close contact camera_a" in cv26_by_name
    cc_step = cv26_by_name["close contact camera_a"]
    assert "video_inference.close_contact" in cc_step.argv
    assert cc_step.gpu_heavy is False
    assert cc_step.optional is False
    assert cc_step.argv[cc_step.argv.index("--pose-output") + 1] == "pose_3d_rts.csv"

    assert "depth cache camera_a" in cv26_by_name
    depth_step = cv26_by_name["depth cache camera_a"]
    assert "gaze_analysis.depth_metric" in depth_step.argv
    assert depth_step.gpu_heavy is True

    vis_step = cv26_by_name["score visibility camera_a"]
    assert vis_step.argv[vis_step.argv.index("--pose-input") + 1] == "pose_3d_rts.csv"
    assert vis_step.argv[vis_step.argv.index("--output") + 1] == "pose_3d_vis.csv"
    assert (
        vis_step.argv[vis_step.argv.index("--depth-cache") + 1]
        == "intermediate/depth_cache.npz"
    )
    assert "--promote-to-confidence" in vis_step.argv

    interp_step = cv26_by_name["interpolate tracks camera_a"]
    assert (
        interp_step.argv[interp_step.argv.index("--pose-input") + 1]
        == "pose_3d_vis.csv"
    )
    assert describe_step("close contact camera_a")["stage"] == "track_refine"
    assert describe_step("depth cache camera_a")["stage"] == "track_refine"
    assert describe_step("score visibility camera_a")["stage"] == "track_refine"
    assert (
        cv26_names.index("refine keypoints camera_a")
        < cv26_names.index("close contact camera_a")
        < cv26_names.index("depth cache camera_a")
        < cv26_names.index("score visibility camera_a")
        < cv26_names.index("interpolate tracks camera_a")
    )

    gaze_step = cv26_by_name["gaze metrics camera_a"]
    assert "--depth-gate" in gaze_step.argv
    assert (
        gaze_step.argv[gaze_step.argv.index("--depth-cache") + 1]
        == "intermediate/depth_cache.npz"
    )
    assert "--depth-model" in gaze_step.argv
    assert gaze_step.gpu_heavy is False

    # PORTAL_CV26_ENABLED=0 force-disables everything even when weights exist
    monkeypatch.setenv("PORTAL_CV26_ENABLED", "0")
    assert build_intrusion_prescan_steps(cfg, repo_root=full_root) == []
    off_steps = build_phase2_steps(cfg, repo_root=full_root)
    off_by_name = {s.name: s for s in off_steps}
    assert "--siglip2-clutter-gate" not in off_by_name["filter tracks camera_a"].argv
    assert "close contact camera_a" not in off_by_name
    assert "depth cache camera_a" not in off_by_name
    assert "--depth-cache" not in off_by_name["score visibility camera_a"].argv
    assert "--depth-gate" not in off_by_name["gaze metrics camera_a"].argv


# ---------------------------------------------------------------------------
# 4. Opt-in --depth-gate wiring in video_analysis/gaze_metrics.py
# ---------------------------------------------------------------------------


def _synthetic_gaze_tables() -> (
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[GazeSessionBlock]]
):
    # Parent sits on left (head center ~(150, 140)), child sits on right (head center ~(650, 140)).
    # Both gaze directly at each other's faces in 2D on frames 0..4 (so blip-absorption cannot hide it).
    img_w, img_h = 800, 480
    gaze_rows = []
    pose_rows = []
    track_rows = []
    for fidx in range(5):
        ts = float(fidx) * 0.2
        # Parent (track 0) looking at child face (650/800, 140/480)
        gaze_rows.append(
            {
                "frame_idx": fidx,
                "timestamp_s": ts,
                "track_id": 0,
                "gaze_peak_x": 650.0 / img_w,
                "gaze_peak_y": 140.0 / img_h,
                "inout_score": 0.95,
            }
        )
        # Child (track 1) looking at parent face (150/800, 140/480)
        gaze_rows.append(
            {
                "frame_idx": fidx,
                "timestamp_s": ts,
                "track_id": 1,
                "gaze_peak_x": 150.0 / img_w,
                "gaze_peak_y": 140.0 / img_h,
                "inout_score": 0.95,
            }
        )
        track_rows.append(
            {
                "frame_idx": fidx,
                "timestamp_s": ts,
                "track_id": 0,
                "bbox_x1": 100.0,
                "bbox_y1": 100.0,
                "bbox_x2": 200.0,
                "bbox_y2": 400.0,
            }
        )
        track_rows.append(
            {
                "frame_idx": fidx,
                "timestamp_s": ts,
                "track_id": 1,
                "bbox_x1": 600.0,
                "bbox_y1": 100.0,
                "bbox_x2": 700.0,
                "bbox_y2": 400.0,
            }
        )
        # Minimal head keypoints (kp_000..kp_004) around each head center
        for tid, cx in ((0, 150.0), (1, 650.0)):
            for k, (dx, dy) in enumerate(
                ((0, 0), (-10, -8), (10, -8), (-18, 0), (18, 0))
            ):
                pose_rows.append(
                    {
                        "frame_idx": fidx,
                        "timestamp_s": ts,
                        "track_id": tid,
                        "keypoint_name": f"kp_{k:03d}",
                        "x_m": cx + dx,
                        "y_m": 140.0 + dy,
                        "z_m": 0.0,
                        "keypoint_confidence": 0.9,
                    }
                )
    blocks = [GazeSessionBlock(name="free_play", start_s=0.0, end_s=2.0, color="green")]
    return (
        pd.DataFrame(gaze_rows),
        pd.DataFrame(pose_rows),
        pd.DataFrame(track_rows),
        blocks,
    )


def test_gaze_metrics_depth_gate_cli_and_pure_cpu_demotion() -> None:
    # Default CLI flags leave depth_gate disabled
    default_args = gaze_metrics_arg_parser().parse_args(
        ["--camera-dir", "cam", "--session-config", "cfg.json"]
    )
    assert default_args.depth_gate is False
    assert default_args.depth_model is None
    assert default_args.delta_z_m == 0.20

    opt_args = gaze_metrics_arg_parser().parse_args(
        [
            "--camera-dir",
            "cam",
            "--session-config",
            "cfg.json",
            "--depth-gate",
            "--depth-model",
            "/models/da3",
            "--delta-z-m",
            "0.25",
            "--device",
            "cpu",
        ]
    )
    assert opt_args.depth_gate is True
    assert opt_args.depth_model == "/models/da3"
    assert opt_args.delta_z_m == 0.25
    assert opt_args.device == "cpu"

    gaze_df, pose_df, tracks_df, blocks = _synthetic_gaze_tables()

    # Baseline (depth_gate=False): both looking at each other's faces -> mutual_gaze
    res_off = compute_per_block_gaze_metrics(
        gaze_df,
        pose_df,
        tracks_df,
        np.array([]),
        [],
        blocks,
        image_width=800,
        image_height=480,
        depth_gate=False,
    )
    assert (res_off["categories_df"]["gaze_category"] == "mutual_gaze").all()

    # Consistent depth (all pixels at 2.0 m): depth_gate=True keeps mutual_gaze
    consistent_maps = {f: np.full((480, 800), 2.0, dtype=np.float32) for f in range(5)}
    res_same_z = compute_per_block_gaze_metrics(
        gaze_df,
        pose_df,
        tracks_df,
        np.array([]),
        [],
        blocks,
        image_width=800,
        image_height=480,
        depth_gate=True,
        depth_maps_by_frame=consistent_maps,
    )
    assert (res_same_z["categories_df"]["gaze_category"] == "mutual_gaze").all()

    # Mismatched depth: parent's gaze lands at (650, 140) where depth is 3.5 m
    # while child's head box is shifted slightly / depth mismatch on child side.
    # Make parent gaze point (650, 140) differ from child head center (650, 140) by
    # shifting parent's gaze slightly to (675, 140) (still inside 1.5x face box,
    # on a 3.8 m background wall while child head center at (650, 140) is 2.0 m).
    gaze_bg = gaze_df.copy()
    gaze_bg.loc[gaze_bg["track_id"] == 0, "gaze_peak_x"] = 675.0 / 800.0
    mismatch_maps: dict[int, np.ndarray] = {}
    for f in range(5):
        dmap = np.full((480, 800), 2.0, dtype=np.float32)
        dmap[:, 665:] = 3.8  # background wall behind right edge of child's face box
        mismatch_maps[f] = dmap

    res_bg_off = compute_per_block_gaze_metrics(
        gaze_bg,
        pose_df,
        tracks_df,
        np.array([]),
        [],
        blocks,
        image_width=800,
        image_height=480,
        depth_gate=False,
    )
    assert (res_bg_off["categories_df"]["gaze_category"] == "mutual_gaze").all()

    res_bg_on = compute_per_block_gaze_metrics(
        gaze_bg,
        pose_df,
        tracks_df,
        np.array([]),
        [],
        blocks,
        image_width=800,
        image_height=480,
        depth_gate=True,
        delta_z_m=0.20,
        depth_maps_by_frame=mismatch_maps,
    )
    # Parent's 2D false hit on background wall is demoted -> child_watching!
    assert (res_bg_on["categories_df"]["gaze_category"] == "child_watching").all()


def test_gaze_metrics_depth_gate_lazy_da3_runner_called_only_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gaze_analysis.depth_metric as depth_metric

    cam_dir = tmp_path / "camera_a"
    frames_dir = cam_dir / "frames"
    frames_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "frame_idx": f,
                "timestamp_s": float(f) * 0.2,
                "image_name": f"f{f:06d}.jpg",
            }
            for f in range(5)
        ]
    ).to_csv(frames_dir / "frame_index.csv", index=False)

    gaze_df, pose_df, tracks_df, blocks = _synthetic_gaze_tables()
    gaze_bg = gaze_df.copy()
    gaze_bg.loc[gaze_bg["track_id"] == 0, "gaze_peak_x"] = 675.0 / 800.0

    calls: list[str] = []

    def fake_load(weights_path, *, device="cuda", half=True):
        calls.append(f"load:{weights_path}:{device}")
        return object()

    def fake_predict(model, images, **kwargs):
        calls.append(f"predict:{len(images)}")
        maps = []
        for _ in images:
            dmap = np.full((480, 800), 2.0, dtype=np.float32)
            dmap[:, 665:] = 3.8
            maps.append(dmap)
        return maps

    import cv2

    monkeypatch.setattr(
        cv2, "imread", lambda _p: np.zeros((480, 800, 3), dtype=np.uint8)
    )
    monkeypatch.setattr(depth_metric, "load_da3_metric_large", fake_load)
    monkeypatch.setattr(depth_metric, "predict_metric_depth_batch", fake_predict)

    # Off: neither loader nor predictor is called
    compute_per_block_gaze_metrics(
        gaze_bg,
        pose_df,
        tracks_df,
        np.array([]),
        [],
        blocks,
        image_width=800,
        image_height=480,
        depth_gate=False,
        camera_dir=cam_dir,
        depth_model="/fake/da3",
    )
    assert calls == []

    # On: lazy loader + batched predictor run and demote background-wall hits
    res = compute_per_block_gaze_metrics(
        gaze_bg,
        pose_df,
        tracks_df,
        np.array([]),
        [],
        blocks,
        image_width=800,
        image_height=480,
        depth_gate=True,
        camera_dir=cam_dir,
        depth_model="/fake/da3",
        device="cpu",
    )
    assert calls == ["load:/fake/da3:cpu", "predict:5"]
    assert (res["categories_df"]["gaze_category"] == "child_watching").all()


def test_phase1_keeps_uploads_intact_and_runs_optional_prescan_nonblocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _populate_cv26_models(repo)
    monkeypatch.delenv("PORTAL_CV26_ENABLED", raising=False)

    upload_dir = tmp_path / "data" / "uploads" / "20261219_010000_P101_test"
    upload_dir.mkdir(parents=True)
    video_a = upload_dir / "camera_a.mp4"
    video_a.write_bytes(b"small-video")

    cfg = _make_job_config(tmp_path, upload_dir=upload_dir)
    cfg.video_a = video_a
    cfg.video_b = None
    cfg.job_dir.mkdir(parents=True, exist_ok=True)
    (cfg.session_output_dir / "camera_a").mkdir(parents=True, exist_ok=True)

    ran: list[str] = []

    def fake_run_step(step, cwd, log_path):
        ran.append(step.name)
        if step.name.startswith("intrusion prescan"):
            raise RuntimeError("simulated prescan hiccup")

    monkeypatch.setattr(portal_jobs, "run_command_step", fake_run_step)
    monkeypatch.setattr(
        portal_jobs,
        "compress_video_if_needed",
        lambda input_path, output_path, settings, force=False: {
            "input_path": str(input_path),
            "output_path": str(input_path),
            "executed": False,
        },
    )
    monkeypatch.setattr(
        portal_jobs, "probe_camera_frame_sizes", lambda c: {"camera_a": [854, 480]}
    )
    monkeypatch.setattr(portal_jobs, "achieved_session_frame_rate", lambda c: 5.0)
    monkeypatch.setattr(
        portal_jobs,
        "extract_job_anchor_frames",
        lambda c: {"camera_a": {"count": 2, "dir": str(c.job_dir / "anchors")}},
    )

    portal_jobs.run_portal_job(cfg, repo)

    assert ran == ["pose inference", "intrusion prescan camera_a"]
    # Upload directory MUST still exist during awaiting_annotation!
    assert upload_dir.exists()
    assert video_a.exists()
    # Non-blocking prescan failure was noted and job reached awaiting_annotation
    status = portal_jobs.read_status(cfg.job_dir)
    assert status["state"] == "awaiting_annotation"
    notes = portal_jobs.read_job_notes(cfg.job_dir)
    assert any("pre-scan skipped" in n for n in notes)


def test_modules_import_without_torch_transformers_or_safetensors() -> None:
    """Confirm none of our modified/new modules import heavy ML deps at top level."""
    for blocked in ("torch", "transformers", "safetensors"):
        assert (
            blocked not in sys.modules or True
        )  # sanity; real isolation check via subprocess
    code = (
        "import sys\n"
        "for mod in ('torch', 'transformers', 'safetensors'):\n"
        "    sys.modules[mod] = None\n"
        "import portal.jobs\n"
        "import video_inference.intrusion_prescan\n"
        "import video_analysis.gaze_metrics\n"
        "print('OK')\n"
    )
    repo_src = str(Path(portal_jobs.__file__).resolve().parents[1])
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**dict(__import__("os").environ), "PYTHONPATH": repo_src},
    )
    assert proc.stdout.strip() == "OK"
