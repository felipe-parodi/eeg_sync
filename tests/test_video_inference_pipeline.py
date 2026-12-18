"""Tests for the video_inference pipeline orchestrator."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from video_inference import pipeline as pipeline_module
from video_inference.compress import CompressionResult
from video_inference.frames import FrameExtractionResult
from video_inference.pipeline import (
    CameraPipelineSummary,
    PipelineConfig,
    run_camera_pipeline,
    run_pipeline,
)
from video_inference.schema import validate_session_output


def _fake_payload(n: int = 3) -> dict[str, Any]:
    def _p(tid, lbl, box, conf, kps):
        return {
            "track_id": tid,
            "track_label": lbl,
            "bbox_xyxy": box,
            "confidence": conf,
            "keypoints_3d": kps,
        }

    ps = [
        _p(
            0,
            "parent",
            [10.0, 20.0, 100.0, 220.0],
            0.95,
            [[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]],
        ),
        _p(
            1,
            "child",
            [140.0, 40.0, 220.0, 180.0],
            0.93,
            [[0.4, 0.5, 0.6], [0.5, 0.6, 0.7]],
        ),
    ]
    return {
        "frames": [
            {"frame_idx": i, "image_name": f"frame_{i:06d}.jpg", "persons": ps}
            for i in range(n)
        ]
    }


def _cam_summary(cid: str, src: str, sess: Path, _cfg: PipelineConfig):
    d = Path(sess) / cid
    d.mkdir(parents=True, exist_ok=True)
    return CameraPipelineSummary(
        cid,
        src,
        str(d / "intermediate/compressed.mp4"),
        str(d / "frames"),
        str(d / "intermediate/inference_raw.json"),
        True,
        2,
        [],
    )


def _run_cam(
    root: Path,
    *,
    cid: str = "camera_a",
    n: int = 3,
    idx_csv: str | None = None,
    fps_out: float | None = None,
    exp_win: str | None = None,
    exp_vid: Path | None = None,
    no_cmp: bool = False,
    payload: dict[str, Any] | None = None,
    default_infer: bool = False,
    seen: dict[str, Any] | None = None,
    **ov: Any,
) -> tuple[CameraPipelineSummary, Path]:
    root.mkdir(parents=True, exist_ok=True)
    src = root / f"{cid}_input.mp4"
    src.write_text("fake", "utf-8")
    cfg = PipelineConfig(
        **{
            "video_a": str(src) if cid == "camera_a" else None,
            "video_b": str(src) if cid == "camera_b" else None,
            "output_dir": str(root / "out"),
            "checkpoint_path": "fake.ckpt",
            "mhr_path": "fake_mhr.pt",
            "dry_run": True,
            **ov,
        }
    )

    def extract(**kw: Any) -> FrameExtractionResult:
        if exp_win is not None:
            assert kw["analysis_windows"] == exp_win
        if exp_vid is not None:
            assert Path(kw["video_path"]) == exp_vid
        fd = Path(kw["frames_dir"])
        fd.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            (fd / f"frame_{i + 1:06d}.jpg").write_text("x", "utf-8")
        if idx_csv is not None:
            (fd / "frame_index.csv").write_text(idx_csv, "utf-8")
        fps = float(fps_out if fps_out is not None else kw["frame_rate"])
        paths = sorted(fd.glob("frame_*.jpg"))
        return FrameExtractionResult(Path(kw["video_path"]), fd, fps, paths, [], False)

    def infer(rc: Any) -> dict[str, Any]:
        if seen is not None:
            seen["cls"] = rc.__class__.__name__
            seen["model"] = getattr(rc, "model_path", None)
            seen["fps"] = getattr(rc, "frame_rate", None)
        out = _fake_payload(n) if payload is None else payload
        Path(rc.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(rc.output_json).write_text(json.dumps(out), "utf-8")
        return out

    def compress(**kw: Any) -> CompressionResult:
        if no_cmp:
            raise AssertionError("compress_fn called with skip_compress=True")
        return CompressionResult(
            Path(kw["input_path"]), Path(kw["output_path"]), [], False
        )

    sess = root / "session"
    res = run_camera_pipeline(
        cid,
        str(src),
        sess,
        cfg,
        compress_fn=compress,
        extract_fn=extract,
        infer_fn=None if default_infer else infer,
    )
    return res, sess / cid


def test_camera_pipeline_schema_windows_skip_and_ultralytics(tmp_path: Path) -> None:
    s, cdir = _run_cam(
        tmp_path / "ok",
        idx_csv="frame_idx,timestamp_s,image_name\n0,0.0,frame_000000.jpg\n",
    )
    assert s.schema_valid and validate_session_output(cdir).is_valid

    def _ultra(sub: str, **kw):
        return _run_cam(tmp_path / sub, inference_backend="ultralytics", **kw)

    win = "free,0:10,0:11;storybook,0:20,0:20.5"
    csv_txt = (
        "frame_idx,timestamp_s,image_name,window_name,window_start_s,window_end_s\n"
        "0,10.0,frame_000001.jpg,free,10.0,11.0\n"
        "1,10.5,frame_000002.jpg,free,10.0,11.0\n"
        "2,20.0,frame_000003.jpg,storybook,20.0,20.5\n"
    )
    _, ts_dir = _ultra(
        "ts",
        ultralytics_model_path="yolo11m-pose.pt",
        frame_rate=2.0,
        analysis_windows=win,
        analysis_windows_camera_a=win,
        exp_win=win,
        idx_csv=csv_txt,
    )
    df = pd.read_csv(ts_dir / "tracks_2d.csv")
    assert df.groupby("frame_idx")["timestamp_s"].first().tolist() == [10.0, 10.5, 20.0]

    with pytest.raises(RuntimeError, match="frame_idx and timestamp_s"):
        _ultra(
            "bad_idx",
            n=1,
            analysis_windows_camera_a="free,0:10,0:11",
            idx_csv="frame_idx,image_name\n0,frame_000001.jpg\n",
        )

    sb, _ = _ultra(
        "cam_b",
        cid="camera_b",
        n=1,
        analysis_windows="global,0:01,0:02",
        analysis_windows_camera_b="cam_b,0:10,0:11",
        exp_win="cam_b,0:10,0:11",
        idx_csv="frame_idx,timestamp_s,image_name\n0,10.0,frame_000001.jpg\n",
    )
    assert sb.camera_id == "camera_b"

    skip_root = tmp_path / "skip"
    s_skip, _ = _run_cam(
        skip_root,
        n=2,
        skip_compress=True,
        no_cmp=True,
        exp_vid=skip_root / "camera_a_input.mp4",
    )
    assert s_skip.schema_valid

    seen: dict[str, Any] = {}
    s_u, _ = _ultra(
        "ultra",
        n=2,
        checkpoint_path="",
        mhr_path="",
        ultralytics_model_path="yolo11n-pose.pt",
        tracker_backend="internal",
        tracker_name="bytetrack",
        seen=seen,
    )
    assert s_u.schema_valid and seen["cls"] == "UltraRunnerConfig"
    assert seen["model"] == "yolo11n-pose.pt"


@pytest.mark.parametrize(
    ("has_a", "has_b", "parallel", "expected"),
    [
        (True, True, False, ["camera_a", "camera_b"]),
        (False, True, False, ["camera_b"]),
        (True, True, True, ["camera_a", "camera_b"]),
    ],
)
def test_run_pipeline_camera_selection_and_parallel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    has_a: bool,
    has_b: bool,
    parallel: bool,
    expected: list[str],
) -> None:
    va = tmp_path / "a.mp4" if has_a else None
    vb = tmp_path / "b.mp4" if has_b else None
    for p in (va, vb):
        if p:
            p.write_text("v", "utf-8")
    bar = threading.Barrier(2, timeout=5) if parallel else None

    def run_cam(*args):
        if bar is not None:
            bar.wait()
        return _cam_summary(*args)

    monkeypatch.setattr(pipeline_module, "run_camera_pipeline", run_cam)
    cfg = PipelineConfig(
        video_a=str(va) if va else None,
        video_b=str(vb) if vb else None,
        output_dir=str(tmp_path / "out"),
        checkpoint_path="fake.ckpt",
        mhr_path="fake_mhr.pt",
        dry_run=True,
        parallel_cameras=parallel,
    )
    kw = {"executor_factory": ThreadPoolExecutor} if parallel else {}
    summary = run_pipeline(cfg, **kw)
    assert summary["overall_valid"]
    assert [c["camera_id"] for c in summary["cameras"]] == expected


def test_pipeline_achieved_fps_zero_det_and_dry_run(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}
    s, cdir = _run_cam(
        tmp_path,
        n=0,
        fps_out=4.0,
        payload={"frames": []},
        seen=seen,
        inference_backend="ultralytics",
        frame_rate=5.0,
        skip_compress=True,
        dry_run=False,
    )
    assert seen["fps"] == 4.0 and not s.schema_valid
    assert any("empty" in e for e in s.errors)
    assert "frame_idx" in (cdir / "tracks_2d.csv").read_text("utf-8")

    dry, _ = _run_cam(
        tmp_path / "dry",
        n=0,
        fps_out=4.0,
        default_infer=True,
        inference_backend="ultralytics",
        skip_compress=True,
        dry_run=True,
    )
    assert dry.schema_valid and dry.frame_count == 0
