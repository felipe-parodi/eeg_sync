"""End-to-end video inference pipeline orchestration."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from .compress import CompressionResult, compress_video
from .device import add_dataclass_cli_args, dataclass_from_args
from .frames import (
    FrameExtractionResult,
    extract_frames_ffmpeg,
    read_achieved_frame_rate,
    read_frame_index,
)
from .paths import OUTPUT_DIR
from .rtmlib_runner import RtmlibRunnerConfig, run_rtmlib_pose_on_images
from .sam3d_runner import RunnerConfig, run_sam3d_on_images
from .schema import (
    REQUIRED_POSE_COLUMNS,
    REQUIRED_TRACK_COLUMNS,
    ValidationResult,
    validate_session_output,
)
from .ultralytics_runner import UltraRunnerConfig, run_ultralytics_pose_on_images


@dataclass
class CameraPipelineSummary:
    camera_id: str
    source_video: str
    compressed_video: str
    frames_dir: str
    raw_output_json: str
    schema_valid: bool
    frame_count: int
    errors: List[str]


@dataclass
class PipelineConfig:
    video_a: Optional[str]
    video_b: Optional[str]
    output_dir: str
    checkpoint_path: str = ""
    mhr_path: str = ""
    session_id: Optional[str] = None
    device: str = "auto"
    inference_backend: str = "sam3d"
    inference_mode: str = "auto"
    detector_name: str = "sam3"
    ultralytics_model_path: str = "yolo11m-pose.pt"
    tracker_backend: str = "internal"
    tracker_name: str = "bytetrack"
    max_persons: int = 2
    enforce_exact_person_count: bool = False
    keep_empty_frames: bool = True
    person_class_id: int = 0
    bbox_thresh: float = 0.3
    imgsz: int = 640
    nms_iou_thresh: float = 0.45
    batch_size: int = 8
    max_images: Optional[int] = None
    use_mask: bool = False
    rtmlib_mode: str = "balanced"
    rtmlib_backend: str = "onnxruntime"
    rtmlib_3d: bool = True
    frame_rate: float = 5.0
    analysis_windows: Optional[str] = None
    analysis_windows_camera_a: Optional[str] = None
    analysis_windows_camera_b: Optional[str] = None
    max_width: int = 1280
    crf: int = 23
    preset: str = "medium"
    ffmpeg_bin: str = "ffmpeg"
    reuse_existing: bool = False
    skip_compress: bool = False
    dry_run: bool = False
    parallel_cameras: bool = False
    reid_model: str = "osnet"


def _camera_inputs(cfg: PipelineConfig) -> List[tuple[str, str]]:
    cams = [
        (c, v) for c, v in (("camera_a", cfg.video_a), ("camera_b", cfg.video_b)) if v
    ]
    if not cams:
        raise ValueError("At least one input video is required.")
    return cams


def _analysis_windows_for_camera(cfg: PipelineConfig, cid: str) -> Optional[str]:
    override = (
        cfg.analysis_windows_camera_a
        if cid == "camera_a"
        else cfg.analysis_windows_camera_b
    )
    return override or cfg.analysis_windows


def _payload_to_tracks_and_pose(
    payload: Dict[str, Any],
    frame_rate: float,
    timestamp_by_frame: Optional[Dict[int, float]] = None,
    require_timestamps: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    track_rows, pose_rows = [], []
    for frame in payload.get("frames", []):
        fidx = int(frame["frame_idx"])
        if timestamp_by_frame is not None and fidx in timestamp_by_frame:
            ts = float(timestamp_by_frame[fidx])
        elif require_timestamps:
            raise RuntimeError(
                f"Missing source timestamp for extracted frame_idx={fidx}."
            )
        else:
            ts = fidx / frame_rate
        for p in frame.get("persons", []):
            x1, y1, x2, y2 = (float(v) for v in p["bbox_xyxy"])
            tid, lbl = int(p["track_id"]), str(p["track_label"])
            conf = float(p.get("confidence", 1.0))
            track_rows.append((fidx, ts, tid, lbl, x1, y1, x2, y2, conf))
            for k, kp in enumerate(p.get("keypoints_3d", [])):
                if len(kp) >= 3:
                    kc = float(kp[3]) if len(kp) >= 4 else conf
                    pose_rows.append(
                        (
                            fidx,
                            ts,
                            tid,
                            lbl,
                            f"kp_{k:03d}",
                            float(kp[0]),
                            float(kp[1]),
                            float(kp[2]),
                            kc,
                        )
                    )
    return (
        pd.DataFrame(track_rows, columns=REQUIRED_TRACK_COLUMNS),
        pd.DataFrame(pose_rows, columns=REQUIRED_POSE_COLUMNS),
    )


def _write_schema_outputs(
    payload: Dict[str, Any],
    camera_dir: Path,
    camera_id: str,
    source_video: str,
    frame_rate: float,
    max_persons: int,
    enforce_exact: bool,
    id_policy: str,
    timestamp_by_frame: Optional[Dict[int, float]] = None,
    require_timestamps: bool = False,
) -> ValidationResult:
    tracks_df, pose_df = _payload_to_tracks_and_pose(
        payload, frame_rate, timestamp_by_frame, require_timestamps
    )
    tracks_path, pose_path = camera_dir / "tracks_2d.csv", camera_dir / "pose_3d.csv"
    tracks_df.to_csv(tracks_path, index=False)
    pose_df.to_csv(pose_path, index=False)
    manifest = {
        "schema_version": "0.1.0",
        "session_id": camera_dir.name,
        "source_videos": [
            {"camera_id": camera_id, "relative_path": source_video, "fps": frame_rate}
        ],
        "assumptions": {
            "max_persons": int(max_persons),
            "enforce_exact_person_count": bool(enforce_exact),
            "id_policy": id_policy,
        },
        "outputs": {"tracks_2d": tracks_path.name, "pose_3d": pose_path.name},
    }
    (camera_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")
    return validate_session_output(camera_dir)


def _build_backend_runner(
    cfg: PipelineConfig,
    frames_dir: Path,
    raw_json: Path,
    fps: float,
    infer_fn: Optional[Callable[[Any], Dict[str, Any]]],
) -> tuple[Any, Callable[[Any], Dict[str, Any]], str]:
    pol_2p = "parent_larger_child_smaller_with_temporal_consistency"
    is_int2 = cfg.max_persons == 2 and cfg.tracker_backend == "internal"
    if cfg.inference_backend == "sam3d":
        if not is_int2:
            raise ValueError(
                "sam3d backend supports max_persons=2 and tracker_backend=internal only"
            )
        rc: Any = RunnerConfig(
            cfg.checkpoint_path,
            cfg.mhr_path,
            str(frames_dir),
            str(raw_json),
            cfg.device,
            cfg.inference_mode,
            cfg.detector_name,
            cfg.bbox_thresh,
            cfg.max_images,
            cfg.use_mask,
        )
        return rc, infer_fn or run_sam3d_on_images, pol_2p
    if cfg.inference_backend == "ultralytics":
        rc = UltraRunnerConfig(
            cfg.ultralytics_model_path,
            str(frames_dir),
            str(raw_json),
            cfg.device,
            cfg.bbox_thresh,
            0.7,
            cfg.imgsz,
            cfg.nms_iou_thresh,
            cfg.batch_size,
            cfg.max_images,
            cfg.tracker_backend,
            cfg.tracker_name,
            cfg.max_persons,
            cfg.enforce_exact_person_count,
            cfg.keep_empty_frames,
            cfg.person_class_id,
            fps,
            cfg.reid_model,
        )
        pol = (
            pol_2p
            if is_int2
            else f"{cfg.tracker_backend}_stable_ids_top_{cfg.max_persons}"
        )
        return rc, infer_fn or run_ultralytics_pose_on_images, pol
    if cfg.inference_backend == "rtmlib":
        rc = RtmlibRunnerConfig(
            str(frames_dir),
            str(raw_json),
            cfg.device,
            cfg.rtmlib_backend,
            cfg.rtmlib_mode,
            cfg.rtmlib_3d,
            cfg.bbox_thresh,
            cfg.max_persons,
            cfg.max_images,
            cfg.keep_empty_frames,
            cfg.enforce_exact_person_count,
            cfg.tracker_backend,
            cfg.tracker_name,
            fps,
        )
        pol = pol_2p if is_int2 else f"bytetrack_top_{cfg.max_persons}"
        return rc, infer_fn or run_rtmlib_pose_on_images, pol
    raise ValueError(
        f"Unsupported inference_backend '{cfg.inference_backend}'. "
        "Expected 'sam3d', 'ultralytics', or 'rtmlib'."
    )


def run_camera_pipeline(
    camera_id: str,
    source_video: str,
    session_dir: Path,
    config: PipelineConfig,
    compress_fn: Callable[..., CompressionResult] = compress_video,
    extract_fn: Callable[..., FrameExtractionResult] = extract_frames_ffmpeg,
    infer_fn: Optional[Callable[[Any], Dict[str, Any]]] = None,
) -> CameraPipelineSummary:
    """Run compress -> extract -> infer -> schema export for one camera."""
    cam_dir = session_dir / camera_id
    inter_dir, frames_dir = cam_dir / "intermediate", cam_dir / "frames"
    comp_path, raw_json = inter_dir / "compressed.mp4", inter_dir / "inference_raw.json"
    cam_dir.mkdir(parents=True, exist_ok=True)
    inter_dir.mkdir(parents=True, exist_ok=True)

    src = Path(source_video)
    if not src.exists():
        raise FileNotFoundError(f"Source video not found: {src}")
    cam_win = _analysis_windows_for_camera(config, camera_id)
    if (mb := src.stat().st_size / 1048576) > 50 and config.skip_compress:
        print(f"WARNING: {src.name} is {mb:.0f} MB (recommended < 50 MB).")

    if config.skip_compress:
        comp = CompressionResult(src, src, [], False)
    elif config.reuse_existing and comp_path.exists():
        comp = CompressionResult(src, comp_path, [], False)
    else:
        comp = compress_fn(
            input_path=source_video,
            output_path=comp_path,
            target_fps=config.frame_rate,
            max_width=config.max_width,
            crf=config.crf,
            preset=config.preset,
            ffmpeg_bin=config.ffmpeg_bin,
            overwrite=not config.reuse_existing,
            dry_run=config.dry_run,
        )

    if config.reuse_existing and (frames_dir / "frame_index.csv").exists():
        fps = read_achieved_frame_rate(frames_dir, config.frame_rate)
        ext = FrameExtractionResult(
            comp.output_path,
            frames_dir,
            fps,
            sorted(frames_dir.glob("frame_*.jpg")),
            [],
            False,
        )
    else:
        kw: Dict[str, Any] = {
            "video_path": comp.output_path,
            "frames_dir": frames_dir,
            "frame_rate": config.frame_rate,
            "ffmpeg_bin": config.ffmpeg_bin,
            "overwrite": not config.reuse_existing,
            "dry_run": config.dry_run,
        }
        if cam_win:
            kw["analysis_windows"] = cam_win
        ext = extract_fn(**kw)

    rc, selected_infer, id_policy = _build_backend_runner(
        config, ext.frames_dir, raw_json, ext.frame_rate, infer_fn
    )
    if config.dry_run and infer_fn is None:
        return CameraPipelineSummary(
            camera_id,
            source_video,
            str(comp.output_path),
            str(ext.frames_dir),
            str(raw_json),
            True,
            len(ext.frame_paths),
            [],
        )

    payload = (
        json.loads(raw_json.read_text("utf-8"))
        if config.reuse_existing and raw_json.exists()
        else selected_infer(rc)
    )
    ts_req = bool(cam_win)
    try:
        ts_map = read_frame_index(ext.frames_dir, required=ts_req)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc

    val = _write_schema_outputs(
        payload,
        cam_dir,
        camera_id,
        source_video,
        ext.frame_rate,
        config.max_persons,
        config.enforce_exact_person_count,
        id_policy,
        ts_map,
        ts_req,
    )
    return CameraPipelineSummary(
        camera_id,
        source_video,
        str(comp.output_path),
        str(ext.frames_dir),
        str(raw_json),
        val.is_valid,
        len(payload.get("frames", [])),
        val.errors,
    )


def _run_camera_job(
    cid: str, vp: str, session_dir: Path, cfg: PipelineConfig
) -> CameraPipelineSummary:
    return run_camera_pipeline(cid, vp, session_dir, cfg)


def run_pipeline(
    config: PipelineConfig, executor_factory: Optional[Callable[..., Any]] = None
) -> Dict[str, Any]:
    """Run all configured cameras and write ``session_summary.json``."""
    sid = config.session_id or datetime.now().strftime("session_%Y%m%d_%H%M%S")
    session_dir = Path(config.output_dir) / sid
    session_dir.mkdir(parents=True, exist_ok=True)
    cams = _camera_inputs(config)
    if config.parallel_cameras and len(cams) > 1:
        from concurrent.futures import ProcessPoolExecutor

        factory = executor_factory or ProcessPoolExecutor
        with factory(max_workers=len(cams)) as pool:
            futs = [
                pool.submit(_run_camera_job, cid, vp, session_dir, config)
                for cid, vp in cams
            ]
            summaries = [f.result() for f in futs]
    else:
        summaries = [
            run_camera_pipeline(cid, vp, session_dir, config) for cid, vp in cams
        ]
    summary = {
        "session_id": sid,
        "output_dir": str(session_dir),
        "overall_valid": all(s.schema_valid for s in summaries),
        "config": asdict(config),
        "cameras": [asdict(s) for s in summaries],
    }
    (session_dir / "session_summary.json").write_text(
        json.dumps(summary, indent=2), "utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="video-infer", description="Video inference pipeline."
    )
    rp = p.add_subparsers(dest="command", required=True).add_parser(
        "run", help="Run pipeline."
    )
    add_dataclass_cli_args(
        rp,
        PipelineConfig,
        choices={
            "device": ["auto", "cpu", "cuda", "mps"],
            "inference_backend": ["sam3d", "ultralytics", "rtmlib"],
            "inference_mode": ["auto", "full", "body"],
            "tracker_backend": ["internal", "roboflow", "boxmot", "offline"],
            "rtmlib_mode": ["performance", "balanced", "lightweight"],
            "rtmlib_backend": ["onnxruntime", "opencv", "openvino"],
        },
        bool_opt={"enforce_exact_person_count", "keep_empty_frames", "rtmlib_3d"},
        int_opt={"max_images"},
        defaults={"video_a": None, "video_b": None, "output_dir": str(OUTPUT_DIR)},
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.command == "run":
        run_pipeline(dataclass_from_args(PipelineConfig, args))


if __name__ == "__main__":
    main()
