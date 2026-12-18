"""End-to-end video inference pipeline orchestration."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from .compress import CompressionResult, compress_video
from .frames import (
    FrameExtractionResult,
    extract_frames_ffmpeg,
    read_achieved_frame_rate,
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
    """Per-camera pipeline summary."""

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
    """Full pipeline configuration."""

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


def _default_session_id() -> str:
    return datetime.now().strftime("session_%Y%m%d_%H%M%S")


def _camera_inputs(config: PipelineConfig) -> List[tuple[str, str]]:
    camera_list = []
    if config.video_a:
        camera_list.append(("camera_a", config.video_a))
    if config.video_b:
        camera_list.append(("camera_b", config.video_b))
    if not camera_list:
        raise ValueError("At least one input video is required.")
    return camera_list


def _analysis_windows_for_camera(
    config: PipelineConfig, camera_id: str
) -> Optional[str]:
    """Return camera-specific analysis windows with global fallback."""
    if camera_id == "camera_a" and config.analysis_windows_camera_a:
        return config.analysis_windows_camera_a
    if camera_id == "camera_b" and config.analysis_windows_camera_b:
        return config.analysis_windows_camera_b
    return config.analysis_windows


def _payload_to_tracks_and_pose(
    payload: Dict[str, Any],
    frame_rate: float,
    timestamp_by_frame: Optional[Dict[int, float]] = None,
    require_timestamps: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    track_rows: List[Dict[str, Any]] = []
    pose_rows: List[Dict[str, Any]] = []

    for frame in payload.get("frames", []):
        frame_idx = int(frame["frame_idx"])
        if timestamp_by_frame is not None and frame_idx in timestamp_by_frame:
            timestamp_s = float(timestamp_by_frame[frame_idx])
        elif require_timestamps:
            raise RuntimeError(
                f"Missing source timestamp for extracted frame_idx={frame_idx}. "
                "Regenerate frames or fix frame_index.csv before running segmented inference."
            )
        else:
            timestamp_s = frame_idx / frame_rate
        persons = frame.get("persons", [])

        for person in persons:
            bbox = person["bbox_xyxy"]
            track_id = int(person["track_id"])
            track_label = str(person["track_label"])
            confidence = float(person.get("confidence", 1.0))

            track_rows.append(
                {
                    "frame_idx": frame_idx,
                    "timestamp_s": timestamp_s,
                    "track_id": track_id,
                    "track_label": track_label,
                    "bbox_x1": float(bbox[0]),
                    "bbox_y1": float(bbox[1]),
                    "bbox_x2": float(bbox[2]),
                    "bbox_y2": float(bbox[3]),
                    "track_confidence": confidence,
                }
            )

            keypoints = person.get("keypoints_3d", [])
            for kp_idx, keypoint in enumerate(keypoints):
                if len(keypoint) < 3:
                    continue
                keypoint_confidence = (
                    float(keypoint[3]) if len(keypoint) >= 4 else confidence
                )
                pose_rows.append(
                    {
                        "frame_idx": frame_idx,
                        "timestamp_s": timestamp_s,
                        "track_id": track_id,
                        "track_label": track_label,
                        "keypoint_name": f"kp_{kp_idx:03d}",
                        "x_m": float(keypoint[0]),
                        "y_m": float(keypoint[1]),
                        "z_m": float(keypoint[2]),
                        "keypoint_confidence": keypoint_confidence,
                    }
                )

    tracks_df = pd.DataFrame(track_rows, columns=REQUIRED_TRACK_COLUMNS)
    pose_df = pd.DataFrame(pose_rows, columns=REQUIRED_POSE_COLUMNS)
    return tracks_df, pose_df


def _write_schema_outputs(
    payload: Dict[str, Any],
    camera_output_dir: Path,
    camera_id: str,
    source_video: str,
    frame_rate: float,
    max_persons: int,
    enforce_exact_person_count: bool,
    id_policy: str,
    timestamp_by_frame: Optional[Dict[int, float]] = None,
    require_timestamps: bool = False,
) -> ValidationResult:
    tracks_df, pose_df = _payload_to_tracks_and_pose(
        payload,
        frame_rate=frame_rate,
        timestamp_by_frame=timestamp_by_frame,
        require_timestamps=require_timestamps,
    )

    tracks_path = camera_output_dir / "tracks_2d.csv"
    pose_path = camera_output_dir / "pose_3d.csv"
    manifest_path = camera_output_dir / "manifest.json"

    tracks_df.to_csv(tracks_path, index=False)
    pose_df.to_csv(pose_path, index=False)

    manifest = {
        "schema_version": "0.1.0",
        "session_id": camera_output_dir.name,
        "source_videos": [
            {
                "camera_id": camera_id,
                "relative_path": source_video,
                "fps": frame_rate,
            }
        ],
        "assumptions": {
            "max_persons": int(max_persons),
            "enforce_exact_person_count": bool(enforce_exact_person_count),
            "id_policy": id_policy,
        },
        "outputs": {
            "tracks_2d": tracks_path.name,
            "pose_3d": pose_path.name,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return validate_session_output(camera_output_dir)


def _read_frame_index_timestamps(
    frames_dir: Path,
    *,
    required: bool = False,
) -> Dict[int, float]:
    """Read original source timestamps from a frame index if present."""
    index_path = frames_dir / "frame_index.csv"
    if not index_path.exists():
        if required:
            raise RuntimeError(
                f"Missing required frame timestamp index: {index_path}. "
                "Segmented inference needs frame_index.csv to preserve source-video times."
            )
        return {}
    frame_index = pd.read_csv(index_path)
    if "frame_idx" not in frame_index.columns or "timestamp_s" not in frame_index:
        if required:
            raise RuntimeError(
                f"{index_path} must contain frame_idx and timestamp_s columns "
                "for segmented inference."
            )
        return {}
    if frame_index[["frame_idx", "timestamp_s"]].isna().any().any():
        raise RuntimeError(
            f"{index_path} contains blank frame_idx or timestamp_s values."
        )
    return {
        int(row.frame_idx): float(row.timestamp_s)
        for row in frame_index[["frame_idx", "timestamp_s"]].itertuples(index=False)
    }


def run_camera_pipeline(
    camera_id: str,
    source_video: str,
    session_dir: Path,
    config: PipelineConfig,
    compress_fn: Callable[..., CompressionResult] = compress_video,
    extract_fn: Callable[..., FrameExtractionResult] = extract_frames_ffmpeg,
    infer_fn: Optional[Callable[[Any], Dict[str, Any]]] = None,
) -> CameraPipelineSummary:
    camera_dir = session_dir / camera_id
    intermediate_dir = camera_dir / "intermediate"
    frames_dir = camera_dir / "frames"
    compressed_video_path = intermediate_dir / "compressed.mp4"
    raw_output_json = intermediate_dir / "inference_raw.json"

    camera_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir.mkdir(parents=True, exist_ok=True)

    source_video_path = Path(source_video)
    if not source_video_path.exists():
        raise FileNotFoundError(f"Source video not found: {source_video_path}")
    camera_analysis_windows = _analysis_windows_for_camera(config, camera_id)

    # Warn if the video is suspiciously large (likely uncompressed).
    _MAX_RECOMMENDED_MB = 50
    video_size_mb = source_video_path.stat().st_size / (1024 * 1024)
    if video_size_mb > _MAX_RECOMMENDED_MB and config.skip_compress:
        print(
            f"WARNING: {source_video_path.name} is {video_size_mb:.0f} MB "
            f"(recommended < {_MAX_RECOMMENDED_MB} MB). "
            "Running inference on large/uncompressed video will be very slow. "
            "Consider compressing first with video-compress-rapid."
        )

    if config.skip_compress:
        compression_result = CompressionResult(
            input_path=source_video_path,
            output_path=source_video_path,
            command=[],
            executed=False,
        )
    elif config.reuse_existing and compressed_video_path.exists():
        compression_result = CompressionResult(
            input_path=Path(source_video),
            output_path=compressed_video_path,
            command=[],
            executed=False,
        )
    else:
        compression_result = compress_fn(
            input_path=source_video,
            output_path=compressed_video_path,
            target_fps=config.frame_rate,
            max_width=config.max_width,
            crf=config.crf,
            preset=config.preset,
            ffmpeg_bin=config.ffmpeg_bin,
            overwrite=not config.reuse_existing,
            dry_run=config.dry_run,
        )

    if config.reuse_existing and (frames_dir / "frame_index.csv").exists():
        existing_frames = sorted(frames_dir.glob("frame_*.jpg"))
        extraction_result = FrameExtractionResult(
            video_path=compression_result.output_path,
            frames_dir=frames_dir,
            frame_rate=read_achieved_frame_rate(frames_dir, config.frame_rate),
            frame_paths=existing_frames,
            command=[],
            executed=False,
        )
    else:
        extract_kwargs: Dict[str, Any] = {
            "video_path": compression_result.output_path,
            "frames_dir": frames_dir,
            "frame_rate": config.frame_rate,
            "ffmpeg_bin": config.ffmpeg_bin,
            "overwrite": not config.reuse_existing,
            "dry_run": config.dry_run,
        }
        if camera_analysis_windows:
            extract_kwargs["analysis_windows"] = camera_analysis_windows
        extraction_result = extract_fn(**extract_kwargs)

    if config.inference_backend == "sam3d":
        if config.max_persons != 2:
            raise ValueError("sam3d backend currently supports max_persons=2 only")
        if config.tracker_backend != "internal":
            raise ValueError(
                "sam3d backend currently supports tracker_backend=internal only"
            )

        runner_config: Any = RunnerConfig(
            checkpoint_path=config.checkpoint_path,
            mhr_path=config.mhr_path,
            image_folder=str(extraction_result.frames_dir),
            output_json=str(raw_output_json),
            device=config.device,
            inference_mode=config.inference_mode,
            detector_name=config.detector_name,
            bbox_thresh=config.bbox_thresh,
            max_images=config.max_images,
            use_mask=config.use_mask,
        )
        selected_infer_fn = infer_fn or run_sam3d_on_images
        id_policy = "parent_larger_child_smaller_with_temporal_consistency"
    elif config.inference_backend == "ultralytics":
        runner_config = UltraRunnerConfig(
            model_path=config.ultralytics_model_path,
            image_folder=str(extraction_result.frames_dir),
            output_json=str(raw_output_json),
            device=config.device,
            conf=config.bbox_thresh,
            imgsz=config.imgsz,
            nms_iou_thresh=config.nms_iou_thresh,
            batch_size=config.batch_size,
            max_images=config.max_images,
            tracker_backend=config.tracker_backend,
            tracker_name=config.tracker_name,
            max_persons=config.max_persons,
            enforce_exact_person_count=config.enforce_exact_person_count,
            keep_empty_frames=config.keep_empty_frames,
            person_class_id=config.person_class_id,
            frame_rate=extraction_result.frame_rate,
        )
        selected_infer_fn = infer_fn or run_ultralytics_pose_on_images
        if config.max_persons == 2 and config.tracker_backend == "internal":
            id_policy = "parent_larger_child_smaller_with_temporal_consistency"
        else:
            id_policy = f"{config.tracker_backend}_stable_ids_top_{config.max_persons}"
    elif config.inference_backend == "rtmlib":
        runner_config = RtmlibRunnerConfig(
            image_folder=str(extraction_result.frames_dir),
            output_json=str(raw_output_json),
            device=config.device,
            backend=config.rtmlib_backend,
            mode=config.rtmlib_mode,
            mode_3d=config.rtmlib_3d,
            kpt_thr=config.bbox_thresh,
            max_persons=config.max_persons,
            max_images=config.max_images,
            keep_empty_frames=config.keep_empty_frames,
            enforce_exact_person_count=config.enforce_exact_person_count,
            tracker_backend=config.tracker_backend,
            tracker_name=config.tracker_name,
            frame_rate=extraction_result.frame_rate,
        )
        selected_infer_fn = infer_fn or run_rtmlib_pose_on_images
        if config.max_persons == 2 and config.tracker_backend == "internal":
            id_policy = "parent_larger_child_smaller_with_temporal_consistency"
        else:
            id_policy = f"bytetrack_top_{config.max_persons}"
    else:
        raise ValueError(
            f"Unsupported inference_backend '{config.inference_backend}'. "
            "Expected 'sam3d', 'ultralytics', or 'rtmlib'."
        )

    if config.reuse_existing and raw_output_json.exists():
        payload = json.loads(raw_output_json.read_text(encoding="utf-8"))
    else:
        payload = selected_infer_fn(runner_config)

    timestamps_required = bool(camera_analysis_windows)
    timestamp_by_frame = _read_frame_index_timestamps(
        extraction_result.frames_dir,
        required=timestamps_required,
    )
    validation = _write_schema_outputs(
        payload=payload,
        camera_output_dir=camera_dir,
        camera_id=camera_id,
        source_video=source_video,
        frame_rate=extraction_result.frame_rate,
        max_persons=config.max_persons,
        enforce_exact_person_count=config.enforce_exact_person_count,
        id_policy=id_policy,
        timestamp_by_frame=timestamp_by_frame,
        require_timestamps=timestamps_required,
    )

    return CameraPipelineSummary(
        camera_id=camera_id,
        source_video=source_video,
        compressed_video=str(compression_result.output_path),
        frames_dir=str(extraction_result.frames_dir),
        raw_output_json=str(raw_output_json),
        schema_valid=validation.is_valid,
        frame_count=len(payload.get("frames", [])),
        errors=validation.errors,
    )


def _run_camera_job(
    camera_id: str, video_path: str, session_dir: Path, config: PipelineConfig
) -> CameraPipelineSummary:
    """Picklable entry point for running one camera in a worker."""
    return run_camera_pipeline(
        camera_id=camera_id,
        source_video=video_path,
        session_dir=session_dir,
        config=config,
    )


def _cuda_device_count() -> int:
    """Return available CUDA GPU count, or 0 when CUDA/torch is unavailable."""
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001 - optional GPU probe
        pass
    return 0


def _camera_config_for_parallel(
    config: PipelineConfig, camera_index: int, gpu_count: int
) -> PipelineConfig:
    """Pin each parallel camera to its own CUDA device when 2+ GPUs exist."""
    if gpu_count >= 2 and config.device in {"cuda", "auto"}:
        return replace(config, device=f"cuda:{camera_index % gpu_count}")
    return config


def run_pipeline(
    config: PipelineConfig,
    executor_factory: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Run every configured camera and write ``session_summary.json``.

    Args:
        config: Pipeline configuration. With ``parallel_cameras`` the cameras
            run concurrently (one process each by default): the GPU is mostly
            idle during the CPU-bound parts of a single camera, and when two
            or more CUDA GPUs are available each camera is pinned to its own
            GPU (``cuda:0``, ``cuda:1``).
        executor_factory: ``concurrent.futures`` executor class used for
            parallel cameras (tests pass a thread pool).

    Returns:
        The session summary payload.
    """
    session_id = config.session_id or _default_session_id()
    session_dir = Path(config.output_dir) / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    cameras = list(_camera_inputs(config))
    if config.parallel_cameras and len(cameras) > 1:
        from concurrent.futures import ProcessPoolExecutor

        gpu_count = _cuda_device_count() if config.device in {"cuda", "auto"} else 0
        factory = executor_factory or ProcessPoolExecutor
        with factory(max_workers=len(cameras)) as pool:
            futures = [
                pool.submit(
                    _run_camera_job,
                    camera_id,
                    video_path,
                    session_dir,
                    _camera_config_for_parallel(config, idx, gpu_count),
                )
                for idx, (camera_id, video_path) in enumerate(cameras)
            ]
            camera_summaries = [future.result() for future in futures]
    else:
        camera_summaries = [
            run_camera_pipeline(
                camera_id=camera_id,
                source_video=video_path,
                session_dir=session_dir,
                config=config,
            )
            for camera_id, video_path in cameras
        ]

    overall_valid = all(summary.schema_valid for summary in camera_summaries)
    summary_payload = {
        "session_id": session_id,
        "output_dir": str(session_dir),
        "overall_valid": overall_valid,
        "config": asdict(config),
        "cameras": [asdict(summary) for summary in camera_summaries],
    }
    (session_dir / "session_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    return summary_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-infer",
        description="Video inference pipeline (compress -> frames -> backend -> export).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run full video inference pipeline.")
    run_parser.add_argument("--video-a", default=None, type=str)
    run_parser.add_argument("--video-b", default=None, type=str)
    run_parser.add_argument("--output-dir", default=str(OUTPUT_DIR), type=str)
    run_parser.add_argument("--session-id", default=None, type=str)
    run_parser.add_argument("--checkpoint-path", default="", type=str)
    run_parser.add_argument("--mhr-path", default="", type=str)
    run_parser.add_argument(
        "--device",
        default="auto",
        help="Compute device (auto, cpu, cuda, cuda:<index>, or mps).",
    )
    run_parser.add_argument(
        "--inference-backend",
        default="sam3d",
        choices=["sam3d", "ultralytics", "rtmlib"],
    )
    run_parser.add_argument(
        "--inference-mode",
        default="auto",
        choices=["auto", "full", "body"],
    )
    run_parser.add_argument("--detector-name", default="sam3", type=str)
    run_parser.add_argument(
        "--ultralytics-model-path",
        default="yolo11m-pose.pt",
        type=str,
    )
    run_parser.add_argument(
        "--tracker-backend",
        default="internal",
        choices=["internal", "roboflow", "boxmot", "offline"],
    )
    run_parser.add_argument("--tracker-name", default="bytetrack", type=str)
    run_parser.add_argument("--max-persons", default=2, type=int)
    run_parser.add_argument(
        "--enforce-exact-person-count",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    run_parser.add_argument(
        "--keep-empty-frames",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    run_parser.add_argument("--person-class-id", default=0, type=int)
    run_parser.add_argument("--bbox-thresh", default=0.3, type=float)
    run_parser.add_argument("--imgsz", default=640, type=int)
    run_parser.add_argument("--nms-iou-thresh", default=0.45, type=float)
    run_parser.add_argument("--batch-size", default=8, type=int)
    run_parser.add_argument("--max-images", default=None, type=int)
    run_parser.add_argument("--use-mask", action="store_true", default=False)
    run_parser.add_argument("--frame-rate", default=5.0, type=float)
    run_parser.add_argument(
        "--analysis-windows",
        default=None,
        type=str,
        help="Optional windows to infer: name,start,end;name,start,end",
    )
    run_parser.add_argument(
        "--analysis-windows-camera-a",
        default=None,
        type=str,
        help="Optional camera A windows, overriding --analysis-windows.",
    )
    run_parser.add_argument(
        "--analysis-windows-camera-b",
        default=None,
        type=str,
        help="Optional camera B windows, overriding --analysis-windows.",
    )
    run_parser.add_argument("--max-width", default=1280, type=int)
    run_parser.add_argument("--crf", default=23, type=int)
    run_parser.add_argument("--preset", default="medium", type=str)
    run_parser.add_argument("--ffmpeg-bin", default="ffmpeg", type=str)
    run_parser.add_argument("--reuse-existing", action="store_true", default=False)
    run_parser.add_argument("--skip-compress", action="store_true", default=False)
    run_parser.add_argument("--dry-run", action="store_true", default=False)
    run_parser.add_argument(
        "--parallel-cameras",
        action="store_true",
        default=False,
        help="Process camera A and camera B at the same time.",
    )
    run_parser.add_argument(
        "--rtmlib-mode",
        default="balanced",
        choices=["performance", "balanced", "lightweight"],
    )
    run_parser.add_argument(
        "--rtmlib-backend",
        default="onnxruntime",
        choices=["onnxruntime", "opencv", "openvino"],
    )
    run_parser.add_argument(
        "--rtmlib-3d",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Wholebody3d (3D) if set, Body (2D) otherwise.",
    )

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.command == "run":
        cfg = PipelineConfig(
            video_a=args.video_a,
            video_b=args.video_b,
            output_dir=args.output_dir,
            checkpoint_path=args.checkpoint_path,
            mhr_path=args.mhr_path,
            session_id=args.session_id,
            device=args.device,
            inference_backend=args.inference_backend,
            inference_mode=args.inference_mode,
            detector_name=args.detector_name,
            ultralytics_model_path=args.ultralytics_model_path,
            tracker_backend=args.tracker_backend,
            tracker_name=args.tracker_name,
            max_persons=args.max_persons,
            enforce_exact_person_count=args.enforce_exact_person_count,
            keep_empty_frames=args.keep_empty_frames,
            person_class_id=args.person_class_id,
            bbox_thresh=args.bbox_thresh,
            imgsz=args.imgsz,
            nms_iou_thresh=args.nms_iou_thresh,
            batch_size=args.batch_size,
            max_images=args.max_images,
            use_mask=args.use_mask,
            rtmlib_mode=args.rtmlib_mode,
            rtmlib_backend=args.rtmlib_backend,
            rtmlib_3d=args.rtmlib_3d,
            frame_rate=args.frame_rate,
            analysis_windows=args.analysis_windows,
            analysis_windows_camera_a=args.analysis_windows_camera_a,
            analysis_windows_camera_b=args.analysis_windows_camera_b,
            max_width=args.max_width,
            crf=args.crf,
            preset=args.preset,
            ffmpeg_bin=args.ffmpeg_bin,
            reuse_existing=args.reuse_existing,
            skip_compress=args.skip_compress,
            dry_run=args.dry_run,
            parallel_cameras=args.parallel_cameras,
        )
        run_pipeline(cfg)


if __name__ == "__main__":
    main()
