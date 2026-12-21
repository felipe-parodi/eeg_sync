"""Single persistent per-camera Phase-2 worker process.

Runs all Phase-2 stages for one camera (association, keypoint refinement,
close-contact refinement, depth caching, visibility scoring, interpolation,
smoothing, pose metrics, batched overlay rendering, and optional gaze stages)
inside one Python process instead of spawning 15–20 sequential subprocesses.

This eliminates repeated Python + PyTorch + OpenCV + NumPy cold-start overhead
while preserving OS-level process/VRAM isolation between cameras and jobs,
explicitly releasing GPU caches between GPU-heavy models.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import inspect
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Sequence

_SYS_ARGV_LOCK = threading.Lock()


def _ensure_headless_matplotlib() -> None:
    """Force non-interactive Agg backend before any plotting module imports."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    mpl = sys.modules.get("matplotlib")
    if mpl is not None:
        try:
            if str(mpl.get_backend()).lower() != "agg":
                mpl.use("Agg", force=True)
        except Exception:  # noqa: BLE001 - best-effort backend pin
            pass


def _close_matplotlib_figures() -> None:
    """Close any open matplotlib figures to avoid cross-step memory buildup."""
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        try:
            pyplot.close("all")
        except Exception:  # noqa: BLE001
            pass


def _release_gpu_memory() -> None:
    """Release Python garbage and any active CUDA allocator cache.

    Never imports ``torch`` when it is not already loaded, keeping pure-CPU
    runs and CPU-only test environments free of torch dependencies.
    """
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best-effort VRAM cleanup
        pass


def _rewrite_device_arg(args: Sequence[str], device_override: str | None) -> list[str]:
    """Rewrite ``--device`` in ``args`` when ``device_override`` is supplied."""
    out = [str(item) for item in args]
    if not device_override:
        return out
    for idx in range(len(out) - 1):
        if out[idx] != "--device":
            continue
        current = out[idx + 1]
        if current in {"cuda", "auto"} or current.startswith("cuda:"):
            out[idx + 1] = device_override
    return out


def _extract_flag_value(args: Sequence[str], flag: str) -> str | None:
    """Return the value immediately following ``flag`` in ``args``, or None."""
    for idx in range(len(args) - 1):
        if args[idx] == flag:
            return str(args[idx + 1])
    return None


def _main_accepts_argv(fn: Callable[..., Any]) -> bool:
    """Return True when ``fn`` can be called as ``fn(argv_list)``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            return True
    return False


def _invoke_interpolate(cli_args: list[str]) -> None:
    from video_analysis.interpolate import (
        InterpolationConfig,
        build_arg_parser,
        interpolate_camera_outputs,
    )

    args = build_arg_parser().parse_args(cli_args)
    cfg = InterpolationConfig(
        camera_dir=args.camera_dir,
        target_fps=args.target_fps,
        max_gap_seconds=args.max_gap_seconds,
        tracks_input=args.tracks_input,
        pose_input=args.pose_input,
        tracks_output=args.tracks_output,
        pose_output=args.pose_output,
        summary_output=args.summary_output,
        fill_confidence=args.fill_confidence,
        min_endpoint_conf=args.min_endpoint_conf,
    )
    interpolate_camera_outputs(cfg)


def _invoke_temporal_smooth(cli_args: list[str]) -> None:
    from video_analysis.temporal_smooth import (
        SmoothingConfig,
        build_arg_parser,
        smooth_camera_outputs,
    )

    args = build_arg_parser().parse_args(cli_args)
    cfg = SmoothingConfig(
        camera_dir=args.camera_dir,
        tau=args.tau,
        conf_threshold=args.conf_threshold,
        conf_gate=args.conf_gate,
        max_infill_gap_s=args.max_infill_gap_s,
        pose_input=args.pose_input,
        tracks_input=args.tracks_input,
        pose_output=args.pose_output,
        tracks_output=args.tracks_output,
        summary_output=args.summary_output,
    )
    smooth_camera_outputs(cfg)


def invoke_module_step(module_name: str, cli_args: Sequence[str]) -> None:
    """Invoke a pipeline CLI module directly inside the current Python process.

    Args:
        module_name: Dotted module name (e.g. ``"video_analysis.pose_metrics"``).
        cli_args: Argument vector excluding ``python -m <module>``.

    Raises:
        RuntimeError: If the module lacks ``main`` or exits with a non-zero code.
    """
    _ensure_headless_matplotlib()
    argv_list = [str(item) for item in cli_args]
    try:
        if module_name == "video_analysis.interpolate":
            _invoke_interpolate(argv_list)
            return
        if module_name == "video_analysis.temporal_smooth":
            _invoke_temporal_smooth(argv_list)
            return

        mod = importlib.import_module(module_name)
        main_fn = getattr(mod, "main", None)
        if not callable(main_fn):
            raise RuntimeError(f"Module {module_name!r} has no callable main()")

        if _main_accepts_argv(main_fn):
            main_fn(argv_list)
        else:
            with _SYS_ARGV_LOCK:
                prev_argv = sys.argv
                sys.argv = [module_name, *argv_list]
                try:
                    main_fn()
                finally:
                    sys.argv = prev_argv
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise RuntimeError(
                f"Module {module_name} exited with status {exc.code}"
            ) from exc
    finally:
        _close_matplotlib_figures()


def parse_python_module_argv(argv: Sequence[str]) -> tuple[str, list[str]] | None:
    """Extract ``(module_name, cli_args)`` from ``[python, '-m', module, ...]``.

    Returns ``None`` when ``argv`` is not a ``-m <module>`` command.
    """
    items = [str(a) for a in argv]
    if len(items) >= 3 and items[1] == "-m" and items[2]:
        return items[2], items[3:]
    return None


def _collect_overlay_clip_failures(
    summary_json_path: str | None,
    camera_id: str | None,
) -> list[dict[str, Any]]:
    """Read per-clip failures written by batched ``visualize_pose_tracks``."""
    if not summary_json_path:
        return []
    path = Path(summary_json_path)
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(payload, dict):
        return []
    failures: list[dict[str, Any]] = []
    for item in payload.get("failed_clips") or []:
        if not isinstance(item, dict):
            continue
        failures.append(
            {
                "step": str(item.get("name") or "overlay video"),
                "camera_id": camera_id,
                "block_name": item.get("block_name"),
                "error": str(item.get("error") or "overlay clip failed"),
            }
        )
    return failures


def _write_result_file(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_manifest(
    manifest: dict[str, Any] | Path | str,
    *,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Execute every Phase-2 step in a camera worker manifest in-process.

    Args:
        manifest: Manifest dict or path to a manifest JSON file. Schema::

            {
                "camera_id": "camera_a",
                "job_dir": "/path/to/job_dir",      # optional; enables run_log
                "device": "cuda:0",                 # optional default override
                "result_file": "/path/to/res.json", # optional summary JSON path
                "steps": [
                    {
                        "name": "filter tracks camera_a",
                        "module": "video_inference.offline_assoc",
                        "args": ["--camera-dir", "..."],
                        "gpu_heavy": false,
                        "optional": false
                    }
                ]
            }

            A step may also specify ``"kind": "batch_overlays"`` with
            ``"camera_dir"`` and ``"clips"`` to invoke
            :func:`video_analysis.visualize_pose_tracks.render_clips_batch`
            directly without a separate clips JSON file.
        device_override: Optional CLI ``--device`` override taking precedence
            over ``manifest["device"]``.

    Returns:
        Summary dictionary with ``ok``, ``camera_id``, ``steps_run``, and
        ``failed_optional_steps``.

    Raises:
        Exception: Re-raises the first failure from any non-optional step after
            recording ``failed_step`` into ``result_file``.
    """
    from portal import run_log

    if isinstance(manifest, (str, Path)):
        manifest_path = Path(manifest)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        payload = dict(manifest)

    camera_id = payload.get("camera_id")
    job_dir_raw = payload.get("job_dir")
    job_dir = Path(job_dir_raw) if job_dir_raw else None
    effective_device = device_override or payload.get("device")
    result_file_raw = payload.get("result_file")
    result_file = Path(result_file_raw) if result_file_raw else None
    raw_steps = payload.get("steps") or []

    steps_run: list[str] = []
    failed_optional_steps: list[dict[str, Any]] = []

    for raw_step in raw_steps:
        step = dict(raw_step)
        step_name = str(step.get("name") or step.get("module") or "worker step")
        step_cam = step.get("camera_id", camera_id)
        gpu_heavy = bool(step.get("gpu_heavy", False))
        optional = bool(step.get("optional", False))
        kind = str(step.get("kind") or "module")

        started = run_log.now()
        step_ok = False
        try:
            if kind == "batch_overlays":
                from video_analysis.visualize_pose_tracks import render_clips_batch

                print(f"\n\n== {step_name} ==\n[batch_overlays]", flush=True)
                summary = render_clips_batch(
                    camera_dir=step["camera_dir"],
                    clips=step.get("clips") or [],
                    pose_csv=str(step.get("pose_csv") or "pose_3d_smooth.csv"),
                    tracks_csv=str(step.get("tracks_csv") or "tracks_2d_smooth.csv"),
                    frames_dir=str(step.get("frames_dir") or "frames"),
                    output_fps=step.get("output_fps"),
                    keypoint_conf_thresh=step.get("keypoint_conf_thresh"),
                    visibility_mode=str(step.get("visibility_mode") or "clean"),
                    draw_bbox=bool(step.get("draw_bbox", True)),
                    continue_on_error=True,
                )
                summary_json = step.get("summary_json")
                if summary_json:
                    Path(summary_json).write_text(
                        json.dumps(summary, indent=2), encoding="utf-8"
                    )
                for item in summary.get("failed_clips") or []:
                    failed_optional_steps.append(
                        {
                            "step": str(item.get("name") or step_name),
                            "camera_id": step_cam,
                            "block_name": item.get("block_name"),
                            "error": str(item.get("error") or "overlay clip failed"),
                        }
                    )
                step_ok = True
                steps_run.append(step_name)
            else:
                module_name = str(step["module"])
                cli_args = _rewrite_device_arg(step.get("args") or [], effective_device)
                print(
                    f"\n\n== {step_name} ==\n{module_name} {' '.join(cli_args)}",
                    flush=True,
                )
                invoke_module_step(module_name, cli_args)
                step_ok = True
                steps_run.append(step_name)
                if module_name == "video_analysis.visualize_pose_tracks":
                    failed_optional_steps.extend(
                        _collect_overlay_clip_failures(
                            _extract_flag_value(cli_args, "--summary-json"),
                            step_cam,
                        )
                    )
        except Exception as exc:  # noqa: BLE001 - handle optional vs required cleanly
            if optional:
                if (
                    kind == "module"
                    and str(step.get("module"))
                    == "video_analysis.visualize_pose_tracks"
                ):
                    cli_args = _rewrite_device_arg(
                        step.get("args") or [], effective_device
                    )
                    clip_failures = _collect_overlay_clip_failures(
                        _extract_flag_value(cli_args, "--summary-json"),
                        step_cam,
                    )
                    if clip_failures:
                        failed_optional_steps.extend(clip_failures)
                    else:
                        failed_optional_steps.append(
                            {
                                "step": step_name,
                                "camera_id": step_cam,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                else:
                    failed_optional_steps.append(
                        {
                            "step": step_name,
                            "camera_id": step_cam,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                print(
                    f"[phase2_worker] optional step {step_name!r} failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            else:
                if getattr(exc, "portal_step_name", None) is None:
                    try:
                        exc.portal_step_name = step_name  # type: ignore[attr-defined]
                    except AttributeError:
                        pass
                _write_result_file(
                    result_file,
                    {
                        "ok": False,
                        "camera_id": camera_id,
                        "failed_step": step_name,
                        "error": f"{type(exc).__name__}: {exc}",
                        "steps_run": steps_run,
                        "failed_optional_steps": failed_optional_steps,
                    },
                )
                raise
        finally:
            if job_dir is not None:
                run_log.record_step(
                    job_dir, step_name, step_cam, started, run_log.now(), step_ok
                )
            if gpu_heavy:
                _release_gpu_memory()

    result = {
        "ok": True,
        "camera_id": camera_id,
        "steps_run": steps_run,
        "failed_optional_steps": failed_optional_steps,
    }
    _write_result_file(result_file, result)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for ``python -m portal.phase2_worker``."""
    parser = argparse.ArgumentParser(
        prog="portal-phase2-worker",
        description="Run all Phase-2 steps for one camera inside a single process.",
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to the per-camera Phase-2 manifest JSON.",
    )
    parser.add_argument(
        "--device",
        default=None,
        type=str,
        help="Optional compute device override (e.g. cuda:0, cuda:1, cpu).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``python -m portal.phase2_worker``."""
    args = build_arg_parser().parse_args(argv)
    run_manifest(args.manifest, device_override=args.device)


if __name__ == "__main__":
    main()
