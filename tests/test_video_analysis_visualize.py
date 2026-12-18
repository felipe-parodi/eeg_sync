"""Tests for 2D pose-track overlays and 3D skeleton visualization."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from tests.factories import COCO17_KPS, make_camera_dir, make_pose_df, make_tracks_df
from video_analysis import visualize_pose_3d as v3d
from video_analysis import visualize_pose_tracks as v2d
from video_analysis.visualize_pose_3d import Visualize3DConfig
from video_analysis.visualize_pose_tracks import VisualizationConfig


def _write_p3d(path: Path, n: int = 5, n_tracks: int = 2) -> pd.DataFrame:
    df = make_pose_df(n_frames=n, fps=30.0, keypoints=COCO17_KPS, noise_std=2.0)
    if n_tracks == 1:
        df = df[df["track_id"] == 0].reset_index(drop=True)
    df["z_m"] = np.linspace(-0.5, 0.5, len(df))
    df.to_csv(path, index=False)
    return df


def _write_kp_csv(path: Path, rows: list[tuple[str, float, float]]) -> None:
    cols = (
        "frame_idx timestamp_s track_id track_label keypoint_name "
        "x_m y_m z_m keypoint_confidence"
    ).split()
    data = [(0, 0.0, 0, "parent", kp, x, y, 0.0, 0.9) for kp, x, y in rows]
    pd.DataFrame(data, columns=cols).to_csv(path, index=False)


# --- 3D pose visualization ---


def test_pose_3d_helpers_loading_and_axis_limits(tmp_path: Path) -> None:
    assert v3d._bgr_to_rgb_normalized((255, 0, 0)) == pytest.approx((0.0, 0.0, 1.0))
    assert v3d._bgr_to_rgb_normalized((0, 128, 255)) == pytest.approx(
        (1.0, 128 / 255.0, 0.0)
    )
    assert (
        v3d._keypoint_name_to_index("kp_000"),
        v3d._keypoint_name_to_index("kp_016"),
    ) == (0, 16)
    with pytest.raises(ValueError):
        v3d._keypoint_name_to_index("unknown_keypoint")
    with pytest.raises(FileNotFoundError):
        v3d.load_pose_data(str(tmp_path / "nonexistent.csv"))

    p = tmp_path / "pose_3d.csv"
    _write_p3d(p, n=5, n_tracks=1)
    sl = v3d.load_pose_data(str(p), start_frame=2, max_frames=2)
    assert sorted(sl["frame_idx"].unique()) == [2, 3]
    full = v3d.load_pose_data(str(p))
    lim = v3d.compute_axis_limits(full)
    assert {"x", "y", "z"} <= set(lim)
    assert lim["x"][0] <= full["x_m"].min() and lim["x"][1] >= full["x_m"].max()


@pytest.mark.parametrize(
    "n,nt,kw,exp,check_png",
    [
        (3, 2, {}, 3, True),
        (10, 1, {"snapshot_interval": 5}, 2, True),
        (10, 1, {"start_frame": 7, "max_frames": 2}, 2, False),
    ],
)
def test_render_pose_3d_snapshots_and_slicing(
    tmp_path: Path, n: int, nt: int, kw: dict[str, int], exp: int, check_png: bool
) -> None:
    p = tmp_path / "pose_3d.csv"
    _write_p3d(p, n=n, n_tracks=nt)
    out = tmp_path / "viz"
    s = v3d.render_pose_3d(
        Visualize3DConfig(pose_csv=str(p), output_dir=str(out), **kw)
    )
    assert s["rendered_frames"] == exp
    if check_png:
        assert len(list(out.glob("*.png"))) == exp


def test_render_pose_3d_video_zero_azim_and_conf_limits(tmp_path: Path) -> None:
    p = tmp_path / "pose_3d.csv"
    df = _write_p3d(p, n=3, n_tracks=1)
    vp = tmp_path / "test_3d.mp4"
    cfg = Visualize3DConfig(
        pose_csv=str(p),
        output_dir=str(tmp_path / "viz"),
        output_video=str(vp),
        output_fps=10.0,
    )
    s = v3d.render_pose_3d(cfg)
    assert vp.exists() and vp.stat().st_size > 0 and s["output_video"] == str(vp)

    df.loc[0, ["x_m", "keypoint_confidence"]] = [99999.0, 0.01]
    lim = v3d.compute_axis_limits(df, conf_thresh=0.2)
    assert lim["x"][1] < 1000.0
    cfg0 = Visualize3DConfig(pose_csv=str(p), output_dir=str(tmp_path), azim=-60.0)
    fig = v3d._render_frame_3d(
        df[df["frame_idx"] == 0], 0, lim, cfg0, azim_override=0.0
    )
    assert fig.axes[0].azim == 0.0
    plt.close(fig)


# --- 2D pose-track overlay visualization ---


def test_render_pose_track_video_json_mode_and_draw_person(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    cam = make_camera_dir(
        tmp_path, "camera_a", n_frames=2, image_size=(160, 120), with_jpegs=True
    )
    inter = cam / "intermediate"
    inter.mkdir()
    specs = [
        (0, "parent", [20, 20, 90, 100], 0.9, [[30, 30, 0, 0.9], [40, 40, 0, 0.9]]),
        (1, "child", [40, 25, 110, 105], 0.8, [[50, 30, 0, 0.8], [60, 45, 0, 0.8]]),
    ]
    frames = [
        {
            "frame_idx": i,
            "image_name": f"frame_{i + 1:06d}.jpg",
            "persons": [
                {
                    "track_id": i,
                    "track_label": lbl,
                    "bbox_xyxy": b,
                    "confidence": c,
                    "keypoints_3d": k,
                }
            ],
        }
        for i, lbl, b, c, k in specs
    ]
    (inter / "inference_raw.json").write_text(json.dumps({"frames": frames}), "utf-8")
    ov = cam / "pose_tracks_preview.mp4"
    cfg = VisualizationConfig(camera_dir=str(cam), output_video=str(ov), output_fps=5.0)
    s = v2d.render_pose_track_video(cfg)
    assert s["rendered_frames"] == 2 and ov.exists() and ov.stat().st_size > 0

    assert (
        VisualizationConfig(camera_dir="x", output_video="y").keypoint_conf_thresh
        == 0.0
    )

    def _px(conf: float, filled: bool) -> int:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        p = {
            "track_id": 0,
            "track_label": "parent",
            "keypoints_3d": [[50, 50, 0, conf, filled]],
        }
        v2d._draw_person(img, p, 0.0, False)
        return int(img[50, 50].sum())

    assert _px(0.9, False) > 0 and _px(0.9, True) == 0 and _px(0.0, False) > 0


def test_visualize_pose_tracks_h264_and_mp4v_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cv2")
    # Odd dims (161x101) test H.264 pad filter; missing kp_001..kp_004 + NaN must not crash.
    cdir = make_camera_dir(
        tmp_path,
        "camera_a",
        n_frames=4,
        fps=5.0,
        image_size=(161, 101),
        with_jpegs=True,
        with_extraction_info=True,
    )
    tdf = make_tracks_df(
        n_frames=1, fps=5.0, tracks=[{"track_id": 0, "bbox": (10.0, 10.0, 50.0, 80.0)}]
    )
    tdf.rename(columns={"bbox_confidence": "track_confidence"}).to_csv(
        cdir / "tracks.csv", index=False
    )
    _write_kp_csv(
        cdir / "pose.csv", [("kp_005", 20.0, 30.0), ("kp_006", float("nan"), 30.0)]
    )

    out_h = cdir / "clip_h264.mp4"
    cfg_h = VisualizationConfig(
        str(cdir), str(out_h), pose_csv="pose.csv", tracks_csv="tracks.csv"
    )
    s = v2d.render_pose_track_video(cfg_h)
    assert s["output_fps"] == 5.0 and s["rendered_frames"] == 4
    if shutil.which("ffmpeg"):
        assert s["codec"] == "libx264" and b"avc1" in out_h.read_bytes()

    monkeypatch.setattr(shutil, "which", lambda _n: None)
    out_m = cdir / "clip_mp4v.mp4"
    cfg_m = VisualizationConfig(
        str(cdir), str(out_m), pose_csv="pose.csv", tracks_csv="tracks.csv"
    )
    sfb = v2d.render_pose_track_video(cfg_m)
    assert sfb["codec"] == "mp4v" and out_m.stat().st_size > 0


def test_csv_loader_tight_tolerance_fixed_coco17_and_multi_window(
    tmp_path: Path,
) -> None:
    pytest.importorskip("cv2")
    cdir = make_camera_dir(
        tmp_path, "camera_a", n_frames=6, fps=5.0, image_size=(100, 80), with_jpegs=True
    )
    tdf = make_tracks_df(
        timestamps=[0.0, 1.0],
        frame_indices=[0, 5],
        tracks=[{"track_id": 0, "bbox": (10.0, 10.0, 40.0, 60.0)}],
    )
    tdf.rename(columns={"bbox_confidence": "track_confidence"}).to_csv(
        cdir / "tracks.csv", index=False
    )
    _write_kp_csv(cdir / "pose.csv", [("kp_005", 25.0, 30.0)])

    frames = v2d._load_frames_from_csv(
        cdir / "pose.csv", cdir / "tracks.csv", cdir / "frames"
    )
    assert len(frames[0]["persons"]) == 1
    assert len(frames[1]["persons"]) == 0 and len(frames[2]["persons"]) == 0
    kps = frames[0]["persons"][0]["keypoints_3d"]
    assert len(kps) == 17 and kps[5][:2] == [25.0, 30.0] and kps[0] is None

    cfg = VisualizationConfig(
        str(cdir), str(cdir / "a.mp4"), pose_csv="pose.csv", tracks_csv="tracks.csv"
    )
    wins = [
        (str(cdir / "w1.mp4"), "0:00", "0:00.4", "blk1"),
        (str(cdir / "w2.mp4"), "0:00.6", "0:01.0", "blk2"),
    ]
    summaries = v2d.render_pose_track_videos(cfg, wins)
    assert [s["rendered_frames"] for s in summaries] == [3, 3]
    assert (cdir / "w1.mp4").exists() and (cdir / "w2.mp4").exists()
