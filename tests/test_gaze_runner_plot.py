"""Tests for gaze runners (PaGE & Gaze-LLE) and the gaze synchrony dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from gaze_analysis import gazelle_runner, page_runner  # noqa: E402
from gaze_analysis.config import SessionBlock  # noqa: E402
from gaze_analysis.gaze_schema import GAZE_HEATMAP_COLUMNS  # noqa: E402
from gaze_analysis.page_runner import (  # noqa: E402
    HEAD_SIZE,
    SCENE_SIZE,
    build_arg_parser,
    heatmap_peak,
    pixel_head_box,
    prepare_frame,
)
from gaze_analysis.plotting import plot_dashboard  # noqa: E402
from tests.factories import make_camera_dir, make_tracks_df  # noqa: E402

# ---- PaGE & Gaze-LLE Runners ----


def test_pixel_head_box_clips_renormalizes_and_rejects_empty() -> None:
    pixel, norm = pixel_head_box((0.25, 0.5, 0.5, 1.2), width=960, height=540)
    assert pixel == (240, 270, 480, 540) and norm == pytest.approx(
        (0.25, 0.5, 0.5, 1.0)
    )
    assert pixel_head_box((1.2, 0.1, 1.5, 0.2), width=960, height=540) is None
    assert pixel_head_box((0.3, 0.3, 0.3, 0.4), width=960, height=540) is None


@pytest.mark.parametrize(
    "cells, exp_x, exp_y, exp_val",
    [
        ([(10, 63, 0.9)], 1.0, 10 / 63, 0.9),
        (
            [(20, 30, 0.8), (20, 31, 0.4)],
            (30 * 0.8 + 31 * 0.4) / 1.2 / 63.0,
            20 / 63,
            0.8,
        ),
    ],
)
def test_heatmap_peak_convention_and_subpixel_refinement(
    cells: list[tuple[int, int, float]], exp_x: float, exp_y: float, exp_val: float
) -> None:
    hm = np.zeros((64, 64), dtype=np.float32)
    for r, c, v in cells:
        hm[r, c] = v
    x, y, val = heatmap_peak(hm)
    assert (
        x == pytest.approx(exp_x, abs=1e-5)
        and y == pytest.approx(exp_y)
        and val == pytest.approx(exp_val)
    )


def test_prepare_frame_builds_scene_and_head_tensors(tmp_path: Path) -> None:
    rgb = np.zeros((540, 960, 3), dtype=np.uint8)
    rgb[:, 480:] = 255
    path = tmp_path / "frame_000001.jpg"
    Image.fromarray(rgb).save(path)

    scene, heads, boxes = prepare_frame(
        path, [(0.6, 0.1, 0.7, 0.3), (2.0, 0.1, 2.5, 0.3)]
    )
    assert scene.shape == (3, *SCENE_SIZE)
    assert [h.shape for h in heads] == [(3, *HEAD_SIZE)] * 2
    assert boxes[0] == pytest.approx((576 / 960, 54 / 540, 672 / 960, 162 / 540))
    assert boxes[1] is None and heads[0].mean() > 1.5


def test_runner_cli_defaults_shared_schema_and_childplay_models() -> None:
    args = build_arg_parser().parse_args(
        ["--camera-dir", "x", "--session-config", "y.json"]
    )
    assert (
        args.model_name,
        args.output_csv,
        args.output_npz,
        args.output_dir,
        args.batch_size,
    ) == (
        "page-vitb",
        "gaze_heatmap.csv",
        "gaze_heatmaps.npz",
        None,
        32,
    )
    assert GAZE_HEATMAP_COLUMNS[:3] == ["frame_idx", "timestamp_s", "track_id"]

    gp = gazelle_runner.build_arg_parser()
    for m in (
        "gazelle_dinov2_vitb14_inout_childplay",
        "gazelle_dinov2_vitl14_inout_childplay",
    ):
        assert (
            gp.parse_args(
                ["--camera-dir", "x", "--session-config", "y.json", "--model-name", m]
            ).model_name
            == m
        )


def test_page_mps_half_disabled_missing_inout_and_float16_npz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cam_dir = make_camera_dir(
        tmp_path, n_frames=1, image_size=(160, 120), with_jpegs=True
    )
    cfg_path = cam_dir / "session_config.json"
    cfg = {
        "session_id": "S1",
        "image_width": 160,
        "image_height": 120,
        "frame_rate": 5.0,
        "camera_mappings": [
            {"camera_id": "camera_a", "parent_track_id": 0, "child_track_id": 1}
        ],
        "session_blocks": [],
    }
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    pd.DataFrame(
        [
            (0, 0.0, 0, "kp_000", 80.0, 40.0, 0.9),
            (0, 0.0, 0, "kp_001", 75.0, 35.0, 0.9),
        ],
        columns=[
            "frame_idx",
            "timestamp_s",
            "track_id",
            "keypoint_name",
            "x_m",
            "y_m",
            "keypoint_confidence",
        ],
    ).to_csv(cam_dir / "pose_3d.csv", index=False)
    make_tracks_df(
        n_frames=1, tracks=[{"track_id": 0, "bbox": (50, 20, 110, 110)}]
    ).to_csv(cam_dir / "tracks_2d.csv", index=False)

    class _DummyModel:
        def __call__(self, inputs: object) -> dict[str, object]:
            hm = torch.zeros((1, 64, 64), dtype=torch.float32)
            hm[0, 16, 32] = 0.95
            return {"heatmap": [hm], "inout": None}

    monkeypatch.setattr(page_runner, "resolve_device", lambda _: "cpu")
    monkeypatch.setattr(page_runner, "load_page_model", lambda *_: _DummyModel())
    summary = page_runner.run_page_inference(
        page_runner.PageConfig(
            camera_dir=str(cam_dir),
            session_config_path=str(cfg_path),
            device="mps",
            half=True,
        )
    )
    assert summary["half"] is False
    assert pd.read_csv(cam_dir / "gaze_heatmap.csv")["inout_score"].iloc[
        0
    ] == pytest.approx(1.0)
    assert np.load(cam_dir / "gaze_heatmaps.npz")["heatmaps"].dtype == np.float16


def test_gazelle_missing_frame_index_raises(tmp_path: Path) -> None:
    cfg = tmp_path / "session_config.json"
    cfg.write_text(
        json.dumps(
            {
                "session_id": "S1",
                "camera_mappings": [
                    {"camera_id": "camera_a", "parent_track_id": 0, "child_track_id": 1}
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="frame_index.csv"):
        gazelle_runner.run_gazelle_inference(
            gazelle_runner.GazelleConfig(
                camera_dir=str(tmp_path), session_config_path=str(cfg)
            )
        )


# ---- Synchrony Plotting Dashboard ----


def _dashboard_inputs() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    list[SessionBlock],
]:
    t = np.arange(0.0, 100.0, 0.2)
    frames = range(len(t))
    prox = pd.DataFrame(
        {"frame_idx": frames, "timestamp_s": t, "torso_distance_px": 50.0}
    )
    gaze = pd.DataFrame(
        {"frame_idx": frames, "timestamp_s": t, "gaze_category": "independent"}
    )
    conv = pd.DataFrame(columns=["frame_idx", "timestamp_s", "gaze_convergence_score"])
    xcorr = pd.DataFrame(
        [(0.0, 5.0, 0.5, 0.0)],
        columns=["window_start_s", "window_end_s", "peak_xcorr", "peak_lag_s"],
    )
    sync = pd.DataFrame(
        [(0.0, 20.0, 0.2, "grocery"), (10.0, 30.0, 0.4, "grocery")],
        columns=["window_start_s", "window_end_s", "sync_r", "block"],
    )
    return (
        prox,
        xcorr,
        gaze,
        conv,
        sync,
        [SessionBlock("grocery", 0.0, 100.0, "#4CAF50")],
    )


@pytest.mark.parametrize(
    "mode, want_title, forbid_titles",
    [
        ("sync", "Movement synchrony", ("Cross-Correlation", "Peak Lag")),
        ("none", "Cross-Correlation", ()),
        ("empty", "Movement synchrony", ("Cross-Correlation",)),
    ],
)
def test_dashboard_sync_panel_selection(
    mode: str, want_title: str, forbid_titles: tuple[str, ...]
) -> None:
    prox, xcorr, gaze, conv, sync, blocks = _dashboard_inputs()
    kw: dict[str, object] = (
        {"sync_df": sync, "sync_chance": {"grocery": 0.05}}
        if mode == "sync"
        else ({"sync_df": sync.iloc[0:0]} if mode == "empty" else {})
    )
    titles = [
        ax.get_title()
        for ax in plot_dashboard(prox, xcorr, gaze, conv, blocks, **kw).axes
    ]
    assert any(want_title in t for t in titles)
    assert all(not any(b in t for t in titles) for b in forbid_titles)


def test_dashboard_empty_blocks_short_clip_and_heatmap_overlap_label() -> None:
    prox, xcorr, gaze, _, sync, _ = _dashboard_inputs()
    conv = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2],
            "timestamp_s": [0.0, 0.2, 0.4],
            "gaze_convergence_score": [0.2, 0.5, 0.8],
        }
    )
    fig = plot_dashboard(
        prox, xcorr, gaze.iloc[:10].copy(), conv, blocks=[], sync_df=sync
    )
    ylabels = [ax.get_ylabel() for ax in fig.axes]
    assert "Heatmap Overlap" in ylabels and "Cosine Similarity" not in ylabels
    cat_ax = fig.axes[-2]
    assert "mutual gaze" in [t.get_text() for t in cat_ax.get_legend().get_texts()]
    assert len(cat_ax.collections) > 0
