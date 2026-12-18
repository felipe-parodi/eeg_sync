"""Tests for top-down keypoint refinement (video_inference.topdown_refine)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from video_inference.topdown_refine import fuse_person_keypoints, refine_pose_table

_POSE_COLS = (
    "frame_idx timestamp_s track_id track_label keypoint_name "
    "x_m y_m z_m keypoint_confidence"
).split()


def _skel(x: float, y: float = 100, h: float = 200, conf: float = 0.9) -> np.ndarray:
    k = np.zeros((17, 3))
    k[:, 0] = x + np.linspace(0, h / 2, 17)
    k[:, 1] = y + np.linspace(0, h, 17)
    k[:, 2] = conf
    return k


def _inputs(counts: tuple[int, int], ts: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    tracks = pd.DataFrame(
        {
            "frame_idx": [0, 0],
            "timestamp_s": [ts, ts],
            "track_id": [0, 1],
            "track_label": ["parent", "child"],
            "bbox_x1": [100.0, 400.0],
            "bbox_y1": [100.0, 100.0],
            "bbox_x2": [200.0, 500.0],
            "bbox_y2": [300.0, 300.0],
            "track_confidence": [0.9, 0.9],
        }
    )
    rows = []
    for (tid, x), n in zip(((0, 100.0), (1, 400.0)), counts):
        k, lbl = _skel(x), ("parent" if tid == 0 else "child")
        for i in range(n):
            rows.append(
                [0, ts, tid, lbl, f"kp_{i:03d}", k[i, 0], k[i, 1], 0.0, k[i, 2]]
            )
    return tracks, pd.DataFrame(rows, columns=_POSE_COLS)


@pytest.mark.parametrize("case", ["same", "other", "unsure", "recover"])
def test_fuse_person_keypoints_cases(case: str) -> None:
    st = _skel(100)
    if case == "other":
        fused, used = fuse_person_keypoints(st, _skel(400), box_height=200)
        assert not used
        np.testing.assert_allclose(fused, st)
        return
    ref = st.copy()
    if case == "same":
        ref[:, :2] += 2.0
        fused, used = fuse_person_keypoints(st, ref, box_height=200)
        assert used
        np.testing.assert_allclose(fused[:, :2], ref[:, :2])
        np.testing.assert_allclose(fused[:, 2], st[:, 2])
    elif case == "unsure":
        ref[:, :2] += 2.0
        ref[3, 2] = 0.1
        fused, used = fuse_person_keypoints(st, ref, box_height=200)
        assert used
        np.testing.assert_allclose(fused[3], st[3])
        np.testing.assert_allclose(fused[4, :2], ref[4, :2])
    else:
        st[0, 2], ref[0, 2] = 0.05, 0.85
        ref[:, :2] += 1.5
        fused, used = fuse_person_keypoints(st, ref, box_height=100, box_width=300)
        assert used and fused[0, 2] == 0.85 and fused[1, 2] == 0.9


def test_refine_pose_table_full_and_partial_blocks() -> None:
    def shift(dx: float):
        return lambda batch: [[_skel(b[0] + dx) for b in boxes] for _, boxes in batch]

    tr, pose = _inputs((17, 17), 1.0)
    ref, summ = refine_pose_table(tr, pose, shift(1.0))
    assert summ["persons_refined"] == 2 and list(ref.columns) == list(pose.columns)
    x0 = ref[ref.track_id == 0].sort_values("keypoint_name")["x_m"].to_numpy()
    np.testing.assert_allclose(x0, _skel(101)[:, 0])

    tr_p, pose_p = _inputs((10, 17), 0.0)
    ref_p, summ_p = refine_pose_table(tr_p, pose_p, shift(2.0))
    assert summ_p["persons"] == 1 and summ_p["persons_refined"] == 1
    for tid, exp in ((0, _skel(100)[:10, 0]), (1, _skel(402)[:, 0])):
        got = (
            ref_p[ref_p.track_id == tid].sort_values("keypoint_name")["x_m"].to_numpy()
        )
        np.testing.assert_allclose(got, exp)


def test_fast_heatmap_decode_crop_and_guards() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.models.vitpose.image_processing_vitpose import (
        VitPoseImageProcessor,
        box_to_center_and_scale,
    )

    from video_inference.topdown_refine import (
        crop_people,
        decode_heatmaps,
        normalize_crops,
    )

    rng = np.random.default_rng(0)
    n, k, h, w = 3, 17, 64, 48
    yy, xx = np.mgrid[0:h, 0:w]
    heat = np.zeros((n, k, h, w), np.float32)
    for i in range(n):
        for j in range(k):
            cy, cx = rng.uniform(3, h - 4), rng.uniform(3, w - 4)
            heat[i, j] = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0) * rng.uniform(
                0.3, 1.0
            )
    xywh = np.array([[10, 20, 80, 200], [300, 50, 120, 150], [5, 5, 40, 60]], float)
    cs = [box_to_center_and_scale(b, image_width=192, image_height=256) for b in xywh]
    centers, scales = zip(*cs)
    ref_xy, ref_sc = VitPoseImageProcessor().keypoints_from_heatmaps(
        heat.copy(), np.asarray(centers), np.asarray(scales), kernel=11
    )
    xyxy = xywh.copy()
    xyxy[:, 2:] += xyxy[:, :2]
    fast = decode_heatmaps(torch.from_numpy(heat), xyxy)
    np.testing.assert_allclose(fast[..., :2], ref_xy, atol=1e-2)
    np.testing.assert_allclose(fast[..., 2], ref_sc[..., 0], atol=1e-5)

    raw = np.random.default_rng(1).integers(0, 255, (540, 960, 3), dtype=np.uint8)
    img = np.ascontiguousarray(
        np.repeat(np.repeat(raw[::8, ::8], 8, 0), 8, 1)[:540, :960]
    )
    c_xyxy = np.array([[100.0, 50.0, 220.0, 400.0], [600.0, 300.0, 700.0, 520.0]])
    c_xywh = c_xyxy.copy()
    c_xywh[:, 2:] -= c_xywh[:, :2]
    ref = VitPoseImageProcessor()(img, boxes=[c_xywh.tolist()], return_tensors="pt")
    fc = normalize_crops(
        torch.from_numpy(crop_people(img, c_xyxy)), "cpu", torch.float32
    )
    assert fc.shape == ref["pixel_values"].shape
    assert float((fc - ref["pixel_values"]).abs().mean()) < 0.02

    flat = decode_heatmaps(
        torch.zeros((1, 17, 64, 48)), np.array([[10.0, 20.0, 110.0, 220.0]])
    )
    assert np.isfinite(flat).all()
    z = crop_people(
        np.zeros((100, 100, 3), np.uint8), np.array([[10.0, 10.0, 10.0, 10.0]])
    )
    assert z.shape == (1, 256, 192, 3)
