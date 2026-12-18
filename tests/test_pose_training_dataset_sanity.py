"""Tests for dataset filtering/YOLO export and geometric keypoint sanity cleaning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from pose_training import coco
from pose_training import dataset as ds
from pose_training import pose_sanity as ps
from tests.factories import make_person_record


def _write_blank(path: Path) -> None:
    cv2.imwrite(str(path), np.zeros((200, 100, 3), dtype=np.uint8))


def _ds_person(bconf: float, kconf: float) -> dict[str, Any]:
    kpts = [[15.0 + i, 25.0 + i, kconf] for i in range(17)]
    return make_person_record([10.0, 20.0, 30.0, 60.0], bconf, kpts=kpts)


def _ds_frame(
    persons: list[dict[str, Any]], split: str = "train", path: str = "f.jpg"
) -> dict[str, Any]:
    return dict(
        frame_path=path,
        participant="P001",
        angle="SHORT",
        split=split,
        source_video="P001_FULL_SHORT_compressed.mp4",
        source_timestamp_s=1.0,
        width=100,
        height=200,
        persons=persons,
    )


@pytest.mark.parametrize(
    ("person", "cfg"),
    [
        (_ds_person(0.4, 0.9), ds.FilterConfig(instance_conf_thresh=0.5)),
        (_ds_person(0.9, 0.2), ds.FilterConfig(0.5, 0.5)),
        (_ds_person(0.9, 0.9), ds.FilterConfig(min_box_px=50)),
        (
            make_person_record([10, 0, 40, 200], 0.9, kpts=[[25.0, 100.0, 0.9]] * 17),
            ds.FilterConfig(instance_conf_thresh=0.5, max_aspect_ratio=4.0),
        ),
    ],
)
def test_filter_drops_invalid_instances(
    person: dict[str, Any], cfg: ds.FilterConfig
) -> None:
    assert ds.filter_frame(_ds_frame([person]), cfg)["persons"] == []


def test_filter_visibility_rules_and_yolo_lines() -> None:
    c = ds.FilterConfig(
        instance_conf_thresh=0.5, kpt_conf_thresh=0.3, min_visible_kpts=4
    )
    kept = ds.filter_frame(_ds_frame([_ds_person(0.9, 0.9)]), c)
    assert len(kept["persons"]) == 1
    assert all(kp[2] == 2 for kp in kept["persons"][0]["keypoints"])

    p_box = make_person_record(
        [10, 20, 30, 60], 0.9, kpts=[[500.0, 500.0, 0.9]] + [[20.0, 40.0, 0.9]] * 16
    )
    c1 = ds.FilterConfig(0.5, 0.3, min_visible_kpts=1)
    k_box = ds.filter_frame(_ds_frame([p_box]), c1)["persons"][0]["keypoints"]
    assert k_box[0][2] == 0 and k_box[1][2] == 2

    dcfg = ds.FilterConfig()
    assert dcfg.min_visible_kpts == 5
    ck = [[20.0, 30.0 + i * 5, 0.9] for i in range(5)] + [[20.0, 60.0, 0.1]] * 12
    child = make_person_record([10, 20, 40, 80], 0.8, kpts=ck)
    f_ch = ds.filter_frame(_ds_frame([child]), dcfg)["persons"][0]["keypoints"]
    vis = [kp[2] for kp in f_ch]
    assert vis.count(2.0) == 5 and vis.count(0.0) == 12

    oob_k = [[-5.0, 10.0, 0.95], [105.0, 50.0, 0.95]] + [[25.0, 50.0, 0.9]] * 15
    p_oob = make_person_record([0, 0, 50, 100], 0.9, kpts=oob_k)
    f_oob = ds.filter_frame(_ds_frame([p_oob]), ds.FilterConfig(min_visible_kpts=1))
    k_oob = f_oob["persons"][0]["keypoints"]
    assert k_oob[0][2] == 0.0 and k_oob[1][2] == 0.0 and k_oob[2][2] == 2.0

    filt = ds.filter_frame(_ds_frame([_ds_person(0.9, 0.9)]), dcfg)
    parts = ds.to_yolo_label_lines(filt)[0].split()
    assert parts[0] == "0" and len(parts) == 5 + 17 * 3
    assert all(abs(float(v) - 0.2) < 1e-6 for v in parts[1:5])


def test_export_dataset_layout_confirmed_drop_and_stale_cleanup(tmp_path: Path) -> None:
    frames = []
    for sp in ("train", "val"):
        img = tmp_path / f"{sp}.jpg"
        _write_blank(img)
        frames.append(_ds_frame([_ds_person(0.9, 0.9)], sp, str(img)))
    out = tmp_path / "yolo"
    s = ds.export_dataset({"frames": frames}, out, ds.FilterConfig())
    spec = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert spec["kpt_shape"] == [17, 3] and spec["flip_idx"] == coco.FLIP_IDX
    assert list((out / "labels" / "train").glob("*.txt"))
    assert s["train"]["frames"] == 1 and s["val"]["frames"] == 1

    keep, poison = tmp_path / "keep.jpg", tmp_path / "poison.jpg"
    _write_blank(keep)
    _write_blank(poison)
    good_p = {**_ds_person(0.9, 0.9), "n_teachers": 3}
    bad_p = {**_ds_person(0.3, 0.9), "n_teachers": 3}
    out2 = tmp_path / "yolo2"
    (out2 / "images" / "train").mkdir(parents=True)
    (out2 / "labels" / "train").mkdir(parents=True)
    stale = [
        out2 / "images" / "train" / "stale.jpg",
        out2 / "labels" / "train" / "stale.txt",
        out2 / "labels" / "train.cache",
    ]
    for f in stale:
        f.write_text("stale", encoding="utf-8")

    payload = {
        "frames": [
            _ds_frame([good_p], "train", str(keep)),
            _ds_frame([good_p, bad_p], "train", str(poison)),
        ]
    }
    s2 = ds.export_dataset(payload, out2, ds.FilterConfig())
    assert s2["train"]["frames"] == 1 and all(not f.exists() for f in stale)
    assert (out2 / "images" / "train" / "keep.jpg").exists()
    assert not (out2 / "images" / "train" / "poison.jpg").exists()


def _skpts(dx: float = 0.0, **ov: list[float]) -> list[list[float]]:
    pts = [[100.0 + dx, 80.0, 0.9]] + [[0.0, 0.0, 0.0]] * 16
    pts[5], pts[6] = [90.0 + dx, 100.0, 0.9], [110.0 + dx, 100.0, 0.9]
    pts[11], pts[12] = [92.0 + dx, 160.0, 0.9], [108.0 + dx, 160.0, 0.9]
    for k, v in ov.items():
        pts[int(k[1:])] = v
    return pts


def _sp(
    kpts: list[list[float]],
    box: tuple[float, float, float, float] = (80.0, 70.0, 120.0, 170.0),
    conf: float = 0.9,
) -> dict[str, Any]:
    return make_person_record(box, conf, kpts=kpts)


def test_body_scale_offbody_offimage_and_asymmetric_limbs() -> None:
    cfg = ps.CleanConfig()
    scale, center = ps.body_scale_and_center(_skpts(), 0.3)
    assert scale is not None and scale > 0 and abs(center[0] - 100.0) < 5.0

    off = ps.demote_offbody_keypoints(_sp(_skpts(k0=[400.0, 90.0, 0.9])), cfg)
    assert off["keypoints"][0][2] == 0.0 and off["keypoints"][5][2] == 0.9
    ok = ps.demote_offbody_keypoints(_sp(_skpts()), cfg)
    assert ok["keypoints"][0][2] == 0.9
    p_ank = _sp(_skpts(k15=[95.0, 300.0, 0.9]), box=(80.0, 70.0, 120.0, 320.0))
    assert ps.demote_offbody_keypoints(p_ank, cfg)["keypoints"][15][2] == 0.9

    p_oi = _sp(_skpts(k9=[900.0, 90.0, 0.9]))
    assert ps.demote_offimage_keypoints(p_oi, 200, 200, cfg)["keypoints"][9][2] == 0.0

    ak = _skpts(
        k7=[85.0, 120.0, 0.9],
        k9=[85.0, 140.0, 0.9],
        k8=[115.0, 120.0, 0.9],
        k10=[115.0, 320.0, 0.9],
    )
    asym = ps.demote_asymmetric_limbs(_sp(ak), ps.CleanConfig(max_asym_ratio=3.0))
    assert asym["keypoints"][10][2] == 0.0 and asym["keypoints"][9][2] == 0.9


def test_cross_instance_conflicts_and_scale_normalized_distance() -> None:
    cfg = ps.CleanConfig()
    a = _sp(_skpts())
    b = _sp(_skpts(dx=300.0, k0=[101.0, 80.0, 0.9]), box=(380.0, 70.0, 420.0, 170.0))
    cl = ps.resolve_cross_instance_conflicts([a, b], cfg)
    assert cl[0]["keypoints"][0][2] == 0.9 and cl[1]["keypoints"][0][2] == 0.0

    sm_k = _skpts(
        k0=[155.0, 100.0, 0.9], k11=[92.0, 120.0, 0.9], k12=[108.0, 120.0, 0.9]
    )
    small = _sp(sm_k, box=(85.0, 80.0, 115.0, 125.0))
    lg_k = _skpts(
        k0=[156.0, 100.0, 0.9],
        k5=[175.0, 80.0, 0.9],
        k6=[255.0, 80.0, 0.9],
        k11=[175.0, 180.0, 0.9],
        k12=[255.0, 180.0, 0.9],
    )
    large = _sp(lg_k, box=(160.0, 40.0, 270.0, 240.0))
    res = ps.resolve_cross_instance_conflicts([small, large], cfg)
    assert res[1]["keypoints"][0][2] == 0.9 and res[0]["keypoints"][0][2] == 0.0


def test_tighten_box_pose_nms_and_clean_frame() -> None:
    cfg = ps.CleanConfig()
    assert cfg.tighten_boxes is False
    tight = ps.tighten_box(_sp(_skpts(), box=(0.0, 0.0, 500.0, 500.0)), cfg, 500, 500)
    x1, y1, x2, y2 = tight["bbox_xyxy"]
    assert x1 > 0 and y1 > 0 and x2 < 500 and y2 < 500
    assert all(
        x1 - 1 <= x <= x2 + 1 and y1 - 1 <= y <= y2 + 1
        for x, y, c in tight["keypoints"]
        if c > 0
    )

    a, dup = _sp(_skpts(), conf=0.95), _sp(_skpts(), conf=0.6)
    kept = ps.pose_nms([a, dup], cfg)
    assert len(kept) == 1 and kept[0]["box_conf"] == 0.95
    far = _sp(_skpts(dx=400.0), box=(480.0, 70.0, 520.0, 170.0))
    assert len(ps.pose_nms([a, far], cfg)) == 2

    b = _sp(_skpts(dx=300.0, k0=[101.0, 80.0, 0.9]), box=(380.0, 70.0, 420.0, 170.0))
    assert len(ps.clean_frame([a, b], 500, 500, cfg)) == 2

    orig = [40.0, 20.0, 160.0, 260.0]
    got = ps.clean_frame([_sp(_skpts(), box=tuple(orig))], 500, 500, cfg)
    assert got[0]["bbox_xyxy"] == orig
