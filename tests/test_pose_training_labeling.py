"""Tests for teacher pseudo-labeling (YOLO, ViTPose, RTMPose), box NMS, and fusion."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
import torch

from pose_training import fuse_labels as fl
from pose_training import fuse_multi as fm
from pose_training import pseudo_label as pl
from pose_training import rtmpose_label as rtm
from pose_training import vitpose_label as vp
from pose_training.boxes import (
    box_iou,
    box_iou_ioa,
    clean_detection_boxes,
    dedup_persons_oks,
)
from tests.factories import FakeBoxes, FakeKeypoints, FakeResult, make_person_record


def _res(shape: tuple[int, int] = (480, 960)) -> FakeResult:
    r = FakeResult(
        FakeBoxes([[10, 10, 50, 90]], [0.8]),
        FakeKeypoints(np.zeros((1, 17, 2)), np.ones((1, 17))),
    )
    r.orig_shape = shape
    return r


def _manifest(tmp_path: Path, paths: list[Path], dhash: bool = True) -> Path:
    m = tmp_path / "frame_manifest.csv"
    cols = "frame_path participant angle split source_video source_timestamp_s".split()
    if dhash:
        cols.append("dhash")
    with m.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i, p in enumerate(paths):
            row: list[Any] = [str(p), "P001", "SHORT", "train", "v.mp4", float(i)]
            w.writerow(row + ([0] if dhash else []))
    return m


def _k0(box: list[float], conf: float, pt: list[float]) -> dict[str, Any]:
    return make_person_record(box, conf, kpts=[pt] + [[0.0, 0.0, 0.0]] * 16)


def _up(box: list[float], kx: float, conf: float = 0.9) -> dict[str, Any]:
    return make_person_record(box, conf, kpts=[[float(kx), float(kx), conf]] * 17)


def _payload(
    teacher: str, path: str, persons: list[dict[str, Any]], sz: int = 100
) -> dict[str, Any]:
    f = {"frame_path": path, "width": sz, "height": sz, "persons": persons}
    return {"teacher": teacher, "frames": [f]}


def test_extract_persons_top_k_and_empty() -> None:
    boxes = np.array([[0, 0, 10, 20], [5, 5, 15, 25], [1, 1, 2, 2]], float)
    ps = pl.extract_persons(
        boxes, np.array([0.4, 0.9, 0.7]), np.zeros((3, 17, 2)), np.ones((3, 17)), 2
    )
    assert [p["box_conf"] for p in ps] == [0.9, 0.7]
    assert len(ps[0]["keypoints"]) == 17 and len(ps[0]["keypoints"][0]) == 3
    z = np.zeros
    assert pl.extract_persons(z((0, 4)), z((0,)), z((0, 17, 2)), z((0, 17)), 2) == []


def test_flip_merge_and_average_with_flip_gate() -> None:
    w = 100
    back = pl.flip_persons_back([_k0([10, 20, 40, 80], 0.9, [30, 25, 0.9])], w)[0]
    assert (back["bbox_xyxy"][0], back["bbox_xyxy"][2]) == (w - 41.0, w - 11.0)
    assert back["keypoints"][0][0] == w - 31.0

    kpts = [[float(i), float(2 * i), 0.5] for i in range(17)]
    p2 = make_person_record([10, 20, 40, 80], 0.5, kpts=kpts)
    rt = pl.flip_persons_back(pl.flip_persons_back([p2], 200), 200)[0]
    assert all(
        abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6
        for a, b in zip(kpts, rt["keypoints"])
    )

    a = [_k0([0, 0, 10, 10], 0.8, [2, 2, 1.0])]
    b = [_k0([0, 0, 10, 10], 0.6, [4, 4, 1.0]), _k0([50, 50, 60, 60], 0.5, [55, 55, 1])]
    merged = pl.merge_persons(a, b, max_persons=2, match_iou=0.5)
    assert len(merged) == 2 and merged[0]["keypoints"][0][0] == 3.0
    assert any(p["bbox_xyxy"][0] == 50.0 for p in merged)

    avg = pl._average_persons(
        _k0([0, 0, 100, 100], 0.9, [10, 50, 0.9]),
        _k0([0, 0, 100, 100], 0.9, [90, 50, 0.8]),
    )
    assert avg["keypoints"][0][0] == 10.0 and avg["keypoints"][0][2] < 0.5


def test_run_pseudo_labeling_records_and_partial_batch_tta(tmp_path: Path) -> None:
    fdir = tmp_path / "frames"
    fdir.mkdir()
    paths = [fdir / f"f{i}.jpg" for i in range(3)]
    for p in paths:
        p.write_bytes(b"x")
    out = tmp_path / "raw.json"
    cfg = pl.PseudoLabelConfig(
        manifest_path=_manifest(tmp_path, paths), output_path=out, batch_size=2
    )
    payload = pl.run_pseudo_labeling(cfg, model=lambda xs, **kw: [_res() for _ in xs])
    disk = json.loads(out.read_text(encoding="utf-8"))
    f0 = disk["frames"][0]
    assert len(disk["frames"]) == 3 and (f0["width"], f0["height"]) == (960, 480)
    assert f0["participant"] == "P001" and len(f0["persons"]) == 1
    assert payload["frames"][0]["persons"][0]["box_conf"] == 0.8

    good, bad = fdir / "good.jpg", fdir / "bad.jpg"
    cv2.imwrite(str(good), np.zeros((64, 64, 3), np.uint8))
    bad.write_bytes(b"corrupt")
    seen: list[Any] = []

    def _spy(items: list[Any], **kw: Any) -> list[FakeResult]:
        seen.append(items)
        return [_res() for _ in items]

    cfg2 = pl.PseudoLabelConfig(
        manifest_path=_manifest(tmp_path, [good, bad]),
        output_path=tmp_path / "out.json",
        batch_size=4,
        tta=True,
    )
    pl.run_pseudo_labeling(cfg2, model=_spy)
    assert isinstance(seen[0][0], np.ndarray)
    assert len(seen) == 2 and len(seen[1]) == 1 and isinstance(seen[1][0], np.ndarray)


def test_vitpose_and_rtmpose_pure_helpers() -> None:
    xywh = vp.boxes_xyxy_to_xywh(np.array([[10.0, 20.0, 30.0, 60.0], [0, 0, 5, 8]]))
    assert xywh.tolist() == [[10.0, 20.0, 20.0, 40.0], [0.0, 0.0, 5.0, 8.0]]

    b3 = np.array([[0, 0, 20, 20], [100, 100, 140, 160], [300, 0, 330, 50]], float)
    kb, kc = vp.top_person_boxes(b3, np.array([0.4, 0.9, 0.7]), np.zeros(3), 0, 2)
    assert kc.tolist() == [0.9, 0.7] and kb[0].tolist() == [100, 100, 140, 160]

    b2 = np.array([[0, 0, 10, 10], [0, 0, 20, 20]], float)
    kb2, kc2 = vp.top_person_boxes(b2, np.array([0.9, 0.8]), np.array([1, 0]), 0, 4)
    assert kc2.tolist() == [0.8] and kb2[0].tolist() == [0, 0, 20, 20]

    k17, s17 = np.tile([15.0, 25.0], (17, 1)), np.full(17, 0.8)
    vrec = vp.build_person_record(np.array([10.0, 20.0, 30.0, 60.0]), 0.9, k17, s17)
    assert vrec["bbox_xyxy"] == [10.0, 20.0, 30.0, 60.0] and vrec["box_conf"] == 0.9
    assert len(vrec["keypoints"]) == 17 and vrec["keypoints"][0] == [15.0, 25.0, 0.8]

    pts = np.array([[10.0, 20.0], [30.0, 60.0], [1000.0, 1000.0]])
    bbox = rtm.bbox_from_keypoints(pts, np.array([0.9, 0.9, 0.0]), 0.3, 1.0)
    assert bbox == [10.0, 20.0, 30.0, 60.0]
    rrec = rtm.build_person_record(k17, s17, conf_floor=0.3, expansion=1.0)
    assert len(rrec["keypoints"]) == 17 and rrec["keypoints"][0] == [15.0, 25.0, 0.8]
    assert abs(rrec["box_conf"] - 0.8) < 1e-6
    sc = np.stack([np.full(17, 0.4), np.full(17, 0.9), np.full(17, 0.7)])
    assert rtm.top_persons_by_score(sc, max_persons=2) == [1, 2]
    assert rtm.top_persons_by_score(np.zeros((0, 17)), max_persons=4) == []


def test_run_vitpose_cached_boxes_and_gpu_batch(tmp_path: Path) -> None:
    img, missing = tmp_path / "f0.jpg", tmp_path / "missing.jpg"
    cv2.imwrite(str(img), np.zeros((120, 160, 3), np.uint8))
    bjson = tmp_path / "cached.json"
    det = {"bbox_xyxy": [10, 10, 90, 110], "box_conf": 0.9}
    bjson.write_text(
        json.dumps({"frames": [{"frame_path": str(img), "persons": [det]}]})
    )

    class _FakeVP:
        def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(
                heatmaps=torch.ones((pixel_values.shape[0], 17, 64, 48))
            )

        __call__ = forward

    cfg = vp.VitPoseConfig(
        manifest_path=_manifest(tmp_path, [img, missing], dhash=False),
        output_path=tmp_path / "vp.json",
        torch_device="cpu",
        boxes_json=bjson,
    )
    res = vp.run_vitpose_labeling(cfg, detector=None, model=_FakeVP())
    assert len(res["frames"]) == 2 and len(res["frames"][0]["persons"]) == 1
    assert res["frames"][1]["persons"] == [] and res["frames"][1]["width"] is None


def test_box_nms_and_dedup_oks() -> None:
    iou, ioa = box_iou_ioa([0, 0, 10, 10], [0, 0, 20, 20])
    assert abs(iou - 0.25) < 1e-6 and abs(ioa - 1.0) < 1e-6
    assert abs(box_iou([0, 0, 10, 10], [0, 0, 20, 20]) - 0.25) < 1e-6

    dup_b = np.array([[0, 0, 100, 200], [2, 2, 102, 202]], float)
    assert clean_detection_boxes(dup_b, np.array([0.9, 0.8]), 0.6, 0.7) == [0]

    nested = np.array([[0, 0, 100, 300], [20, 40, 70, 130]], float)
    n_iou, n_ioa = box_iou_ioa(nested[1], nested[0])
    assert n_iou < 0.6 and n_ioa > 0.9
    assert clean_detection_boxes(nested, np.array([0.9, 0.4]), 0.6, 0.7) == [0]
    lap = np.array([[0, 0, 100, 300], [20, 80, 70, 200]], float)
    assert clean_detection_boxes(lap, np.array([0.9, 0.75])) == [0, 1]

    pair = np.array([[0, 0, 100, 300], [60, 50, 140, 320]], float)
    kept_pair = sorted(clean_detection_boxes(pair, np.array([0.9, 0.85]), 0.6, 0.7))
    assert kept_pair == [0, 1]
    three = np.array([[0, 0, 10, 10], [200, 200, 260, 320], [500, 0, 560, 120]], float)
    kept_3 = clean_detection_boxes(three, np.array([0.3, 0.95, 0.6]), 0.6, 0.7)
    assert kept_3 == [1, 2, 0]

    pk = [[50.0, 20.0 + i * 15, 0.9] for i in range(17)]
    dk = [[51.0, 21.0 + i * 15, 0.8] for i in range(17)]
    ck = [[30.0 + (i % 3) * 10, 130.0 + i * 5, 0.9] for i in range(17)]
    ps = [
        make_person_record([0, 0, 100, 300], 0.9, kpts=pk),
        make_person_record([2, 2, 98, 298], 0.7, kpts=dk),
        make_person_record([20, 120, 70, 240], 0.8, kpts=ck),
    ]
    assert [p["box_conf"] for p in dedup_persons_oks(ps)] == [0.9, 0.8]


def test_fuse_labels_keypoints_frame_and_files() -> None:
    c1 = fl.FuseConfig(agree_frac=0.05, agree_boost=1.1, disagree_penalty=0.7)
    ag = fl.fuse_keypoint([10, 10, 0.8], [12, 10, 0.8], 100.0, c1)
    assert abs(ag[0] - 11.0) < 1e-6 and ag[2] > 0.8

    c2 = fl.FuseConfig(agree_frac=0.05, disagree_penalty=0.5)
    dis = fl.fuse_keypoint([10, 10, 0.9], [80, 80, 0.85], 100.0, c2)
    assert (dis[0], dis[1]) == (10.0, 10.0) and abs(dis[2] - 0.45) < 1e-6

    c3 = fl.FuseConfig(conf_floor=0.3)
    fb = fl.fuse_keypoint([10, 10, 0.1], [50, 50, 0.9], 100.0, c3)
    assert (fb[0], fb[2]) == (50.0, 0.9)
    cl = fl.fuse_keypoint([10, 10, 1.4], [80, 80, 0.9], 100.0, fl.FuseConfig())
    assert cl[2] <= 0.3
    assert abs(fl.box_iou([0, 0, 10, 10], [0, 0, 10, 10]) - 1.0) < 1e-6

    cfg = fl.FuseConfig(match_iou=0.5, max_persons=4)
    p0, p1 = _up([0, 0, 10, 20], 5, 0.9), _up([0, 0, 10, 20], 5, 0.95)
    m = fl.fuse_frame([p0], [p1], cfg)
    assert len(m) == 1 and m[0]["box_conf"] == 0.95
    assert len(fl.fuse_frame([p0], [_up([100, 100, 120, 140], 110, 0.8)], cfg)) == 2
    six = [_up([i * 50, 0, i * 50 + 10, 20], 5, 0.5 + i * 0.05) for i in range(6)]
    cap = fl.fuse_frame(six, [], cfg)
    assert len(cap) == 4 and all(
        cap[i]["box_conf"] >= cap[i + 1]["box_conf"] for i in range(3)
    )

    xp = _payload("yolo11x", "dir/a.jpg", [_up([0, 0, 20, 20], 10, 0.9)])
    vp_p = _payload("vitpose-base", "dir\\a.jpg", [_up([0, 0, 20, 20], 10, 0.95)])
    res = fl.fuse_label_files(xp, vp_p, cfg, apply_clean=False)
    assert res["teacher"] == "fused:yolo11x+vitpose-base"
    assert len(res["frames"][0]["persons"]) == 1


def test_fuse_multi_cluster_vote_and_files() -> None:
    p_a, p_b, p_c = (
        _up([0, 0, 100, 200], 50),
        _up([2, 2, 102, 202], 51),
        _up([1, 1, 101, 201], 49),
    )
    c3 = fm.cluster_persons([[p_a], [p_b], [p_c]], 0.5)
    assert len(c3) == 1 and sum(m is not None for m in c3[0]) == 3
    d1, d2 = _up([0, 0, 50, 100], 25), _up([200, 0, 250, 100], 225)
    assert len(fm.cluster_persons([[d1], [d2]], 0.5)) == 2
    assert len(fm.cluster_persons([[p_a, _up([1, 1, 101, 201], 50)]], 0.5)) == 2

    par, chi = _up([0, 0, 100, 100], 50, 0.95), _up([20, 20, 120, 120], 70, 0.80)
    t1_c = _up([20, 20, 120, 120], 71, 0.85)
    assert fm.box_iou(t1_c["bbox_xyxy"], par["bbox_xyxy"]) >= 0.4
    cl = fm.cluster_persons([[par, chi], [t1_c]], match_iou=0.4)
    c_box = [c for c in cl if c[1] is not None][0][0]["bbox_xyxy"]
    assert len(cl) == 2 and c_box == [20, 20, 120, 120]

    cfg = fm.FuseMultiConfig()
    maj = fm.vote_keypoint([[10, 10, 0.8], [11, 10, 0.8], [90, 90, 0.7]], 5.0, cfg)
    assert abs(maj[0] - 10.5) < 1.5 and maj[2] > 0.0
    s1 = fm.vote_keypoint(
        [[10, 10, 0.8]], 5.0, fm.FuseMultiConfig(single_vote_conf=0.6)
    )
    assert abs(s1[2] - 0.48) < 1e-6 and fm.vote_keypoint([], 5.0, cfg) == [
        0.0,
        0.0,
        0.0,
    ]

    tie_pts = [[10, 10, 0.6], [11, 10, 0.6], [80, 80, 1.25], [81, 80, 0.9]]
    tie = fm.vote_keypoint(tie_pts, 5.0, cfg)
    assert tie[0] > 75.0 and tie[2] < 0.3

    f1 = fm.fuse_cluster([p_a, _up([0, 0, 100, 200], 51), None], cfg)
    assert len(f1["keypoints"]) == 17 and len(f1["bbox_xyxy"]) == 4

    rtm_p = {**_up([0, 0, 100, 200], 50, 0.20), "box_conf_source": "kpt_mean"}
    fused_rtm = fm.fuse_cluster([_up([0, 0, 100, 200], 50, 0.90), rtm_p], cfg)
    assert abs(fused_rtm["box_conf"] - 0.9) < 1e-6

    cfg_nc = fm.FuseMultiConfig(clean=False)
    with pytest.raises(ValueError, match="No teacher"):
        fm.fuse_label_files([], cfg_nc)
    p1 = _payload("yolo11x", "sub/f0.jpg", [_up([0, 0, 50, 50], 25)], 200)
    p2 = _payload("vitpose", "sub\\f0.jpg", [_up([0, 0, 50, 50], 25)], 200)
    assert (
        fm.fuse_label_files([p1, p2], cfg_nc)["frames"][0]["persons"][0]["n_teachers"]
        == 2
    )
