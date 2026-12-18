"""Tests for pose training benchmark, student training, evaluation, and human verify."""

from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

from pose_training import bench, evaluate, train, verify
from tests.factories import FakeBoxes, FakeKeypoints, FakeResult
from video_inference.detection_cache import DetCache

_COLS = ("frame_idx", "timestamp_s", "role", "x1", "y1", "x2", "y2")
_B0, _B1 = (0, 0, 10, 10), (50, 50, 60, 60)


def _assign(rows: list[tuple[int, float, str, tuple[float, ...]]]) -> pd.DataFrame:
    return pd.DataFrame([(f, t, r, *b) for f, t, r, b in rows], columns=_COLS)


def _pairs(
    frames: list[tuple[int, float, tuple[float, ...], tuple[float, ...] | None]],
) -> pd.DataFrame:
    rows = [
        (f, t, r, b)
        for f, t, pb, cb in frames
        for r, b in (("parent", pb), ("child", cb))
        if b is not None
    ]
    return _assign(rows)


def _wjson(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


@pytest.mark.parametrize(
    ("a", "b", "exp"),
    [(_B0, _B0, 1.0), (_B0, (20, 20, 30, 30), 0.0), (_B0, (5, 0, 15, 10), 50 / 150)],
)
def test_bench_box_iou(a: tuple[int, ...], b: tuple[int, ...], exp: float) -> None:
    assert bench.box_iou(a, b) == pytest.approx(exp)


def test_det_cache_roundtrip(tmp_path: Path) -> None:
    c = DetCache(
        np.array([0, 1, 2]),
        np.array([10.0, 10.2, 10.4]),
        np.array([0, 2, 2, 3]),
        np.arange(12, dtype=np.float32).reshape(3, 4),
        np.array([0.9, 0.2, 0.5], dtype=np.float32),
        np.zeros((3, 17, 3), dtype=np.float32),
        np.ones((3, 8), dtype=np.float32),
        (960, 540),
    )
    p = tmp_path / "c.npz"
    c.save(p)
    ld = DetCache.load(p)
    assert ld.n_frames == 3 and ld.image_size == (960, 540)
    assert ld.frame_dets(0) == slice(0, 2) and ld.frame_dets(1) == slice(2, 2)
    np.testing.assert_allclose(ld.boxes, c.boxes)


def test_bench_rates_and_anchor_scores() -> None:
    b0, b1 = (0, 0, 1, 1), (2, 2, 3, 3)
    assert bench.two_person_rate(
        _pairs([(0, 0.0, b0, b1), (1, 0.2, b0, None)]), n_frames=4
    ) == pytest.approx(0.25)

    h1, h0 = (0, 0, 10, 100), (0, 0, 10, 50)
    tall = _pairs([(0, 0.0, h1, h0), (1, 0.2, h0, h1), (2, 0.4, h0, None)])
    assert bench.child_taller_rate(tall) == pytest.approx(0.5)

    ref = pd.DataFrame(
        [(0, *_B0, 0.9), (0, *_B1, 0.9), (1, *_B0, 0.2)],
        columns="frame_idx bbox_x1 bbox_y1 bbox_x2 bbox_y2 track_confidence".split(),
    )
    assert bench.kept_confident_rate(
        _pairs([(0, 0.0, _B0, None)]), ref
    ) == pytest.approx(0.5)

    gold = [bench.AnchorGold(t, _B0, _B1) for t in (10.0, 20.0, 30.0)]
    pred = _pairs([(0, 10.0, _B0, _B1), (1, 20.0, _B1, _B0), (2, 30.0, _B0, None)])
    sc = bench.anchor_scores(pred, gold)
    assert sc["n_anchors"] == 3 and sc["role_acc"] == pytest.approx(3 / 6)
    assert sc["recall"] == pytest.approx(5 / 6)

    g1 = [bench.AnchorGold(10.0, _B0, (1, 1, 11, 11))]
    sc1 = bench.anchor_scores(_pairs([(0, 10.0, _B0, None)]), g1, iou_thresh=0.5)
    assert sc1["recall"] == pytest.approx(0.5)


def test_role_flips_swap_and_time_gating() -> None:
    p, c = _B0, (100, 0, 110, 10)
    swapped = _pairs([(f, f / 6, *((c, p) if f >= 5 else (p, c))) for f in range(10)])
    assert bench.role_flips_per_min(swapped) == pytest.approx(1 / (9 / 6 / 60))

    gated = _pairs(
        [(0, 10.0, p, c), (1, 10.2, p, c), (2, 310.2, c, p), (4, 310.6, p, c)]
    )
    assert bench.role_flips_per_min(gated, max_gap_s=1.0) == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("times", "mode", "fit_exp", "test_exp"),
    [
        ((5, 1, 3, 2, 4), None, [1.0, 3.0, 5.0], [2.0, 4.0]),
        ((10, 20, 30, 500, 510), "contiguous", [10.0, 20.0], [30.0, 500.0, 510.0]),
        ((10, 20, 30, 500, 510), "block", [10.0, 20.0, 30.0], [500.0, 510.0]),
    ],
)
def test_split_anchors_modes(
    times: tuple[int, ...],
    mode: str | None,
    fit_exp: list[float],
    test_exp: list[float],
) -> None:
    gold = [bench.AnchorGold(float(t), (0, 0, 1, 1), (2, 2, 3, 3)) for t in times]
    fit, test = (
        bench.split_anchors(gold)
        if mode is None
        else bench.split_anchors(gold, mode=mode)
    )
    assert [g.timestamp_s for g in fit] == fit_exp
    assert [g.timestamp_s for g in test] == test_exp


def test_load_gold_discover_archive_and_eval_loads_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cam = tmp_path / "anchors" / "camera_a"
    tr = [
        {"track_id": 0, "bbox_xyxy": list(_B0)},
        {"track_id": 1, "bbox_xyxy": list(_B1)},
    ]
    _wjson(
        cam / "manifest.json",
        [
            {"anchor_idx": 1, "frame_idx": 6, "timestamp_s": 778.0, "tracks": tr},
            {"anchor_idx": 2, "frame_idx": 9, "timestamp_s": 779.0, "tracks": tr},
        ],
    )
    _wjson(
        cam / "anchors.json",
        [
            {"frame_idx": 6, "parent_track_id": 1, "child_track_id": 0},
            {"frame_idx": 9, "skipped": True},
        ],
    )
    gold = bench.load_anchor_gold(tmp_path, "camera_a")
    assert len(gold) == 1 and gold[0].timestamp_s == 778.0
    assert (gold[0].parent_box, gold[0].child_box) == (_B1, _B0)

    out, jobs = tmp_path / "output", tmp_path / "jobs"
    job = jobs / "20260101_000000_1010_abcd"
    _wjson(job / "anchors" / "camera_a" / "anchors.json", [])
    _wjson(job / "anchors" / "camera_a" / "manifest.json", [])
    _wjson(job / "submission_metadata.json", {"session_id": "1010"})
    arch_cam = out / "_archive" / "1010" / "camera_a"
    (arch_cam / "frames").mkdir(parents=True)
    (arch_cam / "frames" / "frame_index.csv").write_text(
        "frame_idx,timestamp_s\n0,1.0\n"
    )
    monkeypatch.setattr(bench, "OUTPUT_ROOT", out)
    cams = bench.discover_cameras(jobs)
    assert [c.key for c in cams] == ["1010_camera_a"] and cams[0].camera_dir == arch_cam

    cdir, z32 = tmp_path / "cache", lambda s: np.zeros(s, np.float32)
    DetCache(
        np.array([0]),
        np.array([1.0]),
        np.array([0, 0]),
        z32((0, 4)),
        z32((0,)),
        z32((0, 17, 3)),
        z32((0, 4)),
        (100, 100),
    ).save(cdir / f"{cams[0].key}.npz")
    loads, orig, empty = 0, DetCache.load, _assign([])

    def _cnt(path: Path) -> DetCache:
        nonlocal loads
        loads += 1
        return orig(path)

    monkeypatch.setattr(bench, "discover_cameras", lambda: cams)
    monkeypatch.setattr(DetCache, "load", staticmethod(_cnt))
    for v in ("_v1", "_v2", "_v3"):
        monkeypatch.setitem(bench.VARIANTS, v, lambda c, f: empty)
    bench.main(["eval", "--cache-dir", str(cdir), "--variants", "_v1", "_v2", "_v3"])
    assert loads == 1


def test_train_student_args_cli_and_albumentations_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir = tmp_path / "run"

    class _Model:
        kw: dict[str, Any] = {}
        trainer: Any = None

        def train(self, **kw: Any) -> SimpleNamespace:
            self.kw = kw
            (sdir / "weights").mkdir(parents=True, exist_ok=True)
            (sdir / "weights" / "best.pt").write_bytes(b"fake")
            self.trainer = SimpleNamespace(save_dir=sdir)
            return self.trainer

    m = _Model()
    cfg = train.TrainConfig(
        data_yaml=tmp_path / "data.yaml",
        base_weights="yolo11l-pose.pt",
        epochs=3,
        imgsz=960,
        batch=8,
        device="0",
        project=tmp_path / "runs",
        name="student",
        augment=False,
    )
    best = train.train_student(cfg, model=m)
    exp = dict(
        data=str(tmp_path / "data.yaml"),
        epochs=3,
        imgsz=960,
        batch=8,
        freeze=10,
        mosaic=0.0,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        warmup_bias_lr=0.01,
        degrees=8.0,
        perspective=0.0005,
    )
    assert all(m.kw[k] == v for k, v in exp.items())
    assert best == sdir / "weights" / "best.pt" and best.exists()

    cli = "--optimizer SGD --no-augment --degrees 15.0 --perspective 0.001".split()
    args = train.build_arg_parser().parse_args(cli)
    assert (args.optimizer, args.augment) == ("SGD", False)
    assert (args.degrees, args.perspective) == (15.0, 0.001)

    pytest.importorskip("albumentations")
    f_aug = types.ModuleType("ultralytics.data.augment")
    f_data = types.ModuleType("ultralytics.data")
    f_u = types.ModuleType("ultralytics")

    class _FakeAlb:
        def __init__(self, p: float = 1.0, transforms: Any = None) -> None:
            self.p, self.transforms = p, transforms

    orig_init = _FakeAlb.__init__
    f_aug.Albumentations = _FakeAlb  # type: ignore[attr-defined]
    f_data.augment, f_u.data = f_aug, f_data  # type: ignore[attr-defined]
    mods = [
        ("ultralytics", f_u),
        ("ultralytics.data", f_data),
        ("ultralytics.data.augment", f_aug),
    ]
    for name, mod in mods:
        monkeypatch.setitem(sys.modules, name, mod)

    class _Fail:
        def train(self, **kw: Any) -> None:
            assert getattr(_FakeAlb.__init__, "_eeg_sync_custom", False)
            raise RuntimeError("boom")

    fcfg = train.TrainConfig(data_yaml=tmp_path / "d.yaml", augment=True)
    with pytest.raises(RuntimeError, match="boom"):
        train.train_student(fcfg, model=_Fail())
    assert _FakeAlb.__init__ is orig_init


def test_augmentation_transforms_are_pixel_only() -> None:
    A = pytest.importorskip("albumentations")  # noqa: N806
    tfs = train.augmentation_transforms()
    assert len(tfs) >= 5
    assert [t for t in tfs if isinstance(t, A.GaussNoise)][0].std_range == (0.01, 0.05)
    interp = {"downscale": cv2.INTER_AREA, "upscale": cv2.INTER_LINEAR}
    assert [t for t in tfs if isinstance(t, A.Downscale)][
        0
    ].interpolation_pair == interp
    img = (np.random.default_rng(0).random((540, 960, 3)) * 255).astype("uint8")
    assert A.Compose(tfs)(image=img)["image"].shape == img.shape


def _eval_res(n: int) -> FakeResult:
    boxes = [[10 + i * 100, 10, 50 + i * 100, 90] for i in range(n)]
    r = FakeResult(
        FakeBoxes(boxes, np.linspace(0.6, 0.95, n)),
        FakeKeypoints(np.zeros((n, 17, 2)), np.full((n, 17), 0.8)),
    )
    r.orig_shape = (540, 960)
    return r


def test_evaluate_confidences_hstack_and_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st = evaluate.collect_pred_confidences([_eval_res(2), _eval_res(1)], max_persons=6)
    counts = (
        len(st["instance_conf"]),
        len(st["head_kpt_conf"]),
        len(st["limb_kpt_conf"]),
    )
    assert counts == (3, 15, 36)

    def _z(h: int, w: int) -> np.ndarray:
        return np.zeros((h, w, 3), dtype=np.uint8)

    p1 = evaluate._hstack_labeled(_z(200, 100), _z(200, 100), "old", "new")
    assert p1.shape[1] == 200 and p1.shape[0] > 200 and p1.shape[2] == 3
    p2 = evaluate._hstack_labeled(_z(180, 100), _z(200, 120), "a", "b")
    assert p2.shape[2] == 3 and p2.shape[0] > 0

    img_dir = tmp_path / "images" / "test"
    img_dir.mkdir(parents=True)
    cv2.imwrite(str(img_dir / "a.png"), _z(32, 32))
    dy = tmp_path / "data.yaml"
    dy.write_text("path: .\n", encoding="utf-8")
    loads: list[str] = []

    class _Stub:
        def val(self, **kw: Any) -> SimpleNamespace:
            return SimpleNamespace(
                pose=SimpleNamespace(map=0.5, map50=0.8),
                box=SimpleNamespace(map=0.6, map50=0.9),
            )

        def __call__(self, paths: list[str], **kw: Any) -> list[FakeResult]:
            return [_eval_res(1) for _ in paths]

    def _load(w: str, model: Any = None) -> Any:
        if model is not None:
            return model
        loads.append(w)
        return _Stub()

    monkeypatch.setattr(evaluate, "load_yolo", _load)
    argv = [
        *"evaluate --new-weights new.pt --old-weights old.pt --data-yaml".split(),
        str(dy),
        "--out-dir",
        str(tmp_path / "eval"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    evaluate.main()
    assert loads == ["old.pt", "new.pt"]
    assert (tmp_path / "eval" / "metrics.json").exists()
    assert (tmp_path / "eval" / "confidence_comparison.png").exists()


def test_verify_sampling_verdicts_tally_and_cli(tmp_path: Path) -> None:
    rows = [
        {"frame_path": f"{p}_{a}_{i}.jpg", "participant": p, "angle": a}
        for p in ("P001", "P002", "1010")
        for a in ("SHORT", "TALL")
        for i in range(20)
    ]
    picked = verify.stratified_sample(rows, n=12, seed=0)
    groups = {(r["participant"], r["angle"]) for r in picked}
    assert len(picked) == 12 and len(groups) == 6
    s1 = [r["frame_path"] for r in verify.stratified_sample(rows, 10, 3)]
    s2 = [r["frame_path"] for r in verify.stratified_sample(rows, 10, 3)]
    assert s1 == s2

    recs = [{"id": "0", "verdict": ""}, {"id": "1", "verdict": ""}]
    assert verify.set_verdict(recs, 1, "r") is True and recs[1]["verdict"] == "R"
    assert recs[0]["verdict"] == "" and verify.set_verdict(recs, 1, "X") is False
    assert recs[1]["verdict"] == "R" and verify.set_verdict(recs, 99, "R") is False

    csv_p = tmp_path / "verdicts.csv"
    io_r = [
        dict(
            id=str(i),
            image=f"{i}.png",
            frame_path=f"f{i}",
            left_is_a=str(a),
            verdict="",
        )
        for i, a in enumerate((True, False))
    ]
    verify.set_verdict(io_r, "0", "L")
    verify.set_verdict(io_r, "1", "L")
    verify._write_records(csv_p, io_r)
    rt = verify.tally(list(csv.DictReader(csv_p.open())), "fused3", "allsessions")
    assert (rt["fused3"], rt["allsessions"], rt["unjudged"]) == (1, 1, 0)

    cases = [(True, "L"), (False, "L"), (True, "R"), (True, "T"), (True, "")]
    t = verify.tally(
        [{"left_is_a": a, "verdict": v} for a, v in cases], "fused3", "allsessions"
    )
    assert (t["fused3"], t["allsessions"], t["tie"], t["unjudged"]) == (1, 2, 1, 1)

    args = verify.build_arg_parser().parse_args(
        "build --weights-a a.pt --weights-b b.pt".split()
    )
    assert args.split == "test"
    srows = [{"frame_path": f"{s}.jpg", "split": s} for s in ("train", "val", "test")]
    assert [r["frame_path"] for r in verify.filter_rows_by_split(srows, "test")] == [
        "test.jpg"
    ]
    assert len(verify.filter_rows_by_split(srows, "all")) == 3
    with pytest.raises(ValueError, match="No manifest rows match"):
        verify.filter_rows_by_split(srows[:2], "test")
    assert "await fetch('/verdict'" in verify.REVIEW_HTML
    assert "!res.ok" in verify.REVIEW_HTML
