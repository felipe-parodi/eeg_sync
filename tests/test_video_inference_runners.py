"""Tests for pose runners (Ultralytics, RTMLib, SAM-3D), device, and weights."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests.factories import (
    FakeBoxes,
    FakeKeypoints,
    install_fake_boxmot,
    make_camera_dir,
    make_fake_supervision,
)
from video_inference import detection_cache, weights
from video_inference.detection_cache import DetCache
from video_inference.device import resolve_device, resolve_inference_mode
from video_inference.rtmlib_runner import (
    RtmlibRunnerConfig,
    _bbox_from_keypoints_2d,
    _resolve_rtmlib_device,
    run_rtmlib_pose_on_images,
)
from video_inference.sam3d_runner import (
    _ensure_submodule_importable,
    _patch_cpu_device_paths,
    _patch_estimator_device_transfers,
)
from video_inference.tracking import FrameTrackerState, assign_frame_persons
from video_inference.ultralytics_runner import (
    UltraRunnerConfig,
    _assign_from_role_indices,
    _assign_output_track_slot,
    _resolve_role_indices_from_tracker_ids,
    run_ultralytics_pose_on_images,
)


def _sample_dets() -> list[dict]:
    return [
        {"bbox": np.asarray([10, 20, 60, 100], float), "confidence": 0.9},
        {"bbox": np.asarray([100, 30, 220, 260], float), "confidence": 0.95},
    ]


class _FakeYOLO:
    def __init__(self, _model_path: str) -> None:
        pass

    def __call__(self, source, *_a, **_kw):
        n = len(source) if isinstance(source, list) else 1
        return [
            types.SimpleNamespace(
                boxes=FakeBoxes([[10.0, 10.0, 50.0, 60.0]], [0.95], [0]),
                keypoints=FakeKeypoints(np.zeros((1, 17, 2)), np.ones((1, 17))),
                orig_img=np.zeros((480, 640, 3), np.uint8),
            )
            for _ in range(n)
        ]


def _ucfg(root: Path, folder: Path, **ov) -> UltraRunnerConfig:
    kw = dict(
        model_path="fake.pt",
        image_folder=str(folder),
        output_json=str(root / "inference_raw.json"),
        device="cpu",
        conf=0.1,
        max_persons=2,
        frame_rate=8.0,
    )
    return UltraRunnerConfig(**{**kw, **ov})


def _frames(root: Path, n: int) -> Path:
    d = root / "frames"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (d / f"frame_{i:06d}.jpg").write_bytes(b"x")
    return d


def test_ultralytics_role_and_slot_helpers() -> None:
    for rmap, tids, exp in (
        ({}, [11, 22], {22: 0, 11: 1}),
        ({11: 1, 22: 0}, [11, 22], {11: 1, 22: 0}),
        ({99: 0}, [88, 99], {99: 0, 88: 1}),
    ):
        assert _resolve_role_indices_from_tracker_ids(_sample_dets(), tids, rmap) == (
            1,
            0,
        )
        assert rmap == exp

    p, c = _assign_from_role_indices(_sample_dets(), parent_idx=1, child_idx=0)
    assert (p.track_label, p.detection_index) == ("parent", 1)
    assert (c.track_label, c.detection_index) == ("child", 0)

    s2o, o2s, last, act = {100: 0}, {0: 100}, {0: 4}, set()
    assert _assign_output_track_slot(100, 5, 4, s2o, o2s, last, act) == 0
    assert s2o == {100: 0} and o2s == {0: 100} and last[0] == 5 and act == {0}

    s2o2, o2s2, last2, act2 = {10: 0, 11: 1}, {0: 10, 1: 11}, {0: 20, 1: 5}, {0}
    assert _assign_output_track_slot(12, 21, 2, s2o2, o2s2, last2, act2) == 1
    assert s2o2 == {10: 0, 12: 1} and o2s2 == {0: 10, 1: 12} and last2[1] == 21


def test_ultralytics_bytetrack_boxmot_and_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO)
    )
    sv = make_fake_supervision()
    monkeypatch.setitem(sys.modules, "supervision", sv)

    cfg = _ucfg(
        tmp_path,
        _frames(tmp_path / "bt", 6),
        iou=0.7,
        tracker_backend="roboflow",
        tracker_name="bytetrack",
        keep_empty_frames=True,
    )
    pl = run_ultralytics_pose_on_images(cfg)
    assert [len(f["persons"]) for f in pl["frames"]] == [1] * 6
    assert all(f["persons"][0]["track_id"] in {0, 1} for f in pl["frames"])
    assert sv.ByteTrack.last_kwargs == {"lost_track_buffer": 60, "frame_rate": 8.0}

    bot = install_fake_boxmot(monkeypatch, det_inds=[0], track_ids=[100])
    reid = type("_R", (), {"model": types.SimpleNamespace(warmup=lambda: None)})
    bm_mod = types.SimpleNamespace(BotSort=bot)
    monkeypatch.setitem(sys.modules, "boxmot.trackers.botsort.botsort", bm_mod)
    monkeypatch.setitem(
        sys.modules,
        "boxmot.reid.core.reid",
        types.SimpleNamespace(ReID=lambda **_: reid()),
    )
    bm_cfg = _ucfg(
        tmp_path,
        _frames(tmp_path / "bm", 2),
        tracker_backend="boxmot",
        tracker_name="botsort",
        max_persons=3,
    )
    bm = run_ultralytics_pose_on_images(bm_cfg)
    assert len(bm["frames"]) == 2 and all(len(f["persons"]) >= 1 for f in bm["frames"])

    bad_cfg = _ucfg(
        tmp_path, tmp_path, tracker_backend="nonsense", tracker_name="bytetrack"
    )
    with pytest.raises(ValueError, match="boxmot"):
        run_ultralytics_pose_on_images(bad_cfg)


def test_ultralytics_offline_backend_and_assign_frame_persons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cam = make_camera_dir(tmp_path, n_frames=6, fps=6.0, start_s=100.0, with_jpegs=True)

    def fake_build(image_paths, frame_idx, timestamp_s, **_kw):
        boxes, kps = [], []
        for _ in image_paths:
            for x, h in ((100.0, 300.0), (500.0, 140.0)):
                boxes.append([x, 100.0, x + h / 2, 100.0 + h])
                k = np.ones((17, 3), np.float32)
                k[:, 0], k[:, 1] = x + np.linspace(0, h / 2, 17), 100.0 + np.linspace(
                    0, h, 17
                )
                kps.append(k)
        emb = np.tile(np.eye(4, dtype=np.float32)[:2], (len(image_paths), 1))
        return DetCache(
            np.asarray(frame_idx),
            np.asarray(timestamp_s),
            np.arange(0, 2 * len(image_paths) + 1, 2),
            np.asarray(boxes, np.float32),
            np.full(len(boxes), 0.9, np.float32),
            np.asarray(kps),
            emb,
            (960, 540),
        )

    monkeypatch.setattr(detection_cache, "build_detection_cache", fake_build)
    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO)
    )
    out_j = tmp_path / "intermediate" / "inference_raw.json"
    pl = run_ultralytics_pose_on_images(
        _ucfg(
            tmp_path,
            cam / "frames",
            output_json=str(out_j),
            tracker_backend="offline",
            frame_rate=6.0,
        )
    )
    assert (out_j.parent / "detections.npz").exists() and len(pl["frames"]) == 6
    json.loads(out_j.read_text("utf-8"))
    for f in pl["frames"]:
        by_lbl = {p["track_label"]: p for p in f["persons"]}
        assert set(by_lbl) == {"parent", "child"} and by_lbl["parent"]["track_id"] == 0
        assert by_lbl["parent"]["bbox_xyxy"][0] == 100.0
        assert len(by_lbl["child"]["keypoints_3d"]) == 17

    def _d(b: list[float]) -> dict:
        return {
            "bbox": np.array(b, float),
            "confidence": 0.9,
            "pred_keypoints_3d": np.zeros((17, 4)),
        }

    def _afp(dets, fidx, backend, adp, st):
        return assign_frame_persons(
            dets,
            frame_idx=fidx,
            max_persons=2,
            tracker_backend=backend,
            tracker_adapter=adp,
            state=st,
        )

    seq = iter([[10, 11], [12, 10]])
    adp, st = types.SimpleNamespace(assign=lambda *_a: next(seq)), FrameTrackerState()
    p0 = _afp([_d([0, 0, 50, 100]), _d([200, 0, 250, 100])], 0, "roboflow", adp, st)
    assert [(p["source_tracker_id"], p["track_id"]) for p in p0] == [(10, 0), (11, 1)]
    p1 = _afp([_d([200, 0, 250, 100]), _d([5, 0, 55, 100])], 1, "roboflow", adp, st)
    assert {p["source_tracker_id"]: p["track_id"] for p in p1} == {10: 0, 12: 1}

    ist = FrameTrackerState()
    _afp([_d([0, 0, 100, 250]), _d([300, 100, 360, 220])], 0, "internal", None, ist)
    s1 = _afp([_d([302, 102, 362, 222])], 1, "internal", None, ist)
    assert len(s1) == 1 and s1[0]["track_id"] == 1 and s1[0]["track_label"] == "child"


def _patch_rtm_dev(mp: pytest.MonkeyPatch, val: str = "cpu") -> None:
    mp.setattr("video_inference.rtmlib_runner.resolve_device", lambda _: val)


def _install_rtmlib(
    mp: pytest.MonkeyPatch, *, mode_3d: bool, n_persons: int = 2
) -> None:
    rng = np.random.default_rng(42)

    def call(frame: np.ndarray):
        h, w = frame.shape[:2]
        nk = 133 if mode_3d else 17
        k2d = rng.random((n_persons, nk, 2), np.float32) * np.array([w, h], np.float32)
        sc = np.clip(rng.random((n_persons, nk), np.float32), 0.5, 1.0)
        if not mode_3d:
            return k2d, sc
        k3 = rng.random((n_persons, nk, 3), np.float32)
        return k3, sc, rng.random((n_persons, nk, 3), np.float32), k2d

    mod = types.ModuleType("rtmlib")
    mod.Wholebody3d = mod.Body = MagicMock(return_value=MagicMock(side_effect=call))
    mp.setitem(sys.modules, "rtmlib", mod)


def test_rtmlib_helpers(monkeypatch) -> None:
    kpts = np.array([[10, 20], [30, 40], [50, 60]], float)
    assert _bbox_from_keypoints_2d(kpts, expansion=1.0) == pytest.approx(
        [10, 20, 50, 60]
    )
    assert _bbox_from_keypoints_2d(kpts, expansion=1.1) == pytest.approx(
        [8, 18, 52, 62]
    )
    for resolved, expected in (("cuda", "cuda"), ("cpu", "cpu"), ("mps", "cpu")):
        _patch_rtm_dev(monkeypatch, resolved)
        assert _resolve_rtmlib_device("auto") == expected


@pytest.mark.parametrize(
    ("mode_3d", "backend"), [(True, "rtmlib_wholebody3d"), (False, "rtmlib_body")]
)
def test_run_rtmlib_modes_payload_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode_3d: bool, backend: str
) -> None:
    _patch_rtm_dev(monkeypatch)
    _install_rtmlib(monkeypatch, mode_3d=mode_3d)
    fdir = (
        make_camera_dir(tmp_path, n_frames=3, image_size=(160, 100), with_jpegs=True)
        / "frames"
    )
    out_j = tmp_path / "out.json"
    cfg = RtmlibRunnerConfig(
        str(fdir), str(out_j), device="cpu", mode_3d=mode_3d, max_persons=2
    )
    pl = run_rtmlib_pose_on_images(cfg)
    assert pl["backend"] == backend and len(pl["frames"]) == 3
    for f in pl["frames"]:
        ps = f["persons"]
        assert len(ps) == 2 and {p["track_id"] for p in ps} == {0, 1}
        assert {p["track_label"] for p in ps} == {"parent", "child"}
        for p in ps:
            kps = p["keypoints_3d"]
            assert len(kps) == 17 and all(len(kp) == 4 for kp in kps)
            if mode_3d:
                assert all(kp[0] >= 0 and kp[1] >= 0 for kp in kps)
                assert max(kp[0] for kp in kps) > 1.0
            else:
                assert all(kp[2] == 0.0 for kp in kps)
    saved = json.loads(out_j.read_text("utf-8"))
    assert "frames" in saved and "runner_config" in saved


def test_rtmlib_edge_cases_and_simcc_clipping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(FileNotFoundError):
        run_rtmlib_pose_on_images(
            RtmlibRunnerConfig(str(tmp_path / "missing"), str(tmp_path / "o.json"))
        )

    _patch_rtm_dev(monkeypatch)
    _install_rtmlib(monkeypatch, mode_3d=True, n_persons=0)
    empty = tmp_path / "empty"
    empty.mkdir()
    res = run_rtmlib_pose_on_images(
        RtmlibRunnerConfig(str(empty), str(tmp_path / "e.json"), device="cpu")
    )
    assert res["frames"] == []

    def collapsed(_frame):
        sc = np.full((1, 17), 1.7, np.float32)
        sc[0, 0] = -0.2
        return np.full((1, 17, 2), 50.0, np.float32), sc

    mod = types.ModuleType("rtmlib")
    mod.Body = mod.Wholebody3d = MagicMock(return_value=collapsed)
    monkeypatch.setitem(sys.modules, "rtmlib", mod)
    fdir = (
        make_camera_dir(
            tmp_path / "c", n_frames=1, image_size=(160, 100), with_jpegs=True
        )
        / "frames"
    )
    cfg = RtmlibRunnerConfig(
        str(fdir), str(tmp_path / "c.json"), device="cpu", mode_3d=False
    )
    p = run_rtmlib_pose_on_images(cfg)["frames"][0]["persons"][0]
    x1, y1, x2, y2 = p["bbox_xyxy"]
    assert x2 > x1 and y2 > y1 and 0.0 <= p["confidence"] <= 1.0
    assert all(0.0 <= kp[3] <= 1.0 for kp in p["keypoints_3d"])


def test_device_mode_and_estimator_transfer_patches() -> None:
    for cuda, mps, exp in (
        (True, True, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ):
        assert resolve_device("auto", lambda: cuda, lambda: mps) == exp
    for req, match in (("cuda", "CUDA requested"), ("mps", "MPS requested")):
        with pytest.raises(RuntimeError, match=match):
            resolve_device(req, lambda: False, lambda: False)
    for dev, req, exp in (
        ("cpu", "auto", "body"),
        ("cpu", "full", "body"),
        ("cuda", "auto", "full"),
    ):
        assert resolve_inference_mode(dev, req) == exp
    for rt, target, exp in (
        ("cpu", "cuda", "cpu"),
        ("cpu", "meta", "meta"),
        ("mps", "cuda:0", "mps"),
    ):
        calls: list[str] = []
        mod = types.SimpleNamespace(
            recursive_to=lambda b, target_device: (
                calls.append(target_device),
                target_device,
            )[1]
        )
        _patch_estimator_device_transfers(rt, estimator_module=mod)
        assert mod.recursive_to(batch={"x": 1}, target_device=target) == exp
        assert calls == [exp]


def test_sam3d_patches_and_weights(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "video_inference.sam3d_runner.SUBMODULE_ROOT", tmp_path / "miss"
    )
    with pytest.raises(FileNotFoundError, match="git submodule update"):
        _ensure_submodule_importable()

    class _Model:
        def get_ray_condition(self, batch):
            raise RuntimeError("unpatched")

    m = _Model()
    _patch_cpu_device_paths(m)
    assert "cpu_safe" in m.get_ray_condition.__func__.__name__
    dev = resolve_device("auto", lambda: False, lambda: False)
    assert dev == "cpu" and resolve_inference_mode(dev, "auto") == "body"

    torch = pytest.importorskip("torch")
    b, n, h, w = 1, 2, 16, 12
    rays = m.get_ray_condition(
        {
            "img": torch.zeros((b, n, 3, h, w), dtype=torch.float32),
            "affine_trans": torch.eye(3).view(1, 1, 3, 3).repeat(b, n, 1, 1),
            "cam_int": torch.eye(3).view(1, 3, 3).repeat(b, 1, 1),
        }
    )
    assert rays.shape == (b, n, 2, h, w)
    assert torch.allclose(rays[0, 0, 0, 0], torch.arange(w, dtype=torch.float32))
    assert torch.allclose(rays[0, 0, 1, :, 0], torch.arange(h, dtype=torch.float32))

    fmod = types.SimpleNamespace(recursive_to=lambda b, td: td)
    _patch_estimator_device_transfers("mps", estimator_module=fmod)
    assert fmod.recursive_to({}, torch.device("cuda")) == "mps"

    monkeypatch.chdir(tmp_path)
    assert Path(weights.resolve_weights("yolo11m-pose.pt")) == (
        weights.MODELS_DIR / "yolo11m-pose.pt"
    )
    explicit = tmp_path / "custom" / "my.pt"
    assert weights.resolve_weights(explicit) == str(explicit)
    (tmp_path / "local.pt").write_bytes(b"x")
    assert weights.resolve_weights("local.pt") == "local.pt"

    from portal import jobs
    from pose_training import bench

    assert bench.DEFAULT_MODEL.parent == weights.MODELS_DIR
    assert Path(jobs.PORTAL_DEFAULT_MODEL_PATH).parent in (
        weights.MODELS_DIR,
        Path("."),
    )
