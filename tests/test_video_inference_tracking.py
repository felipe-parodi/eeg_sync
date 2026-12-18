"""Tests for tracking, external tracker adapters, offline association, and DetCache."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.factories import install_fake_boxmot, make_camera_dir, make_fake_supervision
from video_inference import offline_assoc as oa
from video_inference.detection_cache import DetCache, batch_reid_features
from video_inference.offline_assoc import (
    OUTPUT_COLUMNS,
    AnchorBoxes,
    AssocConfig,
    FrameDetections,
    anchors_from_portal_labels,
    assignment_to_tables,
    associate_two_people,
    build_tracklets,
    dedup_frame,
    keypoint_similarity,
    summarize_assignment,
)
from video_inference.trackers import (
    BoxmotBotSortAdapter,
    SupervisionByteTrackAdapter,
    make_tracker,
)
from video_inference.tracking import (
    TwoPersonTrackerState,
    assign_two_person_tracks,
    bbox_iou,
)


def test_bbox_iou_and_two_person_tracking() -> None:
    a, b = np.array([0, 0, 10, 10.0]), np.array([5, 5, 15, 15.0])
    assert np.isclose(bbox_iou(a, b), 25 / 175)

    d0 = [
        {"bbox": [100, 100, 140, 180], "confidence": 0.9},
        {"bbox": [20, 50, 120, 230], "confidence": 0.95},
    ]
    a0, st = assign_two_person_tracks(d0)
    m0 = {x.track_label: x for x in a0}
    assert (m0["parent"].track_id, m0["parent"].detection_index) == (0, 1)
    assert (m0["child"].track_id, m0["child"].detection_index) == (1, 0)

    d1 = [
        {"bbox": [22, 51, 122, 231], "confidence": 0.96},
        {"bbox": [102, 102, 142, 182], "confidence": 0.91},
    ]
    a1, _ = assign_two_person_tracks(d1, state=st)
    m1 = {x.track_label: x for x in a1}
    assert (m1["parent"].detection_index, m1["child"].detection_index) == (0, 1)

    with pytest.raises(ValueError, match="Expected exactly 2 detections"):
        assign_two_person_tracks([d0[0]], state=TwoPersonTrackerState())


def _install_boxmot(
    mp: pytest.MonkeyPatch, *, det_inds: list[int], track_ids: list[int]
) -> type:
    bot = install_fake_boxmot(mp, det_inds=det_inds, track_ids=track_ids)
    reid = type("_R", (), {"model": types.SimpleNamespace(warmup=lambda: None)})
    mp.setitem(
        sys.modules,
        "boxmot.trackers.botsort.botsort",
        types.SimpleNamespace(BotSort=bot),
    )
    mp.setitem(
        sys.modules,
        "boxmot.reid.core.reid",
        types.SimpleNamespace(ReID=lambda **_: reid()),
    )
    return bot


def test_supervision_adapter_assign_empty_and_reordered(monkeypatch) -> None:
    sv = make_fake_supervision()
    monkeypatch.setitem(sys.modules, "supervision", sv)
    adp = SupervisionByteTrackAdapter(lost_track_buffer=42, frame_rate=8.0)
    assert sv.ByteTrack.last_kwargs == {"lost_track_buffer": 42, "frame_rate": 8.0}
    img = np.zeros((100, 100, 3), np.uint8)
    boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    assert adp.assign(boxes, np.array([0.9, 0.8]), img) == [0, 1]
    assert adp.assign(np.zeros((0, 4)), np.zeros(0), img) == []

    class _Det:
        def __init__(self, **kw):
            self.kwargs, self.data = kw, kw.get("data", {})

        @classmethod
        def empty(cls):
            return cls(xyxy=np.zeros((0, 4)), data={"det_idx": np.zeros(0, int)})

    class _ReBT:
        calls = 0

        def __init__(self, **_kw):
            pass

        def update_with_detections(self, det):
            _ReBT.calls += 1
            if len(det.kwargs["xyxy"]) == 0:
                return types.SimpleNamespace(tracker_id=None, data={})
            return types.SimpleNamespace(
                tracker_id=np.array([22, 11]), data={"det_idx": np.array([2, 1])}
            )

    monkeypatch.setitem(
        sys.modules,
        "supervision",
        types.SimpleNamespace(Detections=_Det, ByteTrack=_ReBT),
    )
    ra = SupervisionByteTrackAdapter(lost_track_buffer=60, frame_rate=5.0)
    assert ra.assign(np.zeros((3, 4)), np.array([0.2, 0.8, 0.9]), img) == [None, 11, 22]
    assert ra.assign(np.zeros((0, 4)), np.zeros(0), img) == [] and _ReBT.calls == 2


@pytest.mark.parametrize(
    ("det_inds", "track_ids", "expected"),
    [([2, 0, 1], [10, 11, 12], [11, 12, 10]), ([0, 2], [5, 7], [5, None, 7])],
)
def test_boxmot_adapter_maps_det_ind_and_unmatched(
    monkeypatch, det_inds, track_ids, expected
) -> None:
    _install_boxmot(monkeypatch, det_inds=det_inds, track_ids=track_ids)
    adp = BoxmotBotSortAdapter(lost_track_buffer=16, frame_rate=8.0)
    img = np.zeros((100, 100, 3), np.uint8)
    assert adp.assign(np.zeros((3, 4)), np.array([0.9, 0.8, 0.7]), img) == expected


def test_boxmot_empty_frame_and_make_tracker(monkeypatch) -> None:
    calls: list[int] = []
    cls = _install_boxmot(monkeypatch, det_inds=[], track_ids=[])
    orig = cls.update
    monkeypatch.setattr(
        cls, "update", lambda s, d, i: (calls.append(len(d)), orig(s, d, i))[1]
    )
    img = np.zeros((10, 10, 3), np.uint8)
    assert (
        BoxmotBotSortAdapter(16, 8.0).assign(np.zeros((0, 4)), np.zeros(0), img) == []
    )
    assert calls == [0]

    monkeypatch.setitem(sys.modules, "supervision", make_fake_supervision())
    bt = make_tracker("roboflow", "bytetrack", 8.0, "cpu")
    bs = make_tracker("boxmot", "botsort", 8.0, "cpu")
    assert isinstance(bt, SupervisionByteTrackAdapter)
    assert isinstance(bs, BoxmotBotSortAdapter) and bs.lost_track_buffer == 16
    with pytest.raises(ValueError, match="Unsupported tracker backend"):
        make_tracker("nonsense", "bytetrack", 8.0)


_REL = np.fromstring(
    "0.5 0.1 0.45 0.08 0.55 0.08 0.4 0.1 0.6 0.1 0.3 0.25 0.7 0.25 0.25 0.4 "
    "0.75 0.4 0.2 0.55 0.8 0.55 0.35 0.55 0.65 0.55 0.35 0.75 0.65 0.75 0.35 0.95 0.65 0.95",
    sep=" ",
    dtype=np.float32,
).reshape(17, 2)
PE, CE = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0])


def _kpts(x: float, y: float, h: float) -> np.ndarray:
    out = np.ones((17, 3), np.float32)
    out[:, 0], out[:, 1] = x + _REL[:, 0] * (h / 2), y + _REL[:, 1] * h
    return out


def _det(x: float, y: float, h: float, conf: float, emb: np.ndarray) -> dict:
    return {
        "box": np.array([x, y, x + h / 2, y + h], np.float32),
        "conf": conf,
        "kpts": _kpts(x, y, h),
        "emb": emb / np.linalg.norm(emb),
    }


def _p(x: float = 100, y: float = 100, h: float = 300, c: float = 0.9, e=PE) -> dict:
    return _det(x, y, h, c, e)


def _c(x: float = 500, y: float = 250, h: float = 140, c: float = 0.8, e=CE) -> dict:
    return _det(x, y, h, c, e)


def _frames(seq: list[list[dict]], fps: float = 6.0) -> list[FrameDetections]:
    return [
        FrameDetections(
            i,
            i / fps,
            np.array([d["box"] for d in ds], np.float32).reshape(-1, 4),
            np.array([d["conf"] for d in ds], np.float32),
            np.array([d["kpts"] for d in ds], np.float32).reshape(-1, 17, 3),
            np.array([d["emb"] for d in ds], np.float32).reshape(-1, 4),
        )
        for i, ds in enumerate(seq)
    ]


def _anc(
    fs: list[FrameDetections], i: int, p: int = 0, c: int = 1
) -> list[AnchorBoxes]:
    return [
        AnchorBoxes(fs[i].timestamp_s, tuple(fs[i].boxes[p]), tuple(fs[i].boxes[c]))
    ]


def test_kpt_similarity_dedup_and_tracklets() -> None:
    a = _kpts(0, 0, 200)
    assert keypoint_similarity(a, a, scale=200) > 0.99
    assert keypoint_similarity(a, _kpts(150, 0, 200), scale=200) < 0.1

    fr = _frames([[_p(), _c(160, 250, 140, 0.4), _p(104, 102, 296, 0.3)]])[0]
    assert sorted(dedup_frame(fr, AssocConfig()).tolist()) == [0, 1]

    seq = [[] if i == 4 else [_p(100 + i if i < 8 else 600)] for i in range(12)]
    tr = build_tracklets(_frames(seq), AssocConfig())
    assert sorted(len(t.frames) for t in tr) == [4, 7]


def test_associate_occlusion_blobs_and_no_anchors() -> None:
    seq = []
    for i in range(30):
        ds = [_p()] + ([] if 10 <= i < 16 else [_c(500 if i < 10 else 650, c=0.35)])
        seq.append(ds[::-1] if i % 2 else ds)
    fs = _frames(seq)
    out = associate_two_people(fs, _anc(fs, 2), AssocConfig())
    ch, pa = out[out["role"] == "child"], out[out["role"] == "parent"]
    assert len(pa) == 30 and (pa["x1"] < 200).all()
    assert set(ch["frame_idx"]) == set(range(10)) | set(range(16, 30))
    assert (ch["x1"] >= 400).all()

    rng = np.random.default_rng(0)
    f2 = _frames(
        [
            [_p(), _c(c=0.6)]
            + ([_det(800, 50, 100, 0.15, rng.normal(size=4))] if i % 5 == 0 else [])
            for i in range(40)
        ]
    )
    o2 = associate_two_people(f2, _anc(f2, 0), AssocConfig())
    assert (
        o2.groupby(["frame_idx", "role"]).size().max() == 1 and (o2["x1"] < 790).all()
    )

    o3 = associate_two_people(
        _frames([[_p(), _c()] for _ in range(20)]), [], AssocConfig()
    )
    p3 = o3[o3["role"] == "parent"]
    assert len(p3) == 20 and (p3["x1"] < 200).all()


def test_conflicting_anchors_gap_fill_and_identity_swap() -> None:
    fs = _frames([[_p(100 + i, e=PE if i < 7 else CE)] for i in range(24)])
    anc = [
        AnchorBoxes(fs[2].timestamp_s, tuple(fs[2].boxes[0]), (900, 0, 950, 50)),
        AnchorBoxes(fs[20].timestamp_s, (900, 0, 950, 50), tuple(fs[20].boxes[0])),
    ]
    o = associate_two_people(fs, anc, AssocConfig())
    roles = dict(zip(o["frame_idx"], o["role"]))
    assert all(roles[i] == "parent" for i in range(7))
    assert all(roles[i] == "child" for i in range(7, 24))

    gf = _frames(
        [[_p(), _c(500 + 2 * i, c=0.12 if 8 <= i < 12 else 0.7)] for i in range(20)]
    )
    go = associate_two_people(gf, _anc(gf, 0), AssocConfig(conf_min=0.05))
    assert set(go[go["role"] == "child"]["frame_idx"]) == set(range(20))

    sw = _frames(
        [
            (
                [_p(), _c(500, 180, 220, 0.9)]
                if i < 30
                else [_c(100, 180, 220, 0.9), _p(500)]
            )
            for i in range(60)
        ]
    )
    cfg = AssocConfig(change_window=6, change_threshold=7.0, anchor_force_s=None)
    so = associate_two_people(sw, _anc(sw, 5), cfg)
    pa = so[so["role"] == "parent"].set_index("frame_idx")
    assert (pa.loc[:24, "x1"] < 200).all() and (pa.loc[36:, "x1"] > 400).all()


def test_portal_anchors_tables_edge_cases_and_localization(monkeypatch) -> None:
    tracks = pd.DataFrame(
        {
            "frame_idx": [3, 3],
            "timestamp_s": [0.5, 0.5],
            "track_id": [0, 1],
            "bbox_x1": [0.0, 500.0],
            "bbox_y1": [0.0, 250.0],
            "bbox_x2": [150.0, 570.0],
            "bbox_y2": [300.0, 390.0],
        }
    )
    anc = anchors_from_portal_labels(
        [
            {"frame_idx": 3, "parent_track_id": 1, "child_track_id": 0},
            {"frame_idx": 9, "skipped": True},
            {"frame_idx": 3, "parent_track_id": None, "child_track_id": 1},
            {"frame_idx": 3, "parent_track_id": 0, "child_track_id": None},
        ],
        tracks,
    )
    assert len(anc) == 1 and anc[0].parent_box == (500.0, 250.0, 570.0, 390.0)

    fs = _frames([[_p(), _c()] for _ in range(5)])
    out = associate_two_people(fs, [], AssocConfig())
    tr, pose = assignment_to_tables(out, fs)
    assert list(tr["track_id"].unique()) == [0, 1] and len(pose) == len(tr) * 17
    assert set(pose["keypoint_name"]) == {f"kp_{k:03d}" for k in range(17)}
    assert summarize_assignment(out, n_frames=5, n_anchors=0)["frames_with_both"] == 5

    for empty_in in ([], _frames([[], [], []])):
        res = associate_two_people(empty_in, [], AssocConfig())
        assert res.empty and list(res.columns) == OUTPUT_COLUMNS

    f12 = _frames([[_p(100 + i)] for i in range(12)])
    assert len(associate_two_people(f12, _anc(f12, 5, 0, 0), AssocConfig())) > 0
    tr12 = build_tracklets(f12, AssocConfig())
    t12 = np.asarray([f.timestamp_s for f in f12])
    pcs, _, lbls = oa._split_conflicting(
        tr12, {0: [(5, "parent"), (5, "child"), (9, "child")]}, t12
    )
    assert len(pcs) >= 1 and lbls

    lf = _frames([[_p()] for _ in range(30)], fps=1.0)
    lp, forced = oa._localize_anchor_labels(
        build_tracklets(lf, AssocConfig(max_gap_s=2.0)),
        {0: [(2, "parent"), (27, "parent")]},
        np.asarray([f.timestamp_s for f in lf]),
        window_s=3.0,
    )
    ff = {x for i in forced for x in lp[i].frames}
    uf = {x for i, t in enumerate(lp) if i not in forced for x in t.frames}
    assert 2 in ff and 27 in ff and 15 in uf and 15 not in ff

    monkeypatch.setattr(
        oa, "_change_scores", lambda *a, **kw: (_ for _ in ()).throw(AssertionError())
    )
    assert (
        oa._split_at_identity_changes(tr12, AssocConfig(change_threshold=None)) is tr12
    )


def test_multi_prototype_knn_clutter_and_detcache(tmp_path: Path) -> None:
    p_back, cl_e = np.array([0.0, 0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])
    fs = _frames(
        [
            [_p(e=PE if i < 9 else p_back), _c(450, c=0.85)]
            + ([_det(750, 100, 260, 0.8, cl_e)] if i >= 2 else [])
            for i in range(18)
        ]
    )
    cam = make_camera_dir(
        tmp_path, n_frames=18, fps=6.0, image_size=(960, 500), with_jpegs=True
    )
    clutter = types.SimpleNamespace(
        score_clutter=lambda cs: np.array(
            [0.1 if c.shape[1] == 130 else 0.95 for c in cs], np.float32
        )
    )
    cfg = AssocConfig(proto_k=3, clutter_min_person_prob=0.5)
    out = associate_two_people(
        fs, [], cfg, clutter_backend=clutter, frames_dir=cam / "frames"
    )
    assert (out["x1"] < 700).all()

    torch = pytest.importorskip("torch")
    zreid = types.SimpleNamespace(
        input_shape=(32, 16),
        half=False,
        device="cpu",
        mean_array=torch.zeros(1, 3, 1, 1),
        std_array=torch.ones(1, 3, 1, 1),
        preprocess_fn=lambda _c, sh: np.zeros((*sh, 3), np.uint8),
        inference_preprocess=lambda x: x,
        forward=lambda x: torch.zeros((len(x), 8), dtype=torch.float32),
        inference_postprocess=lambda x: x.numpy(),
    )
    img, box = [np.zeros((100, 100, 3), np.uint8)], [
        np.array([[10, 10, 10, 10]], np.float32)
    ]
    feats = batch_reid_features(zreid, img, box)
    assert feats.shape == (1, 8) and np.isfinite(feats).all()

    cp = tmp_path / "detections.npz"
    DetCache(
        np.array([0]),
        np.array([0.0]),
        np.array([0, 1]),
        box[0],
        np.array([0.9], np.float32),
        np.zeros((1, 17, 3), np.float32),
        feats,
        (100, 100),
    ).save(cp)
    assert DetCache.load(cp).image_size == (100, 100)
    cp.unlink()
    assert not cp.exists()
