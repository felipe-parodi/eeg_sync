"""PR A regression tests for extra_person_windows contract, portal, and video_inference."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gaze_analysis.config import (
    ExclusionWindow,
    load_session_config,
    resolve_time_range,
)
from gaze_analysis.plotting import plot_gaze_convergence
from portal import app as portal_app
from portal.jobs import (
    ExclusionWindow as PortalExclusionWindow,
)
from portal.jobs import (
    PortalJobConfig,
    job_config_to_dict,
    write_session_config,
)
from portal.jobs import (
    SessionBlock as PortalSessionBlock,
)
from video_inference.detection_cache import DetCache, batch_reid_features
from video_inference.frames import extract_frames_ffmpeg
from video_inference.offline_assoc import (
    OUTPUT_COLUMNS,
    AnchorBoxes,
    AssocConfig,
    FrameDetections,
    Tracklet,
    _anchor_votes,
    _fit_size_model,
    _localize_anchor_labels,
    _split_conflicting,
    anchors_from_portal_labels,
    associate_two_people,
    build_tracklets,
)
from video_inference.pipeline import _payload_to_tracks_and_pose
from video_inference.rtmlib_runner import _bbox_from_keypoints_2d
from video_inference.sam3d_runner import (
    _patch_cpu_device_paths,
    _patch_estimator_device_transfers,
)
from video_inference.schema import (
    REQUIRED_POSE_COLUMNS,
    REQUIRED_TRACK_COLUMNS,
    validate_session_output,
)
from video_inference.topdown_refine import (
    _center_scale,
    decode_heatmaps,
    fuse_person_keypoints,
)
from video_inference.trackers import SupervisionByteTrackAdapter


def _make_frame(
    frame_idx: int,
    timestamp_s: float,
    boxes: list[list[float]],
    confs: list[float],
    embs: list[list[float]],
    window_name: str | None = None,
) -> FrameDetections:
    n = len(boxes)
    kpts = np.zeros((n, 17, 3), dtype=np.float32)
    for i, b in enumerate(boxes):
        cx = 0.5 * (b[0] + b[2])
        kpts[i, :, 0] = cx
        kpts[i, :, 1] = np.linspace(b[1], b[3], 17)
        kpts[i, :, 2] = 0.9
    emb_arr = (
        np.asarray(embs, dtype=np.float32).reshape(n, -1)
        if n
        else np.zeros((0, 4), dtype=np.float32)
    )
    if n:
        emb_arr = emb_arr / np.maximum(
            np.linalg.norm(emb_arr, axis=-1, keepdims=True), 1e-12
        )
    return FrameDetections(
        frame_idx=frame_idx,
        timestamp_s=timestamp_s,
        boxes=np.asarray(boxes, dtype=np.float32).reshape(n, 4),
        conf=np.asarray(confs, dtype=np.float32),
        keypoints=kpts,
        embeddings=emb_arr,
        window_name=window_name,
    )


# ---------------------------------------------------------------------------
# 1. End-to-end extra_person_windows contract & portal checks
# ---------------------------------------------------------------------------


def test_session_config_persists_input_blocks_and_extra_person_windows(
    tmp_path: Path,
) -> None:
    cfg = PortalJobConfig(
        job_id="job-ex",
        session_id="P900",
        video_a=tmp_path / "a.mp4",
        video_b=tmp_path / "b.mp4",
        job_dir=tmp_path / "job",
        output_root=tmp_path / "out",
        session_config_path=tmp_path / "job" / "session_config.json",
        blocks=[PortalSessionBlock(name="grocery_part1", start_s=10.0, end_s=50.0)],
        blocks_by_camera={
            "camera_a": [
                PortalSessionBlock(name="grocery_part1", start_s=10.0, end_s=50.0),
                PortalSessionBlock(name="grocery_part2", start_s=70.0, end_s=110.0),
            ],
            "camera_b": [
                PortalSessionBlock(name="grocery_part1", start_s=15.0, end_s=55.0),
            ],
        },
        input_blocks_by_camera={
            "camera_a": [PortalSessionBlock(name="grocery", start_s=10.0, end_s=110.0)],
            "camera_b": [PortalSessionBlock(name="grocery", start_s=15.0, end_s=55.0)],
        },
        extra_person_windows_by_camera={
            "camera_a": [
                PortalExclusionWindow(start_s=50.0, end_s=70.0, reason="RA entered")
            ],
            "camera_b": [],
        },
    )
    write_session_config(cfg)
    as_dict = job_config_to_dict(cfg)
    assert len(as_dict["extra_person_windows_by_camera"]["camera_a"]) == 1
    assert len(as_dict["input_blocks_by_camera"]["camera_a"]) == 1

    loaded = load_session_config(cfg.session_config_path)
    assert loaded.extra_person_windows_for_camera("camera_a") == [
        ExclusionWindow(start_s=50.0, end_s=70.0, reason="RA entered")
    ]
    assert loaded.extra_person_windows_for_camera("camera_b") == []
    assert loaded.input_blocks_for_camera("camera_a")[0].name == "grocery"

    # Per-camera resolve_time_range uses camera_b's clock when camera_id is passed.
    assert resolve_time_range(
        loaded, time_block="grocery_part1", camera_id="camera_a"
    ) == (
        10.0,
        50.0,
    )
    assert resolve_time_range(
        loaded, time_block="grocery_part1", camera_id="camera_b"
    ) == (
        15.0,
        55.0,
    )


def test_session_config_backward_compat_without_exclusions(tmp_path: Path) -> None:
    cfg_path = tmp_path / "legacy_session_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "session_id": "P001",
                "output_dir": str(tmp_path),
                "camera_mappings": [
                    {"camera_id": "camera_a", "parent_track_id": 0, "child_track_id": 1}
                ],
                "session_blocks": [{"name": "grocery", "start_s": 0.0, "end_s": 60.0}],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_session_config(cfg_path)
    assert loaded.extra_person_windows_for_camera("camera_a") == []
    assert loaded.input_blocks_for_camera("camera_a") == []


def test_portal_check_uploaded_video_lengths_rejects_out_of_range_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    fake_video = upload_dir / "a.mp4"
    fake_video.write_bytes(b"0" * 100)
    monkeypatch.setattr(
        portal_app,
        "validate_direct_chunked_upload",
        lambda **kwargs: fake_video,
    )
    monkeypatch.setattr(portal_app, "probe_video_duration", lambda *a, **k: 120.0)

    meta = {
        "videos": {
            "camera_a": {
                "original_filename": "a.mp4",
                "chunk_count": 1,
                "size_bytes": 100,
            }
        },
        "input_analysis_blocks_by_camera": {
            "camera_a": [{"name": "grocery", "start_s": 10.0, "end_s": 100.0}]
        },
        "extra_person_windows_by_camera": {
            "camera_a": [{"start_s": 50.0, "end_s": 200.0, "reason": "typo"}]
        },
    }
    with pytest.raises(ValueError, match="extra-person window 1 ends at"):
        portal_app.check_uploaded_video_lengths(upload_dir, meta)


def test_portal_init_empty_blocks_text_b_does_not_copy_camera_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    monkeypatch.setenv("PORTAL_PASSWORD", "test-password")
    monkeypatch.setenv("PORTAL_SECRET_KEY", "test-secret")
    monkeypatch.setattr(portal_app, "OUTPUT_ROOT", tmp_path / "out")
    monkeypatch.setattr(portal_app, "UPLOAD_ROOT", tmp_path / "uploads")
    monkeypatch.setattr(portal_app, "JOB_ROOT", tmp_path / "jobs")
    portal_app.SESSION_TOKENS.clear()
    portal_app.LOGIN_FAILURES.clear()

    client = TestClient(portal_app.app)
    token = portal_app.create_session_token()
    client.cookies.set("portal_session", token)
    csrf = portal_app.csrf_token_for_session(token)

    resp = client.post(
        "/uploads/init",
        data={
            "session_id": "P999",
            "video_a_name": "a.mp4",
            "video_a_size": "1000",
            "video_b_name": "b.mp4",
            "video_b_size": "1000",
            "blocks_text_a": "grocery,1:00,2:00",
            "blocks_text_b": "",
        },
        headers={"x-csrf-token": csrf},
    )
    assert resp.status_code == 400
    assert "Video B" in resp.json()["detail"]


def test_index_js_validates_exclusions_and_warns_asymmetry() -> None:
    js_path = (
        Path(__file__).resolve().parents[1] / "src" / "portal" / "static" / "index.js"
    )
    text = js_path.read_text(encoding="utf-8")
    assert "Does not overlap any" in text
    assert "Video B has none" in text
    assert "Video A has none" in text


# ---------------------------------------------------------------------------
# 2. video_inference/offline_assoc.py & detection_cache.py
# ---------------------------------------------------------------------------


def test_assoc_config_keeps_master_scientific_defaults() -> None:
    cfg = AssocConfig()
    assert cfg.app_scale == 10.0
    assert cfg.size_weight == 1.0


def test_split_conflicting_terminates_on_same_frame_conflict() -> None:
    tr = Tracklet(
        frames=[0, 1, 2, 3, 4],
        dets=[0, 0, 0, 0, 0],
        boxes=[np.array([0, 0, 50, 100], float)] * 5,
        confs=[0.9] * 5,
        embs=[np.array([1.0, 0.0, 0.0, 0.0])] * 5,
        last_t=4.0,
    )
    # Same-frame conflicting votes at frame 2 previously looped infinitely.
    out, labels = _split_conflicting([tr], {0: [(2, "parent"), (2, "child")]})
    assert len(out) == 1
    assert labels == {}

    # Distinct-frame conflict still splits cleanly.
    out2, labels2 = _split_conflicting([tr], {0: [(1, "parent"), (3, "child")]})
    assert len(out2) == 2
    assert set(labels2.values()) == {"parent", "child"}


def test_anchor_votes_enforces_one_to_one_matching() -> None:
    f0 = _make_frame(0, 1.0, [[0, 0, 100, 200]], [0.9], [[1, 0, 0, 0]])
    tr = Tracklet(
        frames=[0],
        dets=[0],
        boxes=[f0.boxes[0]],
        confs=[0.9],
        embs=[f0.embeddings[0]],
        last_t=1.0,
    )
    anchor = AnchorBoxes(
        timestamp_s=1.0,
        parent_box=(0, 0, 100, 200),
        child_box=(2, 2, 98, 198),
    )
    votes = _anchor_votes([f0], [tr], [anchor], AssocConfig())
    # Only ONE role can match the single detection in frame 0.
    assert len(votes.get(0, [])) == 1


def test_localize_anchor_labels_uses_interval_union_not_convex_hull() -> None:
    n = 100
    times = np.arange(n, dtype=float)
    tr = Tracklet(
        frames=list(range(n)),
        dets=[0] * n,
        boxes=[np.array([0, 0, 50, 100], float)] * n,
        confs=[0.9] * n,
        embs=[np.array([1.0, 0.0, 0.0, 0.0])] * n,
        last_t=float(n - 1),
    )
    pieces, forced = _localize_anchor_labels(
        [tr], {0: [(5, "parent"), (90, "parent")]}, times, window_s=5.0
    )
    # Should produce: [0..10] forced, [11..84] unforced, [85..95] forced, [96..99] unforced.
    assert len(pieces) == 4
    assert forced == {0: "parent", 2: "parent"}
    assert 50 in pieces[1].frames
    assert 1 not in forced


def test_associate_two_people_handles_empty_and_zero_detections() -> None:
    empty_out = associate_two_people([], [])
    assert list(empty_out.columns) == OUTPUT_COLUMNS
    assert empty_out.empty

    zero_frames = [_make_frame(i, float(i), [], [], []) for i in range(5)]
    zero_out = associate_two_people(zero_frames, [])
    assert list(zero_out.columns) == OUTPUT_COLUMNS
    assert zero_out.empty


def test_anchors_from_portal_labels_skips_null_track_ids() -> None:
    tracks = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 1.0,
                "track_id": 0,
                "bbox_x1": 0.0,
                "bbox_y1": 0.0,
                "bbox_x2": 50.0,
                "bbox_y2": 100.0,
            },
            {
                "frame_idx": 0,
                "timestamp_s": 1.0,
                "track_id": 1,
                "bbox_x1": 60.0,
                "bbox_y1": 20.0,
                "bbox_x2": 100.0,
                "bbox_y2": 100.0,
            },
        ]
    )
    labels = [
        {"frame_idx": 0, "parent_track_id": None, "child_track_id": 1},
        {"frame_idx": 0, "parent_track_id": 0, "child_track_id": None},
        {"frame_idx": 0, "parent_track_id": 0, "child_track_id": 1},
    ]
    anchors = anchors_from_portal_labels(labels, tracks)
    assert len(anchors) == 1


def test_fit_size_model_clamps_negative_slope() -> None:
    # Higher foot_y paired with smaller box height would produce a negative OLS slope.
    p_boxes = [
        np.array([0.0, 200.0 + i * 5.0 - (200.0 - i * 3.0), 50.0, 200.0 + i * 5.0])
        for i in range(25)
    ]
    c_boxes = [
        np.array([60.0, 200.0 + i * 5.0 - (100.0 - i * 1.5), 100.0, 200.0 + i * 5.0])
        for i in range(25)
    ]
    tr_p = Tracklet(
        frames=list(range(25)),
        dets=[0] * 25,
        boxes=p_boxes,
        confs=[0.9] * 25,
        embs=[np.array([1.0, 0.0])] * 25,
    )
    tr_c = Tracklet(
        frames=list(range(25)),
        dets=[1] * 25,
        boxes=c_boxes,
        confs=[0.9] * 25,
        embs=[np.array([0.0, 1.0])] * 25,
    )
    model = _fit_size_model([tr_p, tr_c], {0: "parent", 1: "child"})
    assert model is not None
    slope, a_p, a_c, sigma = model
    assert slope >= 0.0
    assert a_p > a_c
    assert sigma >= 0.1


def test_det_cache_roundtrip_window_names_and_legacy_load(tmp_path: Path) -> None:
    cache = DetCache(
        frame_idx=np.array([0, 1]),
        timestamp_s=np.array([10.0, 10.2]),
        offsets=np.array([0, 1, 2]),
        boxes=np.array([[0, 0, 50, 100], [0, 0, 50, 100]], dtype=np.float32),
        conf=np.array([0.9, 0.9], dtype=np.float32),
        keypoints=np.zeros((2, 17, 3), dtype=np.float32),
        embeddings=np.ones((2, 4), dtype=np.float32) * 0.5,
        image_size=(960, 540),
        window_names=np.array(["grocery_part1", "grocery_part2"]),
    )
    p = tmp_path / "det.npz"
    cache.save(p)
    loaded = DetCache.load(p)
    assert loaded.window_names is not None
    frames = loaded.to_frames()
    assert [f.window_name for f in frames] == ["grocery_part1", "grocery_part2"]

    # Tracklets must never bridge across different window_names even if dt <= 0.75s.
    tracklets = build_tracklets(frames, AssocConfig())
    assert len(tracklets) == 2

    # Legacy cache without window_names still loads cleanly.
    legacy = tmp_path / "legacy.npz"
    np.savez_compressed(
        legacy,
        frame_idx=cache.frame_idx,
        timestamp_s=cache.timestamp_s,
        offsets=cache.offsets,
        boxes=cache.boxes,
        conf=cache.conf,
        keypoints=cache.keypoints,
        embeddings=cache.embeddings,
        image_size=np.asarray(cache.image_size),
    )
    loaded_legacy = DetCache.load(legacy)
    assert loaded_legacy.window_names is None


def test_offline_assoc_never_bridges_exclusion_windows() -> None:
    frames = [
        _make_frame(
            0,
            10.0,
            [[0, 0, 50, 150], [100, 50, 140, 150]],
            [0.9, 0.9],
            [[1, 0, 0, 0], [0, 1, 0, 0]],
        ),
        _make_frame(
            1,
            10.5,
            [[0, 0, 50, 150], [100, 50, 140, 150]],
            [0.9, 0.9],
            [[1, 0, 0, 0], [0, 1, 0, 0]],
        ),
        _make_frame(
            2,
            11.0,
            [[0, 0, 50, 150], [100, 50, 140, 150]],
            [0.9, 0.9],
            [[1, 0, 0, 0], [0, 1, 0, 0]],
        ),
    ]
    # Exclusion spans (10.2, 10.8): frame 1 is inside, frames 0 and 2 must not link.
    tracklets = build_tracklets(frames, AssocConfig(), exclusion_windows=[(10.2, 10.8)])
    assert all(not (0 in tr.frames and 2 in tr.frames) for tr in tracklets)

    out = associate_two_people(frames, [], exclusion_windows=[(10.2, 10.8)])
    assert 1 not in set(out["frame_idx"].tolist())


def test_batch_reid_features_zero_norm_no_nan() -> None:
    torch = pytest.importorskip("torch")

    class _ZeroReid:
        input_shape = (16, 8)
        half = False
        device = "cpu"
        mean_array = torch.zeros(1, 3, 1, 1)
        std_array = torch.ones(1, 3, 1, 1)

        def preprocess_fn(self, crop, shape):
            return np.zeros((*shape, 3), dtype=np.uint8)

        def inference_preprocess(self, x):
            return x

        def forward(self, x):
            return torch.zeros((x.shape[0], 16), dtype=torch.float32)

        def inference_postprocess(self, x):
            return x.numpy()

    img = np.zeros((32, 32, 3), dtype=np.uint8)
    feats = batch_reid_features(
        _ZeroReid(), [img], [np.array([[10, 10, 10, 10]], float)]
    )
    assert feats.shape == (1, 16)
    assert np.all(np.isfinite(feats))


# ---------------------------------------------------------------------------
# 3. trackers, frames, pipeline, schema, topdown_refine, sam3d, rtmlib, plotting
# ---------------------------------------------------------------------------


def test_supervision_adapter_maps_det_idx_on_drop_and_reorder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Detections:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.data = kwargs.get("data", {})

        @classmethod
        def empty(cls):
            return cls(xyxy=np.zeros((0, 4)))

    class _ByteTrack:
        def __init__(self, **kwargs):
            self.empty_calls = 0

        def update_with_detections(self, det):
            if len(det.kwargs["xyxy"]) == 0:
                self.empty_calls += 1
                return types.SimpleNamespace(tracker_id=np.array([]), data={})
            # Drop det 0 and reverse det 2, det 1.
            return types.SimpleNamespace(
                tracker_id=np.array([7, 5]),
                data={"det_idx": np.array([2, 1])},
            )

    monkeypatch.setitem(
        sys.modules,
        "supervision",
        types.SimpleNamespace(Detections=_Detections, ByteTrack=_ByteTrack),
    )
    adapter = SupervisionByteTrackAdapter(lost_track_buffer=30, frame_rate=5.0)
    ids = adapter.assign(
        np.array([[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]], float),
        np.array([0.2, 0.9, 0.8], float),
        np.zeros((10, 10, 3), dtype=np.uint8),
    )
    assert ids == [None, 5, 7]
    assert adapter.assign(np.zeros((0, 4)), np.zeros((0,)), np.zeros((10, 10, 3))) == []
    assert adapter._tracker.empty_calls == 1


def test_full_video_extract_clears_stale_jpegs_on_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    # Pre-existing stale frames from an earlier higher-FPS run.
    for i in range(1, 6):
        (frames_dir / f"frame_{i:06d}.jpg").write_bytes(b"old")

    monkeypatch.setattr(
        "video_inference.frames.probe_source_frame_rate", lambda *a, **k: 10.0
    )

    def _fake_run(cmd, **kwargs):
        (frames_dir / "frame_000001.jpg").write_bytes(b"new")
        (frames_dir / "frame_000002.jpg").write_bytes(b"new")
        return types.SimpleNamespace(stderr="")

    monkeypatch.setattr("video_inference.frames.subprocess.run", _fake_run)
    res = extract_frames_ffmpeg(video, frames_dir, frame_rate=5.0, overwrite=True)
    assert len(res.frame_paths) == 2


def test_zero_detection_pipeline_writes_headers_and_schema_guards_empty(
    tmp_path: Path,
) -> None:
    tracks_df, pose_df = _payload_to_tracks_and_pose({"frames": []}, frame_rate=5.0)
    assert list(tracks_df.columns) == REQUIRED_TRACK_COLUMNS
    assert list(pose_df.columns) == REQUIRED_POSE_COLUMNS

    # Empty headerless CSV must return ValidationResult(is_valid=False), not crash.
    (tmp_path / "tracks_2d.csv").write_text("", encoding="utf-8")
    (tmp_path / "pose_3d.csv").write_text("", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "0.1.0",
                "session_id": "s",
                "source_videos": [
                    {"camera_id": "camera_a", "relative_path": "a.mp4", "fps": 5.0}
                ],
                "assumptions": {
                    "max_persons": 2,
                    "enforce_exact_person_count": False,
                    "id_policy": "offline_stable_ids_top_2",
                },
                "outputs": {"tracks_2d": "tracks_2d.csv", "pose_3d": "pose_3d.csv"},
            }
        ),
        encoding="utf-8",
    )
    result = validate_session_output(tmp_path)
    assert not result.is_valid
    assert any("empty" in err for err in result.errors)


def test_topdown_refine_dark_hessian_guard_and_area_oks_scale() -> None:
    torch = pytest.importorskip("torch")
    # Flat zero heatmap -> det == 0; must decode finite coordinates without NaN/Inf.
    heat = torch.zeros((1, 17, 64, 48), dtype=torch.float32)
    boxes = np.array([[10.0, 20.0, 110.0, 220.0]])
    kpts = decode_heatmaps(heat, boxes)
    assert np.all(np.isfinite(kpts))

    # Zero-area box does not divide by zero in _center_scale.
    _, scales = _center_scale(np.array([[10.0, 10.0, 10.0, 10.0]]))
    assert np.all(scales > 0)

    # Wide floor-play box: sqrt(w*h) scale accepts shift that 0.7*h rejects.
    student = np.zeros((17, 3), dtype=float)
    student[:, 0] = np.linspace(100, 300, 17)
    student[:, 1] = np.linspace(200, 240, 17)
    student[:, 2] = 0.9
    refined = student.copy()
    refined[:, :2] += 5.0
    _, used_area = fuse_person_keypoints(
        student, refined, box_height=40.0, box_width=200.0
    )
    _, used_h_only = fuse_person_keypoints(student, refined, box_height=40.0)
    assert used_area
    assert not used_h_only


def test_sam3d_ray_condition_non_square_shape_and_device_remap() -> None:
    torch = pytest.importorskip("torch")

    class _FakeModel:
        def get_ray_condition(self, batch):
            raise RuntimeError("unpatched")

    model = _FakeModel()
    _patch_cpu_device_paths(model)
    b, n, h, w = 1, 1, 24, 16
    batch = {
        "img": torch.zeros((b, n, 3, h, w), dtype=torch.float32),
        "affine_trans": torch.eye(3).view(1, 1, 3, 3).repeat(b, n, 1, 1),
        "cam_int": torch.eye(3).view(1, 3, 3).repeat(b, 1, 1),
    }
    rays = model.get_ray_condition(batch)
    assert tuple(rays.shape) == (b, n, 2, h, w)

    class _FakeMod:
        @staticmethod
        def recursive_to(batch, target_device):
            return target_device

    mod = _FakeMod()
    _patch_estimator_device_transfers("cpu", estimator_module=mod)
    assert mod.recursive_to({}, torch.device("cuda:0")) == "cpu"


def test_rtmlib_bbox_ignores_low_conf_zeros() -> None:
    kpts = np.array([[0.0, 0.0], [100.0, 100.0], [150.0, 200.0]])
    scores = np.array([0.05, 0.9, 0.8])
    bbox = _bbox_from_keypoints_2d(kpts, scores=scores, kpt_thr=0.3)
    assert bbox[0] > 50.0
    assert bbox[2] > bbox[0] and bbox[3] > bbox[1]


def test_plotting_convergence_ylabel_is_heatmap_overlap() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame({"timestamp_s": [0.0, 1.0], "gaze_convergence_score": [0.2, 0.4]})
    ax = plot_gaze_convergence(df, [])
    assert ax.get_ylabel() == "Heatmap Overlap"
    plt.close(ax.figure)


def test_build_session_report_step_passes_session_config(tmp_path: Path) -> None:
    from portal.jobs import PortalJobConfig, build_session_report_step

    cfg = PortalJobConfig(
        job_id="job_report",
        session_id="S1",
        output_root=tmp_path / "out",
        job_dir=tmp_path / "jobs" / "job_report",
        video_a=tmp_path / "a.mp4",
        video_b=None,
        session_config_path=tmp_path / "jobs" / "job_report" / "session_config.json",
        blocks=(),
    )
    step = build_session_report_step(cfg)
    assert "--session-config" in step.argv
    idx = step.argv.index("--session-config")
    assert step.argv[idx + 1] == str(cfg.session_config_path)
