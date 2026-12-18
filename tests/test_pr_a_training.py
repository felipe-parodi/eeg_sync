"""Regression tests for PR-A pose_training P0/P1 bugfixes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from pose_training import (
    bench,
    boxes,
    dataset,
    fuse_multi,
    pseudo_label,
    sampling,
    timing,
    train,
    verify,
)
from video_inference.detection_cache import DetCache

# ---------------------------------------------------------------------------
# 1. pseudo_label.py
# ---------------------------------------------------------------------------


def test_pseudo_label_default_max_persons_is_8() -> None:
    assert pseudo_label.PseudoLabelConfig().max_persons == 8
    args = pseudo_label.build_arg_parser().parse_args([])
    assert args.max_persons == 8


def test_pseudo_label_keeps_child_on_experimenter_walkin() -> None:
    cfg = pseudo_label.PseudoLabelConfig()
    # Parent (0.95), experimenter (0.90), child (0.60) in distinct boxes.
    boxes_xyxy = np.array(
        [[0, 0, 100, 300], [200, 0, 300, 300], [400, 100, 460, 220]], dtype=float
    )
    boxes_conf = np.array([0.95, 0.90, 0.60], dtype=float)
    kpts_xy = np.zeros((3, 17, 2), dtype=float)
    kpts_conf = np.ones((3, 17), dtype=float)
    persons = pseudo_label.extract_persons(
        boxes_xyxy, boxes_conf, kpts_xy, kpts_conf, max_persons=cfg.max_persons
    )
    assert len(persons) == 3
    assert [p["box_conf"] for p in persons] == [0.95, 0.90, 0.60]


def test_pseudo_label_flip_tta_survives_single_unreadable_frame(tmp_path: Path) -> None:
    good_img = tmp_path / "good.jpg"
    bad_img = tmp_path / "bad.jpg"
    cv2.imwrite(str(good_img), np.zeros((100, 100, 3), dtype=np.uint8))
    bad_img.write_bytes(b"not-an-image")

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "frame_path",
                "participant",
                "angle",
                "split",
                "source_video",
                "source_timestamp_s",
                "dhash",
            ],
        )
        writer.writeheader()
        for idx, path in enumerate((good_img, bad_img)):
            writer.writerow(
                {
                    "frame_path": str(path),
                    "participant": "P001",
                    "angle": "SHORT",
                    "split": "train",
                    "source_video": "P001_FULL_SHORT_compressed.mp4",
                    "source_timestamp_s": float(idx),
                    "dhash": 0,
                }
            )

    class _Boxes:
        def __init__(self) -> None:
            self.xyxy = np.array([[10.0, 10.0, 50.0, 90.0]])
            self.conf = np.array([0.8])

    class _Kpts:
        def __init__(self) -> None:
            self.xy = np.full((1, 17, 2), 20.0)
            self.conf = np.ones((1, 17))

    class _Result:
        orig_shape = (100, 100)
        boxes = _Boxes()
        keypoints = _Kpts()

    class _TrackingModel:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def __call__(self, inputs, **kwargs):  # noqa: ANN001
            self.batch_sizes.append(len(inputs))
            return [_Result() for _ in inputs]

    model = _TrackingModel()
    cfg = pseudo_label.PseudoLabelConfig(
        manifest_path=manifest,
        output_path=tmp_path / "out.json",
        tta=True,
        batch_size=2,
    )
    payload = pseudo_label.run_pseudo_labeling(cfg, model=model)
    assert len(payload["frames"]) == 2
    # First call: 2 paths; second call: 1 readable flipped image (not skipped!).
    assert model.batch_sizes == [2, 1]


# ---------------------------------------------------------------------------
# 2. dataset.py
# ---------------------------------------------------------------------------


def _make_person(
    bbox: list[float], box_conf: float, n_vis: int = 17, kpt_xy=(20.0, 40.0)
) -> dict:
    kpts = [
        [float(kpt_xy[0]), float(kpt_xy[1]), 0.9 if i < n_vis else 0.05]
        for i in range(17)
    ]
    return {"bbox_xyxy": bbox, "box_conf": box_conf, "keypoints": kpts}


def _make_frame(persons: list[dict], frame_path: str = "f.jpg", split: str = "train"):
    return {
        "frame_path": frame_path,
        "participant": "P001",
        "angle": "SHORT",
        "split": split,
        "source_video": "P001_FULL_SHORT_compressed.mp4",
        "source_timestamp_s": 1.0,
        "width": 100,
        "height": 200,
        "persons": persons,
    }


def test_dataset_preserves_occluded_child_and_drops_partial_poisoned_frame(
    tmp_path: Path,
) -> None:
    cfg = dataset.FilterConfig()
    assert cfg.min_visible_kpts == 5
    assert cfg.drop_partial_frames is True

    # Parent (17 kpts) + seated/occluded child (6 visible upper-body kpts): BOTH kept.
    parent = _make_person([10.0, 20.0, 40.0, 120.0], box_conf=0.9, n_vis=17)
    occluded_child = _make_person(
        [50.0, 60.0, 80.0, 140.0], box_conf=0.8, n_vis=6, kpt_xy=(65.0, 90.0)
    )
    kept_frame = dataset.filter_frame(_make_frame([parent, occluded_child]), cfg)
    assert len(kept_frame["persons"]) == 2
    child_vis = [kp[2] for kp in kept_frame["persons"][1]["keypoints"]]
    assert child_vis.count(2.0) == 6
    assert child_vis.count(0.0) == 11

    # Frame where child fails filtering (box_conf=0.4 < 0.5): whole frame dropped
    # instead of exporting parent alone with an unlabeled child in background.
    dropped_child = _make_person(
        [50.0, 60.0, 80.0, 140.0], box_conf=0.4, n_vis=17, kpt_xy=(65.0, 90.0)
    )
    poisoned = _make_frame([parent, dropped_child])
    assert dataset.filter_frame(poisoned, cfg)["persons"] == []

    # Verify export_dataset skips the poisoned frame as well.
    img = tmp_path / "f.jpg"
    cv2.imwrite(str(img), np.zeros((200, 100, 3), dtype=np.uint8))
    poisoned["frame_path"] = str(img)
    summary = dataset.export_dataset({"frames": [poisoned]}, tmp_path / "yolo", cfg)
    assert summary["train"]["frames"] == 0


def test_dataset_out_of_frame_keypoints_set_to_v0() -> None:
    cfg = dataset.FilterConfig(min_visible_kpts=1, kpt_bbox_margin_frac=0.5)
    # Box near image left edge; margin extends to x = -15, so (-5, 50) is inside
    # box+margin but outside the image [0, 100]. Must be demoted to v=0!
    person = {
        "bbox_xyxy": [0.0, 20.0, 30.0, 80.0],
        "box_conf": 0.9,
        "keypoints": [
            [-5.0, 50.0, 0.95],  # out of frame left
            [105.0, 50.0, 0.95],  # out of frame right
            [15.0, -2.0, 0.95],  # out of frame top
            [15.0, 205.0, 0.95],  # out of frame bottom
        ]
        + [[15.0, 50.0, 0.95] for _ in range(13)],
    }
    filtered = dataset.filter_frame(_make_frame([person]), cfg)
    assert len(filtered["persons"]) == 1
    for idx in range(4):
        assert filtered["persons"][0]["keypoints"][idx] == [0.0, 0.0, 0.0]

    # Direct to_yolo_label_lines guard also zeros out-of-frame v=2 keypoints.
    raw_frame = _make_frame(
        [
            {
                "bbox_xyxy": [0.0, 20.0, 30.0, 80.0],
                "box_conf": 0.9,
                "keypoints": [[-5.0, 50.0, 2.0]] + [[15.0, 50.0, 2.0]] * 16,
            }
        ]
    )
    parts = dataset.to_yolo_label_lines(raw_frame)[0].split()
    assert parts[5:8] == ["0.000000", "0.000000", "0"]


def test_dataset_export_clears_stale_splits_and_caches(tmp_path: Path) -> None:
    out_root = tmp_path / "yolo"
    (out_root / "images" / "train").mkdir(parents=True)
    (out_root / "labels" / "train").mkdir(parents=True)
    (out_root / "labels" / "val").mkdir(parents=True)

    stale_img = out_root / "images" / "train" / "old_frame.jpg"
    stale_lbl = out_root / "labels" / "train" / "old_frame.txt"
    stale_cache_tr = out_root / "labels" / "train.cache"
    stale_cache_va = out_root / "labels" / "val.cache"
    for path in (stale_img, stale_lbl, stale_cache_tr, stale_cache_va):
        path.write_text("stale", encoding="utf-8")

    fresh_img = tmp_path / "fresh.jpg"
    cv2.imwrite(str(fresh_img), np.zeros((200, 100, 3), dtype=np.uint8))
    frame = _make_frame([_make_person([10.0, 20.0, 40.0, 120.0], 0.9)], str(fresh_img))
    summary = dataset.export_dataset(
        {"frames": [frame]}, out_root, dataset.FilterConfig()
    )

    assert summary["train"]["frames"] == 1
    assert not stale_img.exists()
    assert not stale_lbl.exists()
    assert not stale_cache_tr.exists()
    assert not stale_cache_va.exists()
    assert (out_root / "images" / "train" / "fresh.jpg").exists()


# ---------------------------------------------------------------------------
# 3. boxes.py
# ---------------------------------------------------------------------------


def test_boxes_default_disables_raw_ioa_lap_suppression() -> None:
    # Child box completely inside parent box (IoA=1.0, IoU=0.15 < 0.6).
    person_boxes = np.array([[0, 0, 100, 300], [20, 40, 70, 130]], dtype=float)
    confs = np.array([0.95, 0.75], dtype=float)
    iou, ioa = boxes.box_iou_ioa(person_boxes[1], person_boxes[0])
    assert iou < 0.6 and ioa == pytest.approx(1.0)

    # Default call keeps lap-sitting child.
    kept_default = boxes.clean_detection_boxes(person_boxes, confs)
    assert kept_default == [0, 1]

    # Explicit ioa_thr remains backward-compatible.
    kept_opt_in = boxes.clean_detection_boxes(person_boxes, confs, ioa_thr=0.7)
    assert kept_opt_in == [0]


# ---------------------------------------------------------------------------
# 4. sampling.py
# ---------------------------------------------------------------------------


def test_sampling_sample_sessions_is_participant_disjoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = []
    for pid in ("P001", "P002", "P003", "P004", "P005", "P006"):
        for cam, cid in (("SHORT", "camera_a"), ("TALL", "camera_b")):
            vid = tmp_path / f"{pid}_FULL_{cam}_compressed.mp4"
            vid.write_bytes(b"")
            sessions.append(
                timing.SessionTiming(
                    participant_id=pid,
                    camera=cam,
                    camera_id=cid,
                    video_path=vid,
                    windows=[timing.TimeWindow("grocery", 0.0, 20.0)],
                )
            )

    def _fake_extract(
        video, timestamp_s, out_path, ffmpeg_bin="ffmpeg", jpeg_quality=2
    ):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), np.zeros((32, 32, 3), dtype=np.uint8))
        return True

    monkeypatch.setattr(sampling, "extract_frame", _fake_extract)

    cfg = sampling.SamplingConfig(
        video_dir=tmp_path,
        output_dir=tmp_path / "out",
        sample_fps=0.1,
        max_frames_per_video=2,
        dedup_mode="none",
        n_test_participants=2,
        n_val_participants=1,
        workers=1,
        seed=42,
    )
    manifest = sampling.sample_sessions(sessions, cfg)
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))

    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for row in rows:
        by_split[row["split"]].add(row["participant"])
    assert len(by_split["test"]) == 2
    assert len(by_split["val"]) == 1
    assert len(by_split["train"]) == 3
    assert by_split["train"].isdisjoint(by_split["val"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["val"].isdisjoint(by_split["test"])


def test_sampling_one_video_honors_dedup_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vid = tmp_path / "P001_FULL_SHORT_compressed.mp4"
    vid.write_bytes(b"")
    meta = sampling.parse_video_name(vid.name)

    monkeypatch.setattr(sampling, "ffprobe_duration", lambda v, b: 20.0)

    def _fake_extract(
        video, timestamp_s, out_path, ffmpeg_bin="ffmpeg", jpeg_quality=2
    ):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Identical image every time -> identical dhash.
        cv2.imwrite(str(out_path), np.zeros((32, 32, 3), dtype=np.uint8))
        return True

    monkeypatch.setattr(sampling, "extract_frame", _fake_extract)

    cfg_none = sampling.SamplingConfig(
        video_dir=tmp_path,
        output_dir=tmp_path / "out_none",
        sample_fps=0.2,
        max_frames_per_video=4,
        dedup_mode="none",
    )
    rows_none = sampling._sample_one_video(vid, meta, "train", cfg_none)
    assert len(rows_none) == 4

    cfg_global = sampling.SamplingConfig(
        video_dir=tmp_path,
        output_dir=tmp_path / "out_global",
        sample_fps=0.2,
        max_frames_per_video=4,
        dedup_mode="global",
    )
    rows_global = sampling._sample_one_video(vid, meta, "train", cfg_global)
    assert len(rows_global) == 1


# ---------------------------------------------------------------------------
# 5. train.py
# ---------------------------------------------------------------------------


def test_train_student_passes_explicit_adamw_optimizer(tmp_path: Path) -> None:
    class _Trainer:
        def __init__(self, save_dir: Path) -> None:
            self.save_dir = save_dir

    class _Model:
        def __init__(self, save_dir: Path) -> None:
            self.save_dir = save_dir
            self.kwargs: dict | None = None

        def train(self, **kwargs):  # noqa: ANN003
            self.kwargs = kwargs
            return _Trainer(self.save_dir)

    model = _Model(tmp_path / "run")
    cfg = train.TrainConfig(
        data_yaml=tmp_path / "data.yaml", project=tmp_path, augment=False
    )
    train.train_student(cfg, model=model)
    assert model.kwargs is not None
    assert model.kwargs["optimizer"] == "AdamW"
    assert model.kwargs["lr0"] == 0.001

    args = train.build_arg_parser().parse_args([])
    assert args.optimizer == "AdamW"


def test_train_albumentations_safe_gaussnoise_and_downscale() -> None:
    A = pytest.importorskip("albumentations")  # noqa: N806

    transforms = train.augmentation_transforms()
    gauss = [t for t in transforms if isinstance(t, A.GaussNoise)]
    down = [t for t in transforms if isinstance(t, A.Downscale)]
    assert len(gauss) == 1
    assert gauss[0].std_range == (0.01, 0.05)
    assert len(down) == 1
    assert down[0].interpolation_pair == {
        "downscale": cv2.INTER_AREA,
        "upscale": cv2.INTER_LINEAR,
    }
    assert down[0].scale_range[0] >= 0.4


# ---------------------------------------------------------------------------
# 6. verify.py
# ---------------------------------------------------------------------------


def test_verify_build_defaults_to_test_split() -> None:
    args = verify.build_arg_parser().parse_args(
        ["build", "--weights-a", "a.pt", "--weights-b", "b.pt"]
    )
    assert args.split == "test"

    rows = [
        {
            "frame_path": "tr.jpg",
            "participant": "P001",
            "angle": "SHORT",
            "split": "train",
        },
        {
            "frame_path": "te.jpg",
            "participant": "P002",
            "angle": "SHORT",
            "split": "test",
        },
    ]
    only_test = verify.filter_manifest_rows(rows)
    assert [r["frame_path"] for r in only_test] == ["te.jpg"]
    assert len(verify.filter_manifest_rows(rows, split="all")) == 2

    with pytest.raises(ValueError, match="split='test'"):
        verify.filter_manifest_rows([rows[0]], split="test")


# ---------------------------------------------------------------------------
# 7. timing.py
# ---------------------------------------------------------------------------


def test_timing_extra_person_matches_experimenter_ra_third_person() -> None:
    for note in (
        "Extra Person 10:00-11:00",
        "Experimenter enters 10:00-11:00",
        "RA in frame 10:00-11:00",
        "3rd person visible 10:00-11:00",
        "third person walks through 10:00-11:00",
    ):
        ex = timing.extra_person_exclusions(note)
        assert [(e.start_s, e.end_s) for e in ex] == [(600, 660)], note

    # Word-boundary check: "camera" contains "ra" and must NOT match!
    assert timing.extra_person_exclusions("Camera cut off 10:00-11:00") == []


def test_timing_hhmmss_and_note_cut_ignores_exclusion_range() -> None:
    assert timing.parse_mmss("1:05:30") == 3930
    assert timing.parse_mmss("102:15") == 6135

    row = {
        "participant_id": "P010",
        "camera": "SHORT",
        "grocery_start": "10:00",
        "grocery_end": None,
        "storybook_start": None,
        "storybook_end": None,
        "notes": "Experimenter 12:00-13:00; video stops at 25:00",
    }
    session = timing.build_sessions([row])[0]
    assert session.windows[0].end_s == 25 * 60
    assert [(e.start_s, e.end_s) for e in session.exclusions] == [(12 * 60, 13 * 60)]


# ---------------------------------------------------------------------------
# 8. fuse_multi.py
# ---------------------------------------------------------------------------


def test_fuse_multi_hungarian_avoids_first_match_swap() -> None:
    def _p(box: list[float], conf: float) -> dict:
        return {
            "bbox_xyxy": box,
            "box_conf": conf,
            "keypoints": [[50.0, 50.0, conf] for _ in range(17)],
        }

    # Overlapping parent & child boxes: IoU(parent, child) = 0.56 >= 0.4!
    parent_box = [0.0, 0.0, 100.0, 200.0]
    child_box = [10.0, 50.0, 90.0, 190.0]
    assert fuse_multi.box_iou(parent_box, child_box) >= 0.4

    # Teacher 1 sees [parent, child]; Teacher 2 sees ONLY child (higher conf).
    # First-match greedy would merge Teacher 2's child into the parent cluster!
    t1 = [_p(parent_box, 0.95), _p(child_box, 0.80)]
    t2 = [_p(child_box, 0.92)]
    clusters = fuse_multi.cluster_persons([t1, t2], match_iou=0.4)
    assert len(clusters) == 2
    # Parent cluster has [t1_parent, None]; child cluster has [t1_child, t2_child].
    assert clusters[0][0]["bbox_xyxy"] == parent_box
    assert clusters[0][1] is None
    assert clusters[1][0]["bbox_xyxy"] == child_box
    assert clusters[1][1]["bbox_xyxy"] == child_box


def test_fuse_multi_confidence_scaling_and_tie_breaking() -> None:
    cfg = fuse_multi.FuseMultiConfig(agree_boost=1.1, disagree_conf=0.5)

    # 4-teacher 2-vs-2 split: cluster A (low conf) listed first, cluster B (high conf) second.
    cands = [
        [10.0, 10.0, 0.4],
        [10.5, 10.0, 0.4],
        [90.0, 90.0, 0.9],
        [90.5, 90.0, 0.9],
    ]
    voted = fuse_multi.vote_keypoint(cands, agree_dist=5.0, cfg=cfg)
    # Must pick the higher-confidence cluster (near 90) and penalize (not boost) the 2-vs-2 tie.
    assert abs(voted[0] - 90.25) < 0.5
    assert voted[2] == pytest.approx(0.9 * cfg.disagree_conf)

    # Unclipped >1.0 heatmap scores are clipped to 1.0; occluded RTMPose box_conf (0.3)
    # does not dilute YOLO's 0.90 detector box_conf.
    t_yolo = {
        "bbox_xyxy": [0.0, 0.0, 100.0, 200.0],
        "box_conf": 0.90,
        "keypoints": [[50.0, 50.0, 0.90]] * 17,
    }
    t_rtm = {
        "bbox_xyxy": [0.0, 0.0, 100.0, 200.0],
        "box_conf": 0.30,
        "keypoints": [[50.0, 50.0, 1.25]] * 17,
    }
    fused = fuse_multi.fuse_cluster([t_yolo, t_rtm], cfg)
    assert fused["box_conf"] == pytest.approx(0.90)
    assert fused["keypoints"][0][2] <= 1.0


# ---------------------------------------------------------------------------
# 9. bench.py
# ---------------------------------------------------------------------------


def _assign_df(
    rows: list[tuple[int, float, str, tuple[float, float, float, float]]],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "frame_idx": f,
                "timestamp_s": t,
                "role": r,
                "x1": b[0],
                "y1": b[1],
                "x2": b[2],
                "y2": b[3],
            }
            for f, t, r, b in rows
        ]
    )


def test_bench_role_flips_skips_inter_block_gap_and_catches_short_occlusion() -> None:
    p, c = (0, 0, 10, 10), (100, 0, 110, 10)
    # Block 1 (t=0.0..0.4): normal roles. Block 2 (t=300.0..300.4): swapped at boundary
    # across a 300s inter-block gap with consecutive frame_idx 2 -> 3. Must NOT be a flip!
    rows = [
        (0, 0.0, "parent", p),
        (0, 0.0, "child", c),
        (1, 0.2, "parent", p),
        (1, 0.2, "child", c),
        (2, 0.4, "parent", p),
        (2, 0.4, "child", c),
        (3, 300.0, "parent", c),
        (3, 300.0, "child", p),
        (4, 300.2, "parent", c),
        (4, 300.2, "child", p),
        (5, 300.4, "parent", c),
        (5, 300.4, "child", p),
    ]
    assert bench.role_flips_per_min(_assign_df(rows)) == 0.0

    # Short 1-frame occlusion gap (frame_idx 1 -> 3, dt=0.4s <= 1.0s) with swap IS caught.
    occ_rows = [
        (0, 0.0, "parent", p),
        (0, 0.0, "child", c),
        (1, 0.2, "parent", p),
        (1, 0.2, "child", c),
        (3, 0.6, "parent", c),
        (3, 0.6, "child", p),
    ]
    flips = bench.role_flips_per_min(_assign_df(occ_rows))
    # 1 swap over 0.2 + 0.4 = 0.6s -> 100 flips/min.
    assert flips == pytest.approx(1.0 / (0.6 / 60.0))


def test_bench_masks_extra_person_windows_and_caches_per_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build two synthetic cameras with analysis_blocks + extra_person_windows.
    cameras = []
    cache_dir = tmp_path / "cache"
    for sid in ("S1", "S2"):
        job_dir = tmp_path / "jobs" / sid
        cam_dir = tmp_path / "out" / sid / "camera_a"
        (job_dir / "anchors" / "camera_a").mkdir(parents=True)
        (cam_dir / "frames").mkdir(parents=True)

        # Analysis block [10, 20], extra person exclusion [14, 16].
        # Cache has timestamps: 5.0 (outside block), 12.0 (valid), 15.0 (excluded), 18.0 (valid).
        (job_dir / "submission_metadata.json").write_text(
            json.dumps(
                {
                    "session_id": sid,
                    "analysis_blocks_by_camera": {
                        "camera_a": [
                            {"name": "grocery", "start_s": 10.0, "end_s": 20.0}
                        ]
                    },
                    "extra_person_windows_by_camera": {
                        "camera_a": [{"start_s": 14.0, "end_s": 16.0}]
                    },
                }
            ),
            encoding="utf-8",
        )
        (job_dir / "anchors" / "camera_a" / "manifest.json").write_text(
            "[]", encoding="utf-8"
        )
        (job_dir / "anchors" / "camera_a" / "anchors.json").write_text(
            "[]", encoding="utf-8"
        )

        cam = bench.BenchCamera(sid, "camera_a", cam_dir, job_dir)
        cameras.append(cam)

        cache = DetCache(
            frame_idx=np.array([0, 1, 2, 3]),
            timestamp_s=np.array([5.0, 12.0, 15.0, 18.0]),
            offsets=np.array([0, 1, 2, 3, 4]),
            boxes=np.tile(np.array([[0, 0, 10, 10]], dtype=np.float32), (4, 1)),
            conf=np.array([0.9, 0.9, 0.9, 0.9], dtype=np.float32),
            keypoints=np.zeros((4, 17, 3), dtype=np.float32),
            embeddings=np.ones((4, 4), dtype=np.float32),
            image_size=(960, 540),
        )
        cache.save(cache_dir / f"{cam.key}.npz")

    seen_timestamps: list[list[float]] = []

    def _dummy_variant(cache: DetCache, fit) -> pd.DataFrame:  # noqa: ANN001
        seen_timestamps.append(cache.timestamp_s.tolist())
        rows = []
        for f, t in zip(cache.frame_idx, cache.timestamp_s):
            rows.append((int(f), float(t), "parent", (0, 0, 10, 10)))
            rows.append((int(f), float(t), "child", (20, 20, 30, 30)))
        return _assign_df(rows)

    monkeypatch.setitem(bench.VARIANTS, "v1", _dummy_variant)
    monkeypatch.setitem(bench.VARIANTS, "v2", _dummy_variant)
    monkeypatch.setitem(bench.VARIANTS, "v3", _dummy_variant)

    load_calls = 0
    real_load = DetCache.load

    def _counting_load(path: Path) -> DetCache:
        nonlocal load_calls
        load_calls += 1
        return real_load(path)

    monkeypatch.setattr(DetCache, "load", staticmethod(_counting_load))

    rows = bench.evaluate_cameras(cameras, ["v1", "v2", "v3"], cache_dir=cache_dir)
    assert len(rows) == 6
    # Camera-outer loop: 2 cameras x 3 variants -> DetCache.load called ONLY 2 times!
    assert load_calls == 2
    # Every variant saw ONLY valid in-block, non-excluded timestamps [12.0, 18.0].
    assert all(ts == [12.0, 18.0] for ts in seen_timestamps)
    assert all(r["two_person_rate"] == pytest.approx(1.0) for r in rows)
