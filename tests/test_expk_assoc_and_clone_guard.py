"""Pure-CPU tests for Exp K PR C: offline_assoc accuracy/speedups & interpolate clone guard."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from video_analysis.interpolate import (
    InterpolationConfig,
    _assign_frame_indices,
    interpolate_camera_outputs,
    interpolate_pose_3d,
    interpolate_tracks_2d,
)
from video_inference.detection_cache import DetCache
from video_inference.offline_assoc import (
    AnchorBoxes,
    AssocConfig,
    FrameDetections,
    Tracklet,
    _apply_siglip2_to_frames,
    _localize_anchor_labels,
    _select_tracklet_clutter_samples,
    associate_two_people,
    build_arg_parser,
    build_tracklets,
    dedup_frame,
)
from video_inference.offline_assoc import (
    main as assoc_main,
)


def _block_heavy_ml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure tests pass purely on CPU with torch/transformers/safetensors blocked."""
    for mod in ("torch", "transformers", "safetensors"):
        monkeypatch.setitem(sys.modules, mod, None)


def _person_kpts(
    x: float,
    y: float,
    h: float,
    *,
    nose_xy: tuple[float, float] | None = None,
    nose_conf: float = 0.9,
    conf: float = 0.9,
) -> np.ndarray:
    w = h / 2.0
    rel = np.array(
        [
            [0.5, 0.10],
            [0.45, 0.08],
            [0.55, 0.08],
            [0.40, 0.10],
            [0.60, 0.10],
            [0.30, 0.25],
            [0.70, 0.25],
            [0.25, 0.40],
            [0.75, 0.40],
            [0.20, 0.55],
            [0.80, 0.55],
            [0.35, 0.55],
            [0.65, 0.55],
            [0.35, 0.75],
            [0.65, 0.75],
            [0.35, 0.95],
            [0.65, 0.95],
        ],
        dtype=np.float32,
    )
    out = np.full((17, 3), conf, dtype=np.float32)
    out[:, 0] = x + rel[:, 0] * w
    out[:, 1] = y + rel[:, 1] * h
    if nose_xy is not None:
        out[0, 0] = nose_xy[0]
        out[0, 1] = nose_xy[1]
    out[0, 2] = nose_conf
    return out


def _unit(v: list[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    return arr / (float(np.linalg.norm(arr)) + 1e-12)


PARENT_EMB = _unit([1.0, 0.0, 0.0, 0.0])
CHILD_EMB = _unit([0.0, 1.0, 0.0, 0.0])
CLUTTER_EMB = _unit([0.0, 0.0, 1.0, 0.0])


def _make_frames(
    per_frame: list[list[dict]],
    *,
    fps: float = 5.0,
    start_s: float = 0.0,
    window_name: str | None = None,
) -> list[FrameDetections]:
    frames: list[FrameDetections] = []
    for idx, dets in enumerate(per_frame):
        t = start_s + idx / fps
        if dets:
            boxes = np.asarray([d["box"] for d in dets], dtype=np.float32)
            confs = np.asarray([d["conf"] for d in dets], dtype=np.float32)
            kpts = np.asarray([d["kpts"] for d in dets], dtype=np.float32)
            embs = np.asarray([d["emb"] for d in dets], dtype=np.float32)
            clutter = (
                np.asarray([d["clutter"] for d in dets], dtype=np.float32)
                if all("clutter" in d for d in dets)
                else None
            )
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            confs = np.zeros((0,), dtype=np.float32)
            kpts = np.zeros((0, 17, 3), dtype=np.float32)
            embs = np.zeros((0, 4), dtype=np.float32)
            clutter = None
        frames.append(
            FrameDetections(
                frame_idx=idx,
                timestamp_s=t,
                boxes=boxes,
                conf=confs,
                keypoints=kpts,
                embeddings=embs,
                clutter_scores=clutter,
                window_name=window_name,
            )
        )
    return frames


# ---------------------------------------------------------------------------
# Fix 1: Unbroken-tracklet anchor propagation (no +-10 s chop swap)
# ---------------------------------------------------------------------------


def test_unbroken_tracklet_anchor_propagates_without_10s_chop_swap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces 1012v4/camA: an anchor at t=25 s on continuous 5 fps tracklets
    must NOT slice the unbroken tracklets at t=15 s and allow a role swap.
    """
    _block_heavy_ml(monkeypatch)
    fps = 5.0
    n_frames = 200  # 40 s at 5 fps; anchor at t=30 s -> old +-10 s boundary at t=20 s!
    # Make child's tracklet longer and slightly more parent-like before t=20 s
    # (simulating 1012v4/camA where chopping at 1048 s let parent jump 220 px to
    # steal the longer child tracklet).
    per_frame: list[list[dict]] = []
    # Embeddings: slightly ambiguous early, clear around anchor, continuous throughout.
    ambig_child = _unit([0.65, 0.76, 0.0, 0.0])
    ambig_parent = _unit([0.80, 0.60, 0.0, 0.0])
    for i in range(n_frames):
        dets = []
        # Child: unbroken for all 200 frames (0..40 s) on the right (x=500)
        dets.append(
            {
                "box": [500.0, 180.0, 590.0, 360.0],
                "conf": 0.90,
                "kpts": _person_kpts(500.0, 180.0, 180.0),
                "emb": ambig_child,
            }
        )
        # Parent: unbroken from frame 75..199 (15..40 s) on the left (x=100),
        # shorter before the old 20 s chop boundary (only 25 frames vs child's 100!).
        if i >= 75:
            dets.append(
                {
                    "box": [100.0, 120.0, 210.0, 340.0],
                    "conf": 0.90,
                    "kpts": _person_kpts(100.0, 120.0, 220.0),
                    "emb": ambig_parent,
                }
            )
        per_frame.append(dets)

    frames = _make_frames(per_frame, fps=fps)
    anchor_f = 150  # t = 30.0 s (so t - 10 s = 20.0 s = frame 100)
    anchors = [
        AnchorBoxes(
            timestamp_s=frames[anchor_f].timestamp_s,
            parent_box=tuple(frames[anchor_f].boxes[1]),
            child_box=tuple(frames[anchor_f].boxes[0]),
        )
    ]

    # Direct check on _localize_anchor_labels: neither unbroken tracklet is chopped!
    tracklets = build_tracklets(frames, AssocConfig())
    assert len(tracklets) == 2
    times = np.asarray([f.timestamp_s for f in frames], dtype=float)
    votes = {0: [(anchor_f, "child")], 1: [(anchor_f, "parent")]}
    pieces, forced = _localize_anchor_labels(
        tracklets, votes, times, window_s=10.0, frames=frames
    )
    assert len(pieces) == 2
    assert forced == {0: "child", 1: "parent"}

    # End-to-end association: zero swap before t=20 s!
    out = associate_two_people(frames, anchors, AssocConfig(anchor_force_s=10.0))
    parent = out[out["role"] == "parent"]
    child = out[out["role"] == "child"]
    assert len(parent) == n_frames - 75
    assert (parent["x1"] < 200.0).all()
    assert len(child) == n_frames
    assert (child["x1"] > 450.0).all()


def test_localize_anchor_labels_still_stops_at_real_internal_appearance_break(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a tracklet DOES contain an internal appearance hop, the anchor does
    NOT propagate across the break.
    """
    _block_heavy_ml(monkeypatch)
    n = 120  # 24 s at 5 fps
    times = np.arange(n, dtype=float) * 0.2
    embs = [PARENT_EMB if i < 60 else CHILD_EMB for i in range(n)]
    tr = Tracklet(
        frames=list(range(n)),
        dets=[0] * n,
        boxes=[np.array([100.0, 100.0, 200.0, 300.0], float)] * n,
        confs=[0.9] * n,
        embs=embs,
        last_t=float(times[-1]),
    )
    # Anchor at frame 40 (t=8.0 s); +-10 s would reach t=18.0 s (frame 90),
    # crossing the real hop at frame 60 (t=12.0 s). Must stop at frame 60!
    pieces, forced = _localize_anchor_labels(
        [tr], {0: [(40, "parent")]}, times, window_s=10.0
    )
    forced_frames = {
        pos
        for idx, role in forced.items()
        if role == "parent"
        for pos in pieces[idx].frames
    }
    assert 40 in forced_frames
    assert all(pos < 60 for pos in forced_frames)
    assert 60 not in forced_frames
    assert 90 not in forced_frames


# ---------------------------------------------------------------------------
# Fix 2: Symmetric joint-order solve & capped negative seated evidence
# ---------------------------------------------------------------------------


def test_symmetric_solve_prevents_seated_storybook_role_inversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces 1011v4/camA storybook inversion: after a tall standing grocery
    block, both people sit down (smaller boxes, both negative against standing
    model) with ZERO storybook anchors. Adult seated tracklet must stay parent!
    """
    _block_heavy_ml(monkeypatch)
    fps = 5.0
    n_grocery = 60  # 12 s standing
    n_story = 120  # 24 s seated (gap of 20 s between blocks -> separate tracklets)
    frames: list[FrameDetections] = []

    # Standing grocery: parent h=300 (x=100), child h=150 (x=500)
    for i in range(n_grocery):
        dx = 6.0 * np.sin(i * 0.3)
        frames.append(
            FrameDetections(
                frame_idx=i,
                timestamp_s=i / fps,
                boxes=np.array(
                    [
                        [100 + dx, 60, 220 + dx, 360],  # h=300
                        [500 - dx, 210, 580 - dx, 360],  # h=150
                    ],
                    dtype=np.float32,
                ),
                conf=np.array([0.92, 0.88], dtype=np.float32),
                keypoints=np.stack(
                    [
                        _person_kpts(100 + dx, 60, 300),
                        _person_kpts(500 - dx, 210, 150),
                    ]
                ),
                embeddings=np.stack([PARENT_EMB, CHILD_EMB]),
                window_name="grocery",
            )
        )

    # Seated storybook (NO storybook anchors!):
    # Adult seated h=180 (much smaller than standing 300!), slightly shifted appearance;
    # Child seated h=130, visible on 50 of the 120 frames (co-occurring with adult).
    seated_adult_emb = _unit([0.45, 0.89, 0.0, 0.0])  # closer to child proto!
    seated_child_emb = _unit([0.10, 0.995, 0.0, 0.0])
    base_t = 40.0
    for j in range(n_story):
        fidx = n_grocery + j
        dx = 4.0 * np.sin(j * 0.25)
        boxes_list = [[140 + dx, 180, 240 + dx, 360]]  # seated adult h=180
        confs_list = [0.90]
        kpts_list = [_person_kpts(140 + dx, 180, 180)]
        embs_list = [seated_adult_emb]
        if 20 <= j < 70:  # child visible for 50 frames alongside seated adult
            boxes_list.append([320 - dx, 230, 390 - dx, 360])  # seated child h=130
            confs_list.append(0.88)
            kpts_list.append(_person_kpts(320 - dx, 230, 130))
            embs_list.append(seated_child_emb)
        frames.append(
            FrameDetections(
                frame_idx=fidx,
                timestamp_s=base_t + j / fps,
                boxes=np.asarray(boxes_list, dtype=np.float32),
                conf=np.asarray(confs_list, dtype=np.float32),
                keypoints=np.stack(kpts_list),
                embeddings=np.stack(embs_list),
                window_name="storybook",
            )
        )

    # Anchor ONLY in grocery (0 storybook anchors, matching 1011v4/camA!).
    anchors = [
        AnchorBoxes(
            timestamp_s=frames[10].timestamp_s,
            parent_box=tuple(frames[10].boxes[0]),
            child_box=tuple(frames[10].boxes[1]),
        )
    ]
    out = associate_two_people(frames, anchors, AssocConfig())
    story = out[out["timestamp_s"] >= base_t]
    story_parent = story[story["role"] == "parent"]
    story_child = story[story["role"] == "child"]

    # Seated adult (x ~ 140) MUST be assigned parent for all 120 storybook frames!
    assert len(story_parent) == n_story
    assert (story_parent["x1"] < 200.0).all()
    # Seated child (x ~ 320) MUST be assigned child!
    assert len(story_child) == 50
    assert (story_child["x1"] > 280.0).all()


def test_symmetric_solve_beats_parent_first_greedy_when_child_is_much_longer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When an unanchored child tracklet is much longer than an overlapping
    parent tracklet, symmetric (child-first vs parent-first) DP avoids parent
    greedily stealing the child tracklet.
    """
    _block_heavy_ml(monkeypatch)
    fps = 5.0
    frames: list[FrameDetections] = []
    # Anchor block (frames 0..29): establish clean prototypes.
    for i in range(30):
        frames.append(
            FrameDetections(
                frame_idx=i,
                timestamp_s=i / fps,
                boxes=np.array(
                    [[80, 60, 180, 340], [500, 180, 580, 340]], dtype=np.float32
                ),
                conf=np.array([0.9, 0.9], dtype=np.float32),
                keypoints=np.stack(
                    [_person_kpts(80, 60, 280), _person_kpts(500, 180, 160)]
                ),
                embeddings=np.stack([PARENT_EMB, CHILD_EMB]),
                window_name="block1",
            )
        )
    # Second block (no anchors): child visible for 120 frames (30..149),
    # parent only briefly visible for 12 frames (80..91) with overlapping time.
    base_t = 30.0
    for j in range(120):
        fidx = 30 + j
        boxes_l = [[520, 180, 600, 340]]
        confs_l = [0.9]
        kpts_l = [_person_kpts(520, 180, 160)]
        embs_l = [CHILD_EMB]
        if 50 <= j < 62:
            boxes_l.append([90, 60, 190, 340])
            confs_l.append(0.9)
            kpts_l.append(_person_kpts(90, 60, 280))
            embs_l.append(PARENT_EMB)
        frames.append(
            FrameDetections(
                frame_idx=fidx,
                timestamp_s=base_t + j / fps,
                boxes=np.asarray(boxes_l, dtype=np.float32),
                conf=np.asarray(confs_l, dtype=np.float32),
                keypoints=np.stack(kpts_l),
                embeddings=np.stack(embs_l),
                window_name="block2",
            )
        )

    anchors = [
        AnchorBoxes(
            timestamp_s=frames[5].timestamp_s,
            parent_box=tuple(frames[5].boxes[0]),
            child_box=tuple(frames[5].boxes[1]),
        )
    ]
    out = associate_two_people(frames, anchors, AssocConfig())
    b2 = out[out["timestamp_s"] >= base_t]
    b2_child = b2[b2["role"] == "child"]
    b2_parent = b2[b2["role"] == "parent"]
    assert len(b2_child) == 120
    assert (b2_child["x1"] > 450.0).all()
    assert len(b2_parent) == 12
    assert (b2_parent["x1"] < 200.0).all()


# ---------------------------------------------------------------------------
# Fix 3: Static foam wall-pillar rejection (fragmented conf=0.55 & anchor guard)
# ---------------------------------------------------------------------------


def test_static_wall_pillar_fragmented_conf_055_and_anchor_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces 1019v4/camA: static foam wall column [534,0,718,468] at
    conf=0.55 fragmented into <10 s bursts MUST be rejected — even when a
    human anchor mistakenly clicks the foam pillar!
    """
    _block_heavy_ml(monkeypatch)
    fps = 5.0
    n_frames = 100  # 20 s
    per_frame: list[list[dict]] = []
    # Foam pillar appears in three 3.6 s bursts (each < 10 s static_min_s):
    # frames 0..18, 30..48, 60..78 -> total span = 15.6 s >= 10 s!
    pillar_box = [534.0, 0.0, 718.0, 468.0]
    for i in range(n_frames):
        dx_p = 8.0 * np.sin(i * 0.25)
        dx_c = 7.0 * np.cos(i * 0.30)
        dets = [
            {
                "box": [80.0 + dx_p, 80.0, 200.0 + dx_p, 380.0],
                "conf": 0.90,
                "kpts": _person_kpts(80.0 + dx_p, 80.0, 300.0),
                "emb": PARENT_EMB,
            },
            {
                "box": [260.0 + dx_c, 210.0, 330.0 + dx_c, 360.0],
                "conf": 0.85,
                "kpts": _person_kpts(260.0 + dx_c, 210.0, 150.0),
                "emb": CHILD_EMB,
            },
        ]
        if (0 <= i <= 18) or (30 <= i <= 48) or (60 <= i <= 78):
            dets.append(
                {
                    "box": pillar_box,
                    "conf": 0.55,
                    "kpts": np.zeros((17, 3), dtype=np.float32),
                    "emb": CLUTTER_EMB,
                }
            )
        per_frame.append(dets)

    frames = _make_frames(per_frame, fps=fps)
    # Bad anchor at frame 10: human clicked parent correctly, but clicked the
    # static foam pillar [534,0,718,468] as "child"!
    anchors = [
        AnchorBoxes(
            timestamp_s=frames[10].timestamp_s,
            parent_box=tuple(frames[10].boxes[0]),
            child_box=tuple(pillar_box),
        )
    ]

    cfg = AssocConfig()
    assert cfg.static_max_conf == pytest.approx(0.65)
    out = associate_two_people(frames, anchors, cfg)
    # The foam wall pillar (x1 == 534) MUST NEVER appear in parent OR child!
    assert (out["x1"] < 500.0).all()
    parent = out[out["role"] == "parent"]
    child = out[out["role"] == "child"]
    assert len(parent) == n_frames
    assert len(child) == n_frames
    assert (parent["x1"] < 150.0).all()
    assert (child["x1"] > 200.0).all()


def test_real_seated_human_at_conf_055_is_not_falsely_rejected_as_static(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real seated humans (conf ~ 0.55–0.64) have small breathing/leaning motion
    (center std ~ 1.2–2.0% of height) and MUST NOT be falsely dropped by the
    tightened static wall-pillar filter (regression guard for 1017v4/1018v4/1011v4).
    """
    _block_heavy_ml(monkeypatch)
    fps = 5.0
    n_frames = 100  # 20 s (>= 10 s static_min_s)
    per_frame: list[list[dict]] = []
    for i in range(n_frames):
        # Parent moves noticeably; child sits quietly with subtle ~3 px sway
        # on a 160 px box (std/h ~ 0.013, step/h ~ 0.005).
        dx_p = 10.0 * np.sin(i * 0.25)
        dx_c = 3.0 * np.sin(i * 0.35)
        dy_c = 2.0 * np.cos(i * 0.20)
        per_frame.append(
            [
                {
                    "box": [80.0 + dx_p, 80.0, 200.0 + dx_p, 380.0],
                    "conf": 0.90,
                    "kpts": _person_kpts(80.0 + dx_p, 80.0, 300.0),
                    "emb": PARENT_EMB,
                },
                {
                    "box": [
                        300.0 + dx_c,
                        200.0 + dy_c,
                        380.0 + dx_c,
                        360.0 + dy_c,
                    ],
                    "conf": 0.55,
                    "kpts": _person_kpts(300.0 + dx_c, 200.0 + dy_c, 160.0),
                    "emb": CHILD_EMB,
                },
            ]
        )
    frames = _make_frames(per_frame, fps=fps)
    out = associate_two_people(frames, [], AssocConfig())
    assert len(out[out["role"] == "parent"]) == n_frames
    assert len(out[out["role"] == "child"]) == n_frames


# ---------------------------------------------------------------------------
# Fix 4: ReID similarity dedup + distinct-head protection
# ---------------------------------------------------------------------------


def test_dedup_frame_reid_closeup_suppression_and_distinct_head_protection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 4:
    1) Shifted close-up adult duplicate (IoU >= 0.50 & ReID cos >= 0.85) is
       suppressed to the higher-conf box (fixing 1018v4/camA collapse).
    2) Two distinct-head people (d_nose >= 20 px, both noses conf >= 0.40) are
       protected from false OKS / torso_iou / ReID dedup (fixing 1017v4/camA).
    """
    _block_heavy_ml(monkeypatch)
    cfg = AssocConfig()

    # 1. Close-up adult duplicate: IoU ~ 0.54 (in [0.50, 0.65)), ReID cos ~ 0.96 >= 0.85,
    #    noses low-conf (0.10) or within 5 px -> MUST drop lower-conf duplicate!
    box_a = np.array([100.0, 50.0, 500.0, 480.0], dtype=np.float32)  # 400x430
    box_b = np.array(
        [210.0, 55.0, 600.0, 485.0], dtype=np.float32
    )  # shifted -> IoU ~ 0.55
    emb_a = _unit([1.0, 0.0, 0.0, 0.0])
    emb_b = _unit([0.96, 0.28, 0.0, 0.0])  # cos = 0.96 >= 0.85
    kps_low_nose = np.zeros((2, 17, 3), dtype=np.float32)
    f_reid_dup = FrameDetections(
        frame_idx=0,
        timestamp_s=0.0,
        boxes=np.stack([box_a, box_b]),
        conf=np.array([0.91, 0.62], dtype=np.float32),
        keypoints=kps_low_nose,
        embeddings=np.stack([emb_a, emb_b]),
    )
    assert dedup_frame(f_reid_dup, cfg).tolist() == [0]

    # Control: same IoU (~0.55) with DIFFERENT ReID embeddings (cos = 0.0) -> keep BOTH!
    f_diff_reid = FrameDetections(
        frame_idx=1,
        timestamp_s=0.2,
        boxes=np.stack([box_a, box_b]),
        conf=np.array([0.91, 0.62], dtype=np.float32),
        keypoints=kps_low_nose,
        embeddings=np.stack([PARENT_EMB, CHILD_EMB]),
    )
    assert sorted(dedup_frame(f_diff_reid, cfg).tolist()) == [0, 1]

    # 2. Distinct-head protection (1017v4/camA): overlapping boxes (IoU ~ 0.70)
    #    with nearly identical torso/body keypoints (high OKS > 0.5 & close torso center)
    #    and even high ReID cos, BUT two confident noses 32 px apart (>= 20 px, conf >= 0.40)
    #    MUST BOTH SURVIVE!
    kps_p = _person_kpts(100.0, 80.0, 300.0, nose_xy=(175.0, 110.0), nose_conf=0.85)
    kps_c = kps_p.copy()
    kps_c[0] = [207.0, 110.0, 0.72]  # d_nose = 32 px >= 20 px, both conf >= 0.40!
    f_distinct_heads = FrameDetections(
        frame_idx=2,
        timestamp_s=0.4,
        boxes=np.array(
            [[100.0, 80.0, 320.0, 400.0], [130.0, 95.0, 330.0, 395.0]],
            dtype=np.float32,
        ),  # IoU ~ 0.73 <= 0.80
        conf=np.array([0.92, 0.68], dtype=np.float32),
        keypoints=np.stack([kps_p, kps_c]),
        embeddings=np.stack([emb_a, emb_b]),
    )
    assert sorted(dedup_frame(f_distinct_heads, cfg).tolist()) == [0, 1]

    # Control: if one nose is low-confidence (< 0.40), same-person duplicate IS dropped!
    kps_c_low = kps_c.copy()
    kps_c_low[0, 2] = 0.25  # < 0.40
    f_low_nose = FrameDetections(
        frame_idx=3,
        timestamp_s=0.6,
        boxes=f_distinct_heads.boxes,
        conf=f_distinct_heads.conf,
        keypoints=np.stack([kps_p, kps_c_low]),
        embeddings=f_distinct_heads.embeddings,
    )
    assert dedup_frame(f_low_nose, cfg).tolist() == [0]


# ---------------------------------------------------------------------------
# Speedup 2: --device CLI flag, tracklet-subsampled batched SigLIP 2 & running_emb cache
# ---------------------------------------------------------------------------


def test_running_emb_cache_matches_uncached_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cached Tracklet.running_emb() matches exact np.mean(embs[-n:]) across >150 steps."""
    _block_heavy_ml(monkeypatch)
    rng = np.random.default_rng(42)
    tr = Tracklet()
    for i in range(160):
        emb = rng.normal(size=16).astype(np.float32)
        emb /= np.linalg.norm(emb)
        tr.add(
            pos=i,
            det=0,
            box=np.array([0.0, 0.0, 50.0, 100.0], dtype=np.float32),
            conf=0.9,
            emb=emb,
            t=i * 0.2,
        )
        got = tr.running_emb(5)
        ref = np.mean(np.asarray(tr.embs[-5:], dtype=np.float64), axis=0)
        ref = ref / (np.linalg.norm(ref) + 1e-12)
        np.testing.assert_allclose(got, ref, atol=1e-6)
        # Repeat call with no new add() returns exact cached object.
        assert tr.running_emb(5) is got


def test_cli_device_flag_and_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """offline_assoc CLI exposes --device (default auto) & --max-clutter-crops-per-tracklet
    and forwards --device into _apply_siglip2_to_frames cleanly on CPU.
    """
    _block_heavy_ml(monkeypatch)
    parser = build_arg_parser()
    defaults = parser.parse_args(["--camera-dir", str(tmp_path)])
    assert defaults.device == "auto"
    assert defaults.max_clutter_crops_per_tracklet == 9

    parsed = parser.parse_args(
        [
            "--camera-dir",
            str(tmp_path),
            "--device",
            "cuda:1",
            "--siglip2-clutter-gate",
            "--max-clutter-crops-per-tracklet",
            "7",
        ]
    )
    assert parsed.device == "cuda:1"
    assert parsed.max_clutter_crops_per_tracklet == 7

    # End-to-end main() invocation verifying device forwarding without torch.
    cam_dir = tmp_path / "camera_b"
    (cam_dir / "intermediate").mkdir(parents=True)
    (cam_dir / "frames").mkdir(parents=True)
    cache = DetCache(
        frame_idx=np.array([0, 1], dtype=np.int64),
        timestamp_s=np.array([0.0, 0.2], dtype=np.float64),
        offsets=np.array([0, 1, 2], dtype=np.int64),
        boxes=np.array([[10, 10, 60, 110], [12, 10, 62, 110]], dtype=np.float32),
        conf=np.array([0.9, 0.9], dtype=np.float32),
        keypoints=np.zeros((2, 17, 3), dtype=np.float32),
        embeddings=np.tile(PARENT_EMB, (2, 1)),
        image_size=(640, 480),
    )
    cache.save(cam_dir / "intermediate" / "detections.npz")

    captured: dict = {}

    def _fake_apply(frames, frames_dir, **kwargs):
        captured["device"] = kwargs.get("device")
        captured["max_crops"] = kwargs.get("max_clutter_crops_per_tracklet")
        captured["compute_clutter"] = kwargs.get("compute_clutter")
        for f in frames:
            f.clutter_scores = np.full(len(f.boxes), 0.95, dtype=np.float32)

    import video_inference.offline_assoc as oa

    monkeypatch.setattr(oa, "_apply_siglip2_to_frames", _fake_apply)
    assoc_main(
        [
            "--camera-dir",
            str(cam_dir),
            "--siglip2-clutter-gate",
            "--device",
            "cuda:1",
            "--max-clutter-crops-per-tracklet",
            "7",
        ]
    )
    assert captured == {
        "device": "cuda:1",
        "max_crops": 7,
        "compute_clutter": True,
    }
    assert (cam_dir / "tracks_2d_filtered.csv").exists()


def test_siglip2_tracklet_subsampling_and_batched_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tracklet-subsampled clutter scoring decodes/scores <= 9 evenly spaced
    frames per tracklet in batched calls (batch_size=32), while 0 scores all frames.
    """
    _block_heavy_ml(monkeypatch)
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir(parents=True)

    n_frames = 50
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    idx_rows = []
    per_frame: list[list[dict]] = []
    for i in range(n_frames):
        name = f"frame_{i:06d}.jpg"
        cv2.imwrite(str(frames_dir / name), img)
        idx_rows.append({"frame_idx": i, "timestamp_s": i * 0.2, "image_name": name})
        # Tracklet 0: real parent (x=10), Tracklet 1: clutter (x=40)
        per_frame.append(
            [
                {
                    "box": [5.0, 5.0, 25.0, 55.0],
                    "conf": 0.90,
                    "kpts": _person_kpts(5.0, 5.0, 50.0),
                    "emb": PARENT_EMB,
                },
                {
                    "box": [35.0, 5.0, 55.0, 55.0],
                    "conf": 0.75,
                    "kpts": np.zeros((17, 3), dtype=np.float32),
                    "emb": CLUTTER_EMB,
                },
            ]
        )
    pd.DataFrame(idx_rows).to_csv(frames_dir / "frame_index.csv", index=False)

    class _FakeSigLIPBackend:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int, int]] = []  # (n_imgs, n_boxes, batch_size)

        def score_crops(self, images_bgr, boxes, *, pad_frac=0.10, batch_size=32):
            total_boxes = sum(len(b) for b in boxes)
            self.calls.append((len(images_bgr), total_boxes, int(batch_size)))
            p_bank = []
            embs = []
            for fb in boxes:
                for b in fb:
                    # Left box (x1 < 20) is real human (0.95); right box is clutter (0.05)
                    p_bank.append(0.95 if float(b[0]) < 20.0 else 0.05)
                    embs.append(PARENT_EMB if float(b[0]) < 20.0 else CLUTTER_EMB)
            return types.SimpleNamespace(
                p_person_bank=np.asarray(p_bank, dtype=np.float32),
                embeddings=np.asarray(embs, dtype=np.float32).reshape(-1, 4),
            )

    # 1. Default subsampled path (max_clutter_crops_per_tracklet=9):
    frames_sub = _make_frames(per_frame, fps=5.0)
    fake_sub = _FakeSigLIPBackend()
    _apply_siglip2_to_frames(
        frames_sub,
        frames_dir,
        reid_model="osnet",
        compute_clutter=True,
        max_clutter_crops_per_tracklet=9,
        batch_size=32,
        num_workers=4,
        backend=fake_sub,
    )
    # Only 1 batched call covering 9 unique frames (18 crops total instead of 100)!
    assert len(fake_sub.calls) == 1
    n_imgs, n_crops, bs = fake_sub.calls[0]
    assert n_imgs == 9
    assert n_crops == 18
    assert bs == 32
    # Median propagated cleanly across all 50 frames -> clutter tracklet purged!
    out_sub = associate_two_people(
        frames_sub, [], AssocConfig(siglip2_clutter_gate=True, clutter_bank_thr=0.25)
    )
    assert set(out_sub["det_index"].tolist()) == {0}
    assert len(out_sub) == n_frames

    # Verify helper directly on uneven lengths too.
    tr_short = Tracklet(frames=[0, 1, 2], dets=[0, 0, 0])
    tr_long = Tracklet(frames=list(range(100)), dets=[1] * 100)
    per_f, samples = _select_tracklet_clutter_samples([tr_short, tr_long], 9)
    assert len(samples[0]) == 3
    assert len(samples[1]) == 9
    assert samples[1][0] == (0, 1) and samples[1][-1] == (99, 1)
    assert len(per_f) <= 12

    # 2. Full-frame mode (max_clutter_crops_per_tracklet=0): scores all 50 frames
    #    in batched chunks (NOT 50 single-frame calls!).
    frames_full = _make_frames(per_frame, fps=5.0)
    fake_full = _FakeSigLIPBackend()
    _apply_siglip2_to_frames(
        frames_full,
        frames_dir,
        reid_model="osnet",
        compute_clutter=True,
        max_clutter_crops_per_tracklet=0,
        batch_size=32,
        num_workers=4,
        backend=fake_full,
    )
    assert len(fake_full.calls) == 2  # 32 + 18 frames, NOT 50 batch-1 calls
    assert sum(c[0] for c in fake_full.calls) == n_frames
    assert sum(c[1] for c in fake_full.calls) == 2 * n_frames
    assert all(c[2] == 32 for c in fake_full.calls)


# ---------------------------------------------------------------------------
# Requirement 3: interpolate.py cross-track ghost-twin clone guard & vectorization
# ---------------------------------------------------------------------------


def test_interpolate_cross_track_clone_guard_and_observed_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cross-track IoU >= 0.70 suppresses interpolated ghost-twin boxes AND
    propagates removal to pose_3d, while leaving observed close-contact boxes
    100% untouched.
    """
    _block_heavy_ml(monkeypatch)
    cam_dir = tmp_path / "camera_a"
    (cam_dir / "frames").mkdir(parents=True)

    # 5 frames at 5 fps: t = 0.0, 0.2, 0.4, 0.6, 0.8
    # - Frame 0 (t=0.0): BOTH observed, well separated.
    # - Frame 1 (t=0.2): Track 0 OBSERVED at [100, 100, 200, 300];
    #                    Track 1 MISSING -> interpolates to [101, 100, 201, 300]
    #                    (IoU ~ 0.98 >= 0.70 ghost-twin clone -> SUPPRESS Track 1!).
    # - Frame 2 (t=0.4): BOTH OBSERVED in tight hug [100, 100, 200, 300] &
    #                    [102, 101, 202, 301] (IoU ~ 0.95, both observed -> KEEP BOTH!).
    # - Frame 3 (t=0.6): Track 0 OBSERVED at [100, 100, 200, 300];
    #                    Track 1 MISSING -> interpolates to [210, 100, 310, 300]
    #                    (IoU = 0.0 < 0.70 -> KEEP Track 1!).
    # - Frame 4 (t=0.8): BOTH observed, well separated.
    times = [0.0, 0.2, 0.4, 0.6, 0.8]
    pd.DataFrame(
        {
            "frame_idx": list(range(5)),
            "timestamp_s": times,
            "image_name": [f"frame_{i:06d}.jpg" for i in range(5)],
            "window_name": ["storybook"] * 5,
        }
    ).to_csv(cam_dir / "frames" / "frame_index.csv", index=False)

    tracks_rows = [
        # Track 0 (parent): observed on all 5 frames at [100, 100, 200, 300]
        *[
            {
                "frame_idx": i,
                "timestamp_s": times[i],
                "track_id": 0,
                "track_label": "parent",
                "bbox_x1": 100.0,
                "bbox_y1": 100.0,
                "bbox_x2": 200.0,
                "bbox_y2": 300.0,
                "track_confidence": 0.92,
            }
            for i in range(5)
        ],
        # Track 1 (child): observed at f=0, f=2, f=4; missing at f=1 and f=3
        {
            "frame_idx": 0,
            "timestamp_s": 0.0,
            "track_id": 1,
            "track_label": "child",
            "bbox_x1": 100.0,
            "bbox_y1": 100.0,
            "bbox_x2": 200.0,
            "bbox_y2": 300.0,
            "track_confidence": 0.85,
        },
        {
            "frame_idx": 2,
            "timestamp_s": 0.4,
            "track_id": 1,
            "track_label": "child",
            "bbox_x1": 102.0,
            "bbox_y1": 101.0,
            "bbox_x2": 202.0,
            "bbox_y2": 301.0,
            "track_confidence": 0.86,
        },
        {
            "frame_idx": 4,
            "timestamp_s": 0.8,
            "track_id": 1,
            "track_label": "child",
            "bbox_x1": 318.0,
            "bbox_y1": 100.0,
            "bbox_x2": 418.0,
            "bbox_y2": 300.0,
            "track_confidence": 0.88,
        },
    ]
    tracks_df = pd.DataFrame(tracks_rows)
    tracks_df.to_csv(cam_dir / "tracks_2d.csv", index=False)

    pose_rows = []
    for row in tracks_rows:
        for kp in ("kp_000", "kp_005", "kp_006"):
            pose_rows.append(
                {
                    "frame_idx": row["frame_idx"],
                    "timestamp_s": row["timestamp_s"],
                    "track_id": row["track_id"],
                    "track_label": row["track_label"],
                    "keypoint_name": kp,
                    "x_m": row["bbox_x1"] + 50.0,
                    "y_m": row["bbox_y1"] + 50.0,
                    "z_m": 0.0,
                    "keypoint_confidence": 0.9,
                }
            )
    pd.DataFrame(pose_rows).to_csv(cam_dir / "pose_3d.csv", index=False)

    summary = interpolate_camera_outputs(
        InterpolationConfig(
            camera_dir=str(cam_dir), target_fps=5.0, max_gap_seconds=1.0
        )
    )
    tr_out = pd.read_csv(cam_dir / "tracks_2d_interpolated.csv")
    po_out = pd.read_csv(cam_dir / "pose_3d_interpolated.csv")

    assert summary["clones_suppressed"] == 1
    tr_pairs = set(zip(tr_out["frame_idx"], tr_out["track_id"]))
    po_pairs = set(zip(po_out["frame_idx"], po_out["track_id"]))
    assert tr_pairs == po_pairs

    # Frame 1: Track 1 ghost-twin clone (IoU ~ 0.98) MUST be suppressed in BOTH CSVs!
    assert (1, 0) in tr_pairs
    assert (1, 1) not in tr_pairs
    assert (1, 1) not in po_pairs

    # Frame 2: Observed close-contact hug (IoU ~ 0.95) MUST stay 100% untouched!
    assert (2, 0) in tr_pairs and (2, 1) in tr_pairs
    assert (2, 0) in po_pairs and (2, 1) in po_pairs

    # Frame 3: Interpolated Track 1 at midpoint x ~ 210 (IoU = 0.0 < 0.70) MUST stay!
    assert (3, 0) in tr_pairs and (3, 1) in tr_pairs
    assert bool(
        tr_out[(tr_out["frame_idx"] == 3) & (tr_out["track_id"] == 1)][
            "interpolated"
        ].iloc[0]
    )

    # Also check summary JSON file written cleanly.
    summary_json = json.loads(
        (cam_dir / "interpolation_summary.json").read_text(encoding="utf-8")
    )
    assert summary_json["clones_suppressed"] == 1


def test_interpolate_two_interpolated_tracks_keeps_higher_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When two interpolated boxes overlap >= 0.70 on a frame with no observed box,
    keep the higher-confidence interpolated box and drop the lower-confidence clone.
    """
    _block_heavy_ml(monkeypatch)
    # Track 0 (conf 0.9) and Track 1 (conf 0.4) both missing at t=0.2 and
    # linearly interpolate onto the exact same box [100, 100, 200, 300].
    tracks_df = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": 0,
                "track_label": "parent",
                "bbox_x1": 100.0,
                "bbox_y1": 100.0,
                "bbox_x2": 200.0,
                "bbox_y2": 300.0,
                "track_confidence": 0.9,
            },
            {
                "frame_idx": 2,
                "timestamp_s": 0.4,
                "track_id": 0,
                "track_label": "parent",
                "bbox_x1": 100.0,
                "bbox_y1": 100.0,
                "bbox_x2": 200.0,
                "bbox_y2": 300.0,
                "track_confidence": 0.9,
            },
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": 1,
                "track_label": "child",
                "bbox_x1": 50.0,
                "bbox_y1": 100.0,
                "bbox_x2": 150.0,
                "bbox_y2": 300.0,
                "track_confidence": 0.4,
            },
            {
                "frame_idx": 2,
                "timestamp_s": 0.4,
                "track_id": 1,
                "track_label": "child",
                "bbox_x1": 150.0,
                "bbox_y1": 100.0,
                "bbox_x2": 250.0,
                "bbox_y2": 300.0,
                "track_confidence": 0.4,
            },
        ]
    )
    target = np.array([0.0, 0.2, 0.4])
    out = interpolate_tracks_2d(
        tracks_df, target, target_fps=5.0, max_gap_seconds=1.0, fill_confidence=None
    )
    f1 = out[out["frame_idx"] == 1]
    assert len(f1) == 1
    assert int(f1["track_id"].iloc[0]) == 0

    # Verify interpolate_pose_3d directly honors drop_frame_tracks.
    pose_df = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": tid,
                "track_label": "parent" if tid == 0 else "child",
                "keypoint_name": "kp_000",
                "x_m": 150.0,
                "y_m": 150.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.9,
            }
            for tid in (0, 1)
        ]
        + [
            {
                "frame_idx": 2,
                "timestamp_s": 0.4,
                "track_id": tid,
                "track_label": "parent" if tid == 0 else "child",
                "keypoint_name": "kp_000",
                "x_m": 150.0,
                "y_m": 150.0,
                "z_m": 0.0,
                "keypoint_confidence": 0.9,
            }
            for tid in (0, 1)
        ]
    )
    po = interpolate_pose_3d(
        pose_df,
        target,
        target_fps=5.0,
        max_gap_seconds=1.0,
        drop_frame_tracks={(1, 1)},
    )
    assert (1, 0) in set(zip(po["frame_idx"], po["track_id"]))
    assert (1, 1) not in set(zip(po["frame_idx"], po["track_id"]))


def test_vectorized_assign_frame_indices_matches_dict_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vectorized _assign_frame_indices matches dict lookup + fallback grid."""
    _block_heavy_ml(monkeypatch)
    mapping = {10.4: 500, 10.0: 498, 10.2: 499}  # intentionally unsorted
    ts = pd.Series([10.0000001, 10.2, 10.4, 10.6, 0.0])
    got = _assign_frame_indices(ts, target_fps=5.0, frame_idx_by_time=mapping)
    expected = np.array([498, 499, 500, 53, 0], dtype=int)
    np.testing.assert_array_equal(got, expected)

    # Empty mapping falls back cleanly.
    got_empty = _assign_frame_indices(ts, target_fps=5.0, frame_idx_by_time={})
    np.testing.assert_array_equal(got_empty, np.array([50, 51, 52, 53, 0], dtype=int))
