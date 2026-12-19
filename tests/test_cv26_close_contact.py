"""Unit tests for 2026 CV close-contact modules (awiros_head & close_contact).

All tests are pure-algorithmic or use lightweight mocked models: fast,
deterministic, and requiring zero GPU or external weights.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from video_inference.awiros_head import (
    HEAD_CLASS_ID,
    PERSON_CLASS_ID,
    apply_clutter_gate_to_detections,
    detect_persons_and_heads,
    filter_window_aware,
    find_close_contact_windows,
    iou_ioa,
    max_people_for_timestamp,
    nms_boxes,
    resolve_awiros_weights_path,
)
from video_inference.close_contact import (
    ANAT_BONES,
    IMAGENET_MEAN_RGB,
    apply_crop_partner_dimming,
    build_seed_prompts,
    compute_reference_bone_lengths,
    ensure_body_seed_box,
    fuse_bidirectional_masks,
    masks_to_boxes,
    rts_kalman_smooth_joint,
    rts_smooth_keypoints,
    run_bidirectional_sam2,
    run_mask_gated_vitpose,
    smooth_pose_table_rts,
    suppress_partner_heatmaps,
    warp_mask_to_heatmap,
)
from video_inference.close_contact import (
    main as close_contact_main,
)

# ---------------------------------------------------------------------------
# Awiros window-aware filtering & 2-Head Close-Contact Trigger
# ---------------------------------------------------------------------------


def test_max_people_for_timestamp_respects_extra_windows() -> None:
    windows = [(10.0, 20.0), (50.0, 60.0)]
    assert max_people_for_timestamp(5.0, windows) == 2
    assert max_people_for_timestamp(10.0, windows) == 4
    assert max_people_for_timestamp(15.5, windows) == 4
    assert max_people_for_timestamp(20.0, windows) == 4
    assert max_people_for_timestamp(35.0, windows) == 2
    assert max_people_for_timestamp(55.0, windows) == 4
    assert max_people_for_timestamp(15.5, None) == 2


def test_filter_window_aware_enforces_max2_vs_max4_and_head_anchoring() -> None:
    # 3 real people (parent, child, experimenter) + nested CrowdHuman duplicate
    # on parent + nested double-head on parent.
    boxes = np.array(
        [
            # Persons (class 0)
            [100, 100, 260, 460],  # P0: parent full body (0.92)
            [110, 105, 250, 310],  # P0 nested upper-body dupe (0.85, IoU < 0.80)
            [160, 210, 255, 420],  # P1: child nested inside parent hug (0.82)
            [600, 80, 740, 480],  # P2: experimenter (0.78)
            # Heads (class 1)
            [145, 102, 205, 165],  # H0: parent head (0.90)
            [150, 108, 198, 158],  # H0 nested double-head (0.70, ioa=1.0 -> killed)
            [180, 212, 225, 260],  # H1: child head (0.85)
            [640, 85, 695, 145],  # H2: experimenter head (0.75)
        ],
        dtype=np.float32,
    )
    scores = np.array(
        [0.92, 0.85, 0.82, 0.78, 0.90, 0.70, 0.85, 0.75], dtype=np.float32
    )
    labels = np.array(
        [
            PERSON_CLASS_ID,
            PERSON_CLASS_ID,
            PERSON_CLASS_ID,
            PERSON_CLASS_ID,
            HEAD_CLASS_ID,
            HEAD_CLASS_ID,
            HEAD_CLASS_ID,
            HEAD_CLASS_ID,
        ],
        dtype=np.int64,
    )
    raw = {"boxes": boxes, "scores": scores, "labels": labels}

    # Outside extra_person_windows -> max_people=2: exact 2P + 2H, nested child kept,
    # nested upper-body parent duplicate eliminated!
    res2 = filter_window_aware(raw, max_people=2)
    assert len(res2.head_boxes) == 2
    assert len(res2.person_boxes) == 2
    # Child box [160, 210, 255, 420] survived despite containment inside parent!
    child_kept = any(
        np.allclose(b, [160, 210, 255, 420], atol=1.0) for b in res2.person_boxes
    )
    parent_kept = any(
        np.allclose(b, [100, 100, 260, 460], atol=1.0) for b in res2.person_boxes
    )
    assert parent_kept and child_kept

    # Inside extra_person_windows -> max_people=4: keeps all 3 real people & 3 heads,
    # while STILL killing both the nested double-head and nested upper-body duplicate!
    res4 = filter_window_aware(raw, max_people=4)
    assert len(res4.head_boxes) == 3
    assert len(res4.person_boxes) == 3
    exp_kept = any(
        np.allclose(b, [600, 80, 740, 480], atol=1.0) for b in res4.person_boxes
    )
    assert exp_kept


def test_filter_window_aware_empty_and_thresholds() -> None:
    empty = {
        "boxes": np.zeros((0, 4), np.float32),
        "scores": np.zeros((0,), np.float32),
        "labels": np.zeros((0,), np.int64),
    }
    pb, ps, hb, hs = filter_window_aware(empty, max_people=2)
    assert pb.shape == (0, 4) and hb.shape == (0, 4)
    assert len(ps) == 0 and len(hs) == 0

    # Below threshold detections are filtered out.
    low = {
        "boxes": np.array([[10, 10, 50, 50], [10, 10, 200, 300]], np.float32),
        "scores": np.array([0.20, 0.25], np.float32),
        "labels": np.array([HEAD_CLASS_ID, PERSON_CLASS_ID], np.int64),
    }
    res = filter_window_aware(low, max_people=2, head_thr=0.35, person_thr=0.30)
    assert len(res.person_boxes) == 0 and len(res.head_boxes) == 0


def test_iou_ioa_and_nms_boxes() -> None:
    big = np.array([0.0, 0.0, 100.0, 100.0])
    inner = np.array([20.0, 20.0, 60.0, 60.0])
    iou, ioa = iou_ioa(big, inner)
    assert iou == pytest.approx(0.16, abs=1e-4)
    assert ioa == pytest.approx(1.0, abs=1e-4)

    kept_with_ioa = nms_boxes(
        np.stack([big, inner]), np.array([0.9, 0.8]), iou_thr=0.5, ioa_thr=0.6
    )
    assert kept_with_ioa == [0]
    kept_no_ioa = nms_boxes(
        np.stack([big, inner]), np.array([0.9, 0.8]), iou_thr=0.8, ioa_thr=1.01
    )
    assert kept_no_ioa == [0, 1]


def test_detect_persons_and_heads_mocked_model() -> None:
    torch = pytest.importorskip("torch")

    class _FakeDetr:
        def parameters(self):
            yield torch.zeros(1)

        def __call__(self, pixel_values):
            bsz = pixel_values.shape[0]
            logits = torch.full((bsz, 4, 2), -6.0)
            pred_boxes = torch.zeros((bsz, 4, 4))
            # Query 0: high-conf person centered at (0.5, 0.5), size (0.4, 0.8)
            logits[:, 0, PERSON_CLASS_ID] = 3.0
            pred_boxes[:, 0] = torch.tensor([0.5, 0.5, 0.4, 0.8])
            # Query 1: high-conf head centered at (0.5, 0.2), size (0.1, 0.2)
            logits[:, 1, HEAD_CLASS_ID] = 2.5
            pred_boxes[:, 1] = torch.tensor([0.5, 0.2, 0.1, 0.2])
            return SimpleNamespace(logits=logits, pred_boxes=pred_boxes)

    imgs = [np.zeros((540, 960, 3), dtype=np.uint8) for _ in range(3)]
    out = detect_persons_and_heads(_FakeDetr(), imgs, score_thr=0.5, batch_size=2)
    assert len(out) == 3
    for res in out:
        assert len(res["boxes"]) == 2
        assert set(res["labels"].tolist()) == {PERSON_CLASS_ID, HEAD_CLASS_ID}
        p_idx = int(np.where(res["labels"] == PERSON_CLASS_ID)[0][0])
        assert res["boxes"][p_idx] == pytest.approx(
            [288.0, 54.0, 672.0, 486.0], abs=1.0
        )


def test_find_close_contact_windows_triggers_and_pads_to_clean_bookends() -> None:
    # 5 fps for 10 seconds -> 51 frames (t = 0.0, 0.2, ..., 10.0)
    times = [i * 0.2 for i in range(51)]
    clean_p = np.array([[50, 100, 200, 450], [600, 150, 720, 440]], dtype=np.float32)
    merged_p = np.array([[200, 100, 420, 450]], dtype=np.float32)
    overlap_p = np.array([[200, 100, 380, 450], [230, 130, 390, 440]], dtype=np.float32)
    empty_p = np.zeros((0, 4), dtype=np.float32)

    heads_clean = np.array(
        [[90, 105, 150, 165], [630, 155, 680, 205]], dtype=np.float32
    )
    heads_hug = np.array([[230, 110, 290, 170], [310, 160, 360, 210]], dtype=np.float32)

    yolo_per_f = [clean_p for _ in range(51)]
    heads_per_f = [heads_clean for _ in range(51)]

    # Frames 20..24 (t=4.0..4.8): YOLO merged to 1P while Awiros sees 2 heads inside!
    for f in range(20, 25):
        yolo_per_f[f] = merged_p
        heads_per_f[f] = heads_hug
    # Frame 25 (t=5.0): YOLO drops to 0P (dark room) while Awiros still sees 2 heads!
    yolo_per_f[25] = empty_p
    heads_per_f[25] = heads_hug
    # Frame 26 (t=5.2): YOLO sees 2 overlapping boxes (IoU > 0.30) + 2 heads!
    yolo_per_f[26] = overlap_p
    heads_per_f[26] = heads_hug

    wins = find_close_contact_windows(
        times, yolo_per_f, heads_per_f, pad_s=2.0, box_iou_thr=0.30
    )
    assert len(wins) == 1
    w = wins[0]
    assert w.core_start_idx == 20
    assert w.core_end_idx == 26
    assert w.start_idx == 10  # padded -2.0 s
    assert w.end_idx == 36  # padded +2.0 s
    assert w.seed_start_idx == 19  # nearest clean bookend before core_start
    assert w.seed_end_idx == 27  # nearest clean bookend after core_end
    assert w.n_trigger_frames == 7
    assert set(w.reasons) == {"yolo_merged_2h", "yolo_lost_2h", "high_overlap_iou"}

    # If Awiros sees only 1 head on all frames, NO trigger fires.
    one_head = [heads_clean[:1] for _ in range(51)]
    assert find_close_contact_windows(times, yolo_per_f, one_head) == []

    # Overlapping extra_person_windows tags the window with extra_person_present.
    wins_extra = find_close_contact_windows(
        times,
        yolo_per_f,
        heads_per_f,
        pad_s=2.0,
        extra_person_windows=[(4.5, 6.0)],
    )
    assert "extra_person_present" in wins_extra[0].reasons


# ---------------------------------------------------------------------------
# SAM 2.1 prompts, exclusive fusion (2p & 3p distractor), Mask-Gated ViTPose
# ---------------------------------------------------------------------------


def test_build_seed_prompts_dyadic_and_experimenter_distractor() -> None:
    boxes = {
        0: [50, 50, 200, 400],
        1: [250, 150, 360, 400],
        2: [650, 60, 800, 450],  # Experimenter distractor
    }
    kps = {}
    for oid, b in boxes.items():
        arr = np.zeros((17, 3), dtype=np.float32)
        cx = 0.5 * (b[0] + b[2])
        arr[0] = [cx, b[1] + 25, 0.9]  # nose
        arr[5] = [cx - 15, b[1] + 80, 0.9]
        arr[6] = [cx + 15, b[1] + 80, 0.9]
        arr[11] = [cx - 10, b[1] + 180, 0.9]
        arr[12] = [cx + 10, b[1] + 180, 0.9]
        kps[oid] = arr

    in_boxes, in_pts, in_lbls = build_seed_prompts(boxes, kps, obj_ids=[0, 1, 2])
    assert len(in_boxes) == 1 and len(in_boxes[0]) == 3
    assert len(in_pts[0]) == 3 and len(in_lbls[0]) == 3
    # Equal point counts across all 3 objects for SAM 2.1 batched call.
    n_pts = {len(p) for p in in_pts[0]}
    assert len(n_pts) == 1
    # Each object has 3 positive self points and 6 negative points from the other 2 objects.
    for lbls in in_lbls[0]:
        assert lbls.count(1) == 3
        assert lbls.count(0) == 6


def test_fuse_bidirectional_masks_mutually_exclusive_with_distractor() -> None:
    # (T=2, K=3, H=40, W=60): parent=0, child=1, experimenter=2
    fwd = np.full((2, 3, 40, 60), -2.0, dtype=np.float32)
    bwd = np.full((2, 3, 40, 60), -2.0, dtype=np.float32)
    # Parent region
    fwd[:, 0, 5:25, 5:25] = 4.0
    bwd[:, 0, 5:25, 5:25] = 4.0
    # Child overlaps parent on [15:25, 15:25] with HIGHER logit -> child wins overlap!
    fwd[:, 1, 15:35, 15:35] = 6.0
    bwd[:, 1, 15:35, 15:35] = 6.0
    # Experimenter distractor at right side
    fwd[:, 2, 5:30, 40:55] = 5.0
    bwd[:, 2, 5:30, 40:55] = 5.0

    masks_excl, fused = fuse_bidirectional_masks(fwd, bwd)
    assert masks_excl.shape == (2, 3, 40, 60)
    # Strictly mutually exclusive across all 3 objects!
    assert int(masks_excl.sum(axis=1).max()) <= 1
    assert masks_excl[0, 1, 20, 20] and not masks_excl[0, 0, 20, 20]
    assert masks_excl[0, 2, 15, 45]

    boxes, present = masks_to_boxes(masks_excl, pad_px=0, min_area=10)
    assert present.all()
    assert boxes[0, 2, 0] == pytest.approx(40.0)
    assert boxes[0, 2, 2] == pytest.approx(54.0)


def test_run_bidirectional_sam2_mocked() -> None:
    torch = pytest.importorskip("torch")

    calls = {"init": [], "prop": []}

    class _FakeProc:
        def init_video_session(self, **kwargs):
            calls["init"].append(kwargs)
            return {"video_len": len(kwargs["video"]), "obj_ids": []}

        def add_inputs_to_inference_session(
            self, inference_session, frame_idx, obj_ids, **kwargs
        ):
            inference_session["obj_ids"] = list(obj_ids)
            inference_session["seed"] = frame_idx

        def post_process_masks(self, masks, original_sizes, binarize=False):
            return masks

    class _FakeSam2:
        def __call__(self, inference_session, frame_idx):
            return None

        def propagate_in_video_iterator(
            self, inference_session, start_frame_idx, reverse=False
        ):
            calls["prop"].append((start_frame_idx, reverse))
            n = inference_session["video_len"]
            k = len(inference_session["obj_ids"])
            rng = (
                range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, n)
            )
            for f in rng:
                lg = torch.full((k, 1, 32, 48), -3.0)
                for oi in range(k):
                    lg[oi, 0, 4:24, oi * 14 + 2 : oi * 14 + 12] = 4.0
                yield SimpleNamespace(frame_idx=f, pred_masks=lg)

    imgs = [np.zeros((32, 48, 3), dtype=np.uint8) for _ in range(5)]
    prompt = build_seed_prompts(
        {0: [2, 4, 12, 24], 1: [16, 4, 26, 24], 2: [30, 4, 40, 24]},
        obj_ids=[0, 1, 2],
    )
    res = run_bidirectional_sam2(
        _FakeSam2(),
        _FakeProc(),
        imgs,
        seed_start_local=1,
        seed_end_local=3,
        prompt_start=prompt,
        prompt_end=prompt,
        obj_ids=(0, 1, 2),
        device="cpu",
    )
    assert res.masks_excl.shape == (5, 3, 32, 48)
    assert res.obj_ids == (0, 1, 2)
    assert res.present.all()
    assert all(c["video_storage_device"] == "cpu" for c in calls["init"])
    # Both forward and backward secondary passes executed for interior seeds.
    assert (1, False) in calls["prop"] and (1, True) in calls["prop"]
    assert (3, True) in calls["prop"] and (3, False) in calls["prop"]


def test_mask_gated_vitpose_dimming_and_heatmap_suppression() -> None:
    torch = pytest.importorskip("torch")

    # Crop-space partner dimming: eroded partner mask moves alpha=0.25 toward ImageNet mean.
    img = np.full((60, 60, 3), 240, dtype=np.uint8)
    other_mask = np.zeros((60, 60), dtype=bool)
    other_mask[10:40, 10:40] = True
    dimmed = apply_crop_partner_dimming(
        img, other_mask, alpha=0.25, erode_kernel_size=3
    )
    # Non-partner pixel unchanged
    assert tuple(dimmed[2, 2]) == (240, 240, 240)
    # Deep interior partner pixel blended 0.75*240 + 0.25*IMAGENET_MEAN_RGB
    expected = np.clip(0.75 * 240.0 + 0.25 * IMAGENET_MEAN_RGB, 0, 255).astype(np.uint8)
    assert np.allclose(dimmed[25, 25], expected, atol=1)

    # Heatmap suppression stops argmax from jumping onto a higher partner peak!
    hm = np.zeros((1, 17, 64, 48), dtype=np.float32)
    hm[:, :, 20, 10] = 0.60  # self peak (left)
    hm[:, :, 20, 35] = 0.95  # stronger partner peak (right -> limb steal!)
    hm[:, :, 5, 5] = -0.50  # negative activation untouched
    partner_hm_mask = np.zeros((1, 64, 48), dtype=np.float32)
    partner_hm_mask[:, 15:25, 30:42] = 1.0

    sup = suppress_partner_heatmaps(hm, partner_hm_mask, beta=0.85)
    # Partner peak suppressed: 0.95 * (1 - 0.85) = 0.1425 < 0.60 self peak!
    assert sup[0, 0, 20, 35] == pytest.approx(0.95 * 0.15, abs=1e-4)
    assert sup[0, 0, 20, 10] == pytest.approx(0.60, abs=1e-4)
    assert sup[0, 0, 5, 5] == pytest.approx(-0.50, abs=1e-4)

    # End-to-end mocked run_mask_gated_vitpose chooses self peak over partner peak.
    box = np.array([100.0, 50.0, 292.0, 306.0], dtype=np.float32)
    masks_excl = np.zeros((1, 2, 400, 500), dtype=bool)
    masks_excl[0, 0, 60:300, 100:190] = True  # self (left half)
    masks_excl[0, 1, 60:300, 200:310] = True  # partner (right half)
    warped = warp_mask_to_heatmap(masks_excl[0, 1], box)
    assert warped[:, 35].mean() > 0.5 and warped[:, 10].mean() < 0.1

    class _FakeVitPose:
        def parameters(self):
            yield torch.zeros(1, dtype=torch.float32)

        def forward(self, pixel_values):
            bsz = pixel_values.shape[0]
            h = torch.zeros((bsz, 17, 64, 48), dtype=torch.float32)
            # Self peak at col 10, stronger partner limb-steal peak at col 36
            h[:, :, 30, 10] = 0.65
            h[:, :, 30, 36] = 0.95
            return SimpleNamespace(heatmaps=h)

        __call__ = forward

    imgs = [np.full((400, 500, 3), 120, dtype=np.uint8)]
    boxes_arr = np.array([[box, [200.0, 60.0, 310.0, 300.0]]], dtype=np.float32)
    present_arr = np.array([[True, False]])
    kps = run_mask_gated_vitpose(
        _FakeVitPose(),
        imgs,
        masks_excl,
        boxes_arr,
        present_arr,
        crop_dim_alpha=0.25,
        hm_suppress_beta=0.85,
        target_obj_indices=(0,),
        device="cpu",
    )
    assert kps.shape == (1, 1, 17, 3)
    # Decoded x lands on self (left side < 190 px), NOT partner (> 200 px)!
    assert kps[0, 0, 0, 0] < 190.0


# ---------------------------------------------------------------------------
# Pure-NumPy Bone-Length & Velocity Outlier Gate + Bidirectional RTS Kalman
# ---------------------------------------------------------------------------


def test_rts_kalman_smooth_joint_zero_lag_and_spike_bridging() -> None:
    t = np.arange(40, dtype=np.float64)
    # Smooth linear motion (constant velocity): zero-lag smoother tracks exactly!
    true_xy = np.stack([100.0 + 3.0 * t, 200.0 - 1.5 * t], axis=1)
    conf = np.full(40, 0.9, dtype=np.float64)
    valid = np.ones(40, dtype=bool)
    # Drop 3 consecutive interior frames (outlier gap) and inject garbage there
    obs_xy = true_xy.copy()
    valid[18:21] = False
    obs_xy[18:21] = [999.0, -999.0]

    smoothed = rts_kalman_smooth_joint(obs_xy, conf, valid, sigma=3.0, q_acc=18.0)
    assert smoothed.shape == (40, 2)
    # Zero lag: interior predictions match ground truth within < 0.2 px!
    err = np.linalg.norm(smoothed[5:35] - true_xy[5:35], axis=1)
    assert float(err.max()) < 0.25


def test_rts_smooth_keypoints_rejects_vel_bone_and_mask_steal_outliers() -> None:
    n_frames = 30
    kps = np.zeros((n_frames, 2, 17, 3), dtype=np.float32)
    boxes = np.zeros((n_frames, 2, 4), dtype=np.float32)
    present = np.ones((n_frames, 2), dtype=bool)

    # Build clean rigid skeletons moving smoothly at +1 px/frame
    base_offsets = {
        0: (0, -60),
        1: (-5, -65),
        2: (5, -65),
        3: (-10, -60),
        4: (10, -60),
        5: (-20, -30),
        6: (20, -30),
        7: (-30, 0),
        8: (30, 0),
        9: (-35, 30),
        10: (35, 30),
        11: (-15, 25),
        12: (15, 25),
        13: (-18, 60),
        14: (18, 60),
        15: (-18, 95),
        16: (18, 95),
    }
    for f in range(n_frames):
        for p, cx0 in ((0, 150.0), (1, 350.0)):
            cx = cx0 + 1.0 * f
            cy = 200.0
            for k, (dx, dy) in base_offsets.items():
                kps[f, p, k] = [cx + dx, cy + dy, 0.90]
            boxes[f, p] = [cx - 50, cy - 80, cx + 50, cy + 110]

    # Inject (1) 1-frame velocity teleport spike on person 0 wrist (kp 9) at f=10
    true_wrist = kps[10, 0, 9, :2].copy()
    kps[10, 0, 9, :2] = [600.0, 20.0]

    # Inject (2) 2-frame stretched bone (>1.8x forearm) on person 1 wrist (kp 10) at f=15..16
    # Use displacement < vel_thresh (0.6*190=114) but > 1.8*30=54 so bone gate catches it!
    true_p1_wrist = kps[15, 1, 10, :2].copy()
    kps[15, 1, 10, :2] = kps[15, 1, 8, :2] + np.array([95.0, 0.0], dtype=np.float32)
    kps[16, 1, 10, :2] = kps[16, 1, 8, :2] + np.array([95.0, 0.0], dtype=np.float32)

    # Test standalone (no masks_excl)
    sm_standalone, stats = rts_smooth_keypoints(kps, boxes, present)
    assert stats["vel_outliers"] >= 1
    assert stats["bone_outliers"] >= 1
    assert stats["mask_steal_outliers"] == 0
    # Velocity spike bridged right back onto true wrist!
    assert float(np.linalg.norm(sm_standalone[10, 0, 9, :2] - true_wrist)) < 5.0
    # Stretched bone bridged cleanly back!
    assert float(np.linalg.norm(sm_standalone[15, 1, 10, :2] - true_p1_wrist)) < 8.0

    # Test single-person (T, 17, 3) input shape works standalone too!
    sm_single, _ = rts_smooth_keypoints(kps[:, 0])
    assert sm_single.shape == (n_frames, 17, 3)

    # Test with exclusive masks: inject low-conf joint inside partner's deep mask
    masks = np.zeros((n_frames, 2, 400, 600), dtype=bool)
    masks[:, 0, 100:320, 80:240] = True
    masks[:, 1, 100:320, 290:440] = True
    kps_m = kps.copy()
    kps_m[20, 0, 10] = [360.0, 200.0, 0.45]  # low-conf inside partner mask
    _, stats_m = rts_smooth_keypoints(
        kps_m,
        boxes,
        present,
        masks_excl=masks,
        vel_body_h_thresh=5.0,
        bone_ratio_thresh=10.0,
    )
    assert stats_m["mask_steal_outliers"] >= 1


def test_compute_reference_bone_lengths_and_table_cli(tmp_path: Path) -> None:
    rows_pose = []
    rows_tracks = []
    for f in range(10):
        rows_tracks.append(
            {
                "frame_idx": f,
                "timestamp_s": f * 0.2,
                "track_id": 0,
                "track_label": "parent",
                "bbox_x1": 100.0,
                "bbox_y1": 50.0,
                "bbox_x2": 220.0,
                "bbox_y2": 290.0,
                "track_confidence": 0.9,
            }
        )
        for k in range(17):
            x = 150.0 + (200.0 if (f == 5 and k == 9) else float(k))
            y = 100.0 + 5.0 * float(k)
            rows_pose.append(
                {
                    "frame_idx": f,
                    "timestamp_s": f * 0.2,
                    "track_id": 0,
                    "track_label": "parent",
                    "keypoint_name": f"kp_{k:03d}",
                    "x_m": x,
                    "y_m": y,
                    "z_m": 0.0,
                    "keypoint_confidence": 0.9,
                }
            )
    pose_df = pd.DataFrame(rows_pose)
    tracks_df = pd.DataFrame(rows_tracks)
    pose_df.to_csv(tmp_path / "pose_3d_refined.csv", index=False)
    tracks_df.to_csv(tmp_path / "tracks_2d_filtered.csv", index=False)

    sm_df, stats = smooth_pose_table_rts(pose_df, tracks_df)
    assert len(sm_df) == len(pose_df)
    assert stats["vel_outliers"] >= 1

    # Verify CLI runs cleanly and writes output CSV + JSON summary.
    close_contact_main(["--camera-dir", str(tmp_path)])
    assert (tmp_path / "pose_3d_rts.csv").exists()
    assert (tmp_path / "close_contact_rts_summary.json").exists()

    # Reference bone dict has all 12 anatomical bones per person.
    kps_arr = np.zeros((10, 1, 17, 3), dtype=np.float32)
    kps_arr[..., 2] = 0.9
    ref = compute_reference_bone_lengths(kps_arr)
    assert len(ref) == len(ANAT_BONES)


def test_run_bidirectional_sam2_copies_obj_ids_and_supports_asymmetric_end() -> None:
    """Regression test: HF Sam2VideoModel mutates obj_ids in-place during pass 1."""
    torch = pytest.importorskip("torch")

    from types import SimpleNamespace

    from video_inference.close_contact import run_bidirectional_sam2

    seen_calls: list[list[int]] = []

    class FakeProc:
        def init_video_session(self, **kwargs):
            return {"obj_ids": None}

        def add_inputs_to_inference_session(
            self, *, inference_session, frame_idx, obj_ids, **kwargs
        ):
            seen_calls.append(list(obj_ids))
            inference_session["obj_ids"] = obj_ids

        def post_process_masks(self, masks_list, original_sizes, binarize=False):
            return [masks_list[0]]

    class FakeModel:
        def __call__(self, *, inference_session, frame_idx):
            return None

        def propagate_in_video_iterator(
            self, *, inference_session, start_frame_idx, reverse
        ):
            n_obj = len(inference_session["obj_ids"])
            # Simulate HF transformers clearing caller's obj_ids list in-place!
            inference_session["obj_ids"].clear()
            for fi in range(3):
                pred = torch.full((n_obj, 1, 8, 8), 2.0, dtype=torch.float32)
                yield SimpleNamespace(frame_idx=fi, pred_masks=pred)

    imgs = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3)]
    shared_ids = [0, 1, 2]
    res = run_bidirectional_sam2(
        FakeModel(),
        FakeProc(),
        imgs,
        seed_start_local=0,
        seed_end_local=2,
        prompt_start=(None, None, None),
        prompt_end=(None, None, None),
        obj_ids=shared_ids,
        obj_ids_end=(0, 1),
        device="cpu",
    )
    # Caller's list was never mutated and backward pass received [0, 1].
    assert shared_ids == [0, 1, 2]
    assert seen_calls == [[0, 1, 2], [0, 1]]
    assert res.masks_excl.shape == (3, 3, 8, 8)
    # Absent distractor channel (id=2) stays negative (-10.0) in backward pass.
    assert float(res.bwd_logits[:, 2].max()) < 0.0


def test_rts_smooth_scales_velocity_by_frame_height_and_clamps_boundary() -> None:
    """Foreground tall frames keep valid joints & missing t=0 stays inside bbox."""
    n_frames = 12
    kps = np.zeros((n_frames, 1, 17, 3), dtype=np.float32)
    boxes = np.zeros((n_frames, 1, 4), dtype=np.float32)
    for t in range(n_frames):
        # First 2 frames close to camera (height 400 px), rest seated (height 120 px).
        h = 400.0 if t < 2 else 120.0
        boxes[t, 0] = [100.0, 50.0, 260.0, 50.0 + h]
        for k in range(17):
            kps[t, 0, k] = [180.0 - 5.0 * t, 150.0 + 2.0 * k, 0.9]
    # Rapid 120 px move on t=0 (valid at 400px box_h: 120 < 0.55*400=220, would fail 0.55*120=66).
    kps[0, 0, 9] = [250.0, 168.0, 0.95]
    kps[1, 0, 9] = [140.0, 168.0, 0.95]
    # Leading missing joint at t=0 with strong linear trend on t=1..11 (would extrapolate outside box).
    kps[0, 0, 10] = [0.0, 0.0, 0.0]
    for t in range(1, n_frames):
        kps[t, 0, 10] = [110.0 + 30.0 * t, 170.0, 0.9]

    sm, stats = rts_smooth_keypoints(kps, boxes=boxes)
    # Leading missing joint at t=0 is outside any interior bridge: never extrapolated,
    # keeping its original finite coordinates and low confidence untouched.
    assert np.allclose(sm[0, 0, 10, :2], [0.0, 0.0], atol=1e-5)
    assert float(sm[0, 0, 10, 2]) == pytest.approx(0.0, abs=1e-6)
    # Foreground joint 9 at t=0 was NOT rejected as a velocity outlier.
    assert stats["vel_outliers"] == 0


def test_load_awiros_rtdetrv4s_prefers_rtdetrv4s_over_rfdetr(
    tmp_path: Path,
) -> None:
    """Pure-Python path resolution prefers rt-detrv4s over rf-detr without torch/safetensors."""
    rf_dir = tmp_path / "ckpts" / "rf-detr-nano"
    rt_dir = tmp_path / "ckpts" / "rt-detrv4s-cradiov4-so400m"
    rf_dir.mkdir(parents=True)
    rt_dir.mkdir(parents=True)
    (rf_dir / "checkpoint.safetensors").write_bytes(b"rf")
    target = rt_dir / "best_stg2.safetensors"
    target.write_bytes(b"rt")

    assert resolve_awiros_weights_path(tmp_path) == target
    assert resolve_awiros_weights_path(target) == target

    # Direct best_stg2.safetensors inside a directory takes priority.
    direct = tmp_path / "best_stg2.safetensors"
    direct.write_bytes(b"direct")
    assert resolve_awiros_weights_path(tmp_path) == direct

    # Missing file or empty directory raises FileNotFoundError cleanly.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_awiros_weights_path(empty_dir)
    with pytest.raises(FileNotFoundError):
        resolve_awiros_weights_path(tmp_path / "does_not_exist.safetensors")


def test_clutter_gate_before_max2_rescues_child_and_drops_stray_head() -> None:
    """High-scoring coat clutter (0.72) is dropped BEFORE max=2 so child (0.59) survives."""
    parent_box = [100.0, 80.0, 260.0, 440.0]
    coat_box = [700.0, 60.0, 860.0, 400.0]  # high-scoring teal/wall coat clutter
    child_box = [320.0, 200.0, 430.0, 410.0]  # real child with lower score (0.59)

    parent_head = [150.0, 85.0, 205.0, 145.0]
    stray_coat_head = [745.0, 90.0, 805.0, 150.0]  # 100% inside coat_box (ioa=1.0)
    child_head = [345.0, 205.0, 395.0, 255.0]

    raw = {
        "boxes": np.array(
            [
                parent_box,
                coat_box,
                child_box,
                parent_head,
                stray_coat_head,
                child_head,
            ],
            dtype=np.float32,
        ),
        "scores": np.array([0.90, 0.72, 0.59, 0.88, 0.65, 0.80], dtype=np.float32),
        "labels": np.array(
            [
                PERSON_CLASS_ID,
                PERSON_CLASS_ID,
                PERSON_CLASS_ID,
                HEAD_CLASS_ID,
                HEAD_CLASS_ID,
                HEAD_CLASS_ID,
            ],
            dtype=np.int64,
        ),
    }

    # Direct helper drops coat person AND its contained stray head (ioa=1.0 >= 0.50).
    gated_raw = apply_clutter_gate_to_detections(
        raw, keep_person_mask=[True, False, True], head_ioa_thr=0.50
    )
    assert len(gated_raw["boxes"]) == 4  # 2 real persons + 2 real heads
    assert not any(np.allclose(b, coat_box) for b in gated_raw["boxes"])
    assert not any(np.allclose(b, stray_coat_head) for b in gated_raw["boxes"])
    assert any(np.allclose(b, child_box) for b in gated_raw["boxes"])

    # In filter_window_aware(max_people=2): without clutter gate, when child head is
    # missed, the 0.72 coat steals slot #2 from the 0.59 child.
    raw_no_child_head = {
        "boxes": raw["boxes"][:5],
        "scores": raw["scores"][:5],
        "labels": raw["labels"][:5],
    }
    ungated = filter_window_aware(raw_no_child_head, max_people=2)
    assert any(np.allclose(b, coat_box, atol=1.0) for b in ungated.person_boxes)
    assert not any(np.allclose(b, child_box, atol=1.0) for b in ungated.person_boxes)

    # With keep_person_mask applied BEFORE max_people=2: coat + stray head are dropped
    # first, so the 0.59 child survives into slot #2 and no stray coat head remains!
    gated = filter_window_aware(
        raw_no_child_head,
        max_people=2,
        keep_person_mask=[True, False, True],
    )
    assert len(gated.person_boxes) == 2
    assert any(np.allclose(b, parent_box, atol=1.0) for b in gated.person_boxes)
    assert any(np.allclose(b, child_box, atol=1.0) for b in gated.person_boxes)
    assert not any(np.allclose(b, coat_box, atol=1.0) for b in gated.person_boxes)
    assert len(gated.head_boxes) == 1
    assert np.allclose(gated.head_boxes[0], parent_head, atol=1.0)

    # Full-length mask aligned with raw["boxes"] also works, and bad length raises.
    gated_full = filter_window_aware(
        raw, max_people=2, keep_person_mask=[True, False, True, True, True, True]
    )
    assert len(gated_full.person_boxes) == 2 and len(gated_full.head_boxes) == 2
    with pytest.raises(ValueError, match="keep_person_mask"):
        apply_clutter_gate_to_detections(raw, keep_person_mask=[True, False])


def test_filter_window_aware_extra_head_conf_suppresses_rank2_ghost() -> None:
    """Inside extra_person_windows (max_people=4), rank>=2 heads require extra_head_conf."""
    raw = {
        "boxes": np.array(
            [
                [100, 80, 260, 440],  # P0 parent
                [320, 190, 440, 420],  # P1 child
                [150, 85, 205, 145],  # H0 parent (0.88, rank 0)
                [
                    350,
                    195,
                    400,
                    245,
                ],  # H1 child (0.38, rank 1 -> kept by head_thr=0.35!)
                [360, 340, 392, 372],  # H2 knee ghost (0.36, rank 2 -> dropped < 0.45!)
            ],
            dtype=np.float32,
        ),
        "scores": np.array([0.92, 0.84, 0.88, 0.38, 0.36], dtype=np.float32),
        "labels": np.array(
            [
                PERSON_CLASS_ID,
                PERSON_CLASS_ID,
                HEAD_CLASS_ID,
                HEAD_CLASS_ID,
                HEAD_CLASS_ID,
            ],
            dtype=np.int64,
        ),
    }

    res4 = filter_window_aware(raw, max_people=4, head_thr=0.35, extra_head_conf=0.45)
    assert len(res4.head_boxes) == 2
    # Both dyad heads survive (including 0.38 child head!), while 0.36 rank-2 knee ghost is dropped.
    assert res4.head_scores.tolist() == pytest.approx([0.88, 0.38], abs=1e-5)

    # When all 3 real people are present (parent 0.88, child 0.72, experimenter 0.62)
    # plus a 0.36 knee ghost (rank 3), all 3 real heads survive and the ghost is dropped.
    raw_with_exp = {
        "boxes": np.vstack([raw["boxes"], np.array([[640, 70, 700, 130]], np.float32)]),
        "scores": np.array([0.92, 0.84, 0.88, 0.72, 0.36, 0.62], dtype=np.float32),
        "labels": np.append(raw["labels"], np.int64(HEAD_CLASS_ID)),
    }
    res4_exp = filter_window_aware(
        raw_with_exp, max_people=4, head_thr=0.35, extra_head_conf=0.45
    )
    assert len(res4_exp.head_boxes) == 3
    assert res4_exp.head_scores.tolist() == pytest.approx([0.88, 0.72, 0.62], abs=1e-5)

    # Disabling extra_head_conf restores the 0.36 head when explicitly requested.
    res4_none = filter_window_aware(raw, max_people=4, extra_head_conf=None)
    assert len(res4_none.head_boxes) == 3


def test_ensure_body_seed_box_expands_partial_and_preserves_full() -> None:
    """Head-only partial seed boxes expand downward/outward to a clamped body floor."""
    parent_box = np.array([200.0, 80.0, 420.0, 440.0], dtype=np.float32)  # h=360
    head_only = np.array([280.0, 180.0, 340.0, 245.0], dtype=np.float32)  # 60x65
    head_box = np.array([282.0, 182.0, 338.0, 240.0], dtype=np.float32)  # 56x58

    # With partner_box: height >= 0.45 * 360 = 162, expanded downward from y1=180.
    exp_partner = ensure_body_seed_box(
        head_only, 960, 540, partner_box=parent_box, min_height_ratio=0.45
    )
    assert exp_partner[1] == pytest.approx(180.0)
    assert (exp_partner[3] - exp_partner[1]) >= 0.45 * 360.0 - 1e-3
    assert (exp_partner[2] - exp_partner[0]) > (head_only[2] - head_only[0])

    # With head_box: height >= 3.0 * 58 = 174 and width >= 1.8 * 56 = 100.8.
    exp_head = ensure_body_seed_box(head_only, 960, 540, head_box=head_box)
    assert (exp_head[3] - exp_head[1]) >= 3.0 * 58.0 - 1e-3
    assert (exp_head[2] - exp_head[0]) >= 1.8 * 56.0 - 1e-3

    # Standalone (no partner/head): tiny head-only square expands, full body untouched.
    exp_standalone = ensure_body_seed_box(head_only, 960, 540)
    assert (exp_standalone[3] - exp_standalone[1]) >= 2.8 * 65.0 - 1e-3

    full_child = np.array([300.0, 180.0, 420.0, 400.0], dtype=np.float32)  # 120x220
    kept_full = ensure_body_seed_box(
        full_child, 960, 540, head_box=head_box, partner_box=parent_box
    )
    assert np.allclose(kept_full, full_child)

    # Clamping near image boundaries stays inside [0, img_w] x [0, img_h].
    near_edge = np.array([10.0, 470.0, 60.0, 520.0], dtype=np.float32)
    clamped = ensure_body_seed_box(near_edge, 960, 540, partner_box=parent_box)
    assert 0.0 <= clamped[0] <= clamped[2] <= 960.0
    assert 0.0 <= clamped[1] <= clamped[3] <= 540.0

    # Wiring into build_seed_prompts: opt-in via image_size expands child partial seed.
    in_boxes, _, _ = build_seed_prompts(
        {0: parent_box.tolist(), 1: head_only.tolist()},
        obj_ids=[0, 1],
        image_size=(960, 540),
        head_boxes_by_obj={1: head_box.tolist()},
    )
    assert np.allclose(in_boxes[0][0], parent_box)
    assert (in_boxes[0][1][3] - in_boxes[0][1][1]) >= 174.0 - 1e-3


def test_rts_smooth_scales_bone_gate_across_perspective_shift() -> None:
    """Standing close to camera (3x taller) then sitting back must not reject real bones."""
    # Canonical normalized COCO-17 body proportions (x in [-0.25, 0.25], y in [0, 1]).
    rel = np.array(
        [
            [0.00, 0.08],  # nose
            [-0.03, 0.06],  # leye
            [0.03, 0.06],  # reye
            [-0.06, 0.07],  # lear
            [0.06, 0.07],  # rear
            [-0.14, 0.20],  # lsho
            [0.14, 0.20],  # rsho
            [-0.22, 0.36],  # lelb
            [0.22, 0.36],  # relb
            [-0.16, 0.50],  # lwri
            [0.16, 0.50],  # rwri
            [-0.10, 0.54],  # lhip
            [0.10, 0.54],  # rhip
            [-0.11, 0.77],  # lkne
            [0.11, 0.77],  # rkne
            [-0.11, 0.98],  # lank
            [0.11, 0.98],  # rank
        ],
        dtype=np.float32,
    )
    n_frames = 40
    kps = np.zeros((n_frames, 1, 17, 3), dtype=np.float32)
    boxes = np.zeros((n_frames, 1, 4), dtype=np.float32)
    for t in range(n_frames):
        # Frames 0..7: standing close to lens (510 px); frames 8..39: seated back (170 px -> 3.0x shift).
        h = 510.0 if t < 8 else 170.0
        cx = 650.0 - 4.0 * t
        y0 = 20.0 if t < 8 else 260.0
        boxes[t, 0] = [cx - 0.30 * h, y0, cx + 0.30 * h, y0 + h]
        kps[t, 0, :, 0] = cx + rel[:, 0] * h
        kps[t, 0, :, 1] = y0 + rel[:, 1] * h
        kps[t, 0, :, 2] = 0.95

    # Clean perspective shift: ZERO foreground bones should be rejected and t=0 stays locked!
    sm_clean, stats_clean = rts_smooth_keypoints(kps, boxes=boxes)
    assert stats_clean["bone_outliers"] == 0
    max_drift_f0 = float(
        np.hypot(
            sm_clean[0, 0, :, 0] - kps[0, 0, :, 0],
            sm_clean[0, 0, :, 1] - kps[0, 0, :, 1],
        ).max()
    )
    assert max_drift_f0 < 5.0

    # Inject a genuine 3x bone stretch across 3 seated frames (< velocity gate, > 2x bone gate) -> caught!
    kps_bad = kps.copy()
    kps_bad[
        19:22, 0, 9, 0
    ] -= 75.0  # lelb-lwri ~26px -> ~85px (> 2.0x), step 75px < 0.55*170=93.5px
    kps_bad[19:22, 0, 9, 2] = 0.50
    sm_bad, stats_bad = rts_smooth_keypoints(kps_bad, boxes=boxes)
    assert stats_bad["bone_outliers"] >= 3
    assert abs(float(sm_bad[20, 0, 9, 0]) - float(kps[20, 0, 9, 0])) < 20.0


def test_compute_reference_bone_lengths_p85_and_torso_floor_for_profile_turns() -> None:
    """Profile-to-frontal turns use p85 + 0.22*med_h floor so frontal shoulders are never rejected."""
    n_frames = 30
    med_h = 300.0
    kps = np.zeros((n_frames, 1, 17, 3), dtype=np.float32)
    boxes = np.zeros((n_frames, 1, 4), dtype=np.float32)

    for t in range(n_frames):
        boxes[t, 0] = [200.0, 100.0, 340.0, 100.0 + med_h]
        # Default clean joints
        for k in range(17):
            kps[t, 0, k] = [270.0, 120.0 + 15.0 * k, 0.90]
        # Sideways profile for 23/30 frames (foreshortened 20 px shoulders / 18 px hips);
        # turns front-facing on frames 23..29 (110 px shoulders, 80 px hips, conf=0.90).
        sho_half = 10.0 if t < 23 else 55.0
        hip_half = 9.0 if t < 23 else 40.0
        kps[t, 0, 5] = [270.0 - sho_half, 170.0, 0.90]
        kps[t, 0, 6] = [270.0 + sho_half, 170.0, 0.90]
        kps[t, 0, 11] = [270.0 - hip_half, 270.0, 0.90]
        kps[t, 0, 12] = [270.0 + hip_half, 270.0, 0.90]
        # Keep limbs attached to torso so only horizontal torso spans change.
        kps[t, 0, 7] = [270.0 - sho_half, 220.0, 0.90]
        kps[t, 0, 8] = [270.0 + sho_half, 220.0, 0.90]
        kps[t, 0, 9] = [270.0 - sho_half, 265.0, 0.90]
        kps[t, 0, 10] = [270.0 + sho_half, 265.0, 0.90]
        kps[t, 0, 13] = [270.0 - hip_half, 330.0, 0.90]
        kps[t, 0, 14] = [270.0 + hip_half, 330.0, 0.90]
        kps[t, 0, 15] = [270.0 - hip_half, 390.0, 0.90]
        kps[t, 0, 16] = [270.0 + hip_half, 390.0, 0.90]

    ref = compute_reference_bone_lengths(kps, boxes=boxes)
    # 85th percentile picks up the un-foreshortened frontal span (~110 px), not 20 px median!
    assert ref[(0, 5, 6)] >= 100.0
    assert ref[(0, 11, 12)] >= 75.0

    # Even on a 100% profile clip with 15 px shoulders, horizontal torso floor is 0.22 * med_h.
    kps_all_profile = kps.copy()
    kps_all_profile[:, 0, 5, 0] = 262.5
    kps_all_profile[:, 0, 6, 0] = 277.5
    kps_all_profile[:, 0, 11, 0] = 263.0
    kps_all_profile[:, 0, 12, 0] = 277.0
    ref_profile = compute_reference_bone_lengths(kps_all_profile, boxes=boxes)
    assert ref_profile[(0, 5, 6)] == pytest.approx(0.22 * med_h, abs=1e-4)
    assert ref_profile[(0, 11, 12)] == pytest.approx(0.22 * med_h, abs=1e-4)

    # Full RTS pass on the profile->frontal turn has ZERO false bone rejections!
    sm, stats = rts_smooth_keypoints(kps, boxes=boxes)
    assert stats["bone_outliers"] == 0
    assert float(abs(sm[25, 0, 6, 0] - kps[25, 0, 6, 0])) < 5.0


def test_rts_smooth_closeup_width_scale_and_offframe_confidence() -> None:
    """Cropped close-up scales by width ratio and off-frame joints keep low confidence."""
    n_frames = 30
    kps = np.zeros((n_frames, 1, 17, 3), dtype=np.float32)
    boxes = np.zeros((n_frames, 1, 4), dtype=np.float32)

    for t in range(n_frames):
        if t < 4:
            # Lens-cropped foreground close-up: legs cropped off bottom -> bh=360 (2.0x med_h),
            # but bw=380 (4.22x med_w) reveals the true optical close-up scale!
            boxes[t, 0] = [200.0, 120.0, 580.0, 480.0]
            sho_half = (
                90.0  # 180 px shoulder span (> 1.8 * 45 * 2.0 = 162, < 1.8 * 45 * 4.22)
            )
            hip_half = 70.0
            dy_torso = 150.0
        else:
            # Seated further back: med_h=180, med_w=90.
            boxes[t, 0] = [345.0, 220.0, 435.0, 400.0]
            sho_half = 22.5  # 45 px shoulder span (0.25 * med_h)
            hip_half = 18.0
            dy_torso = 60.0

        cx = 390.0
        y_sho = 250.0
        kps[t, 0, 0] = [cx, y_sho - 30.0, 0.90]
        for k in (1, 2, 3, 4):
            kps[t, 0, k] = [cx + (k - 2.5) * 4.0, y_sho - 35.0, 0.90]
        kps[t, 0, 5] = [cx - sho_half, y_sho, 0.85]
        kps[t, 0, 6] = [cx + sho_half, y_sho, 0.85]
        kps[t, 0, 7] = [cx - sho_half, y_sho + 0.5 * dy_torso, 0.85]
        kps[t, 0, 8] = [cx + sho_half, y_sho + 0.5 * dy_torso, 0.85]
        kps[t, 0, 9] = [cx - sho_half, y_sho + 0.9 * dy_torso, 0.85]
        kps[t, 0, 10] = [cx + sho_half, y_sho + 0.9 * dy_torso, 0.85]
        kps[t, 0, 11] = [cx - hip_half, y_sho + dy_torso, 0.85]
        kps[t, 0, 12] = [cx + hip_half, y_sho + dy_torso, 0.85]
        # Joint 13 (L knee): valid on t=6..24 EXCEPT interior gap t=13..15; missing at boundaries.
        if 6 <= t <= 24 and not (13 <= t <= 15):
            kps[t, 0, 13] = [cx - hip_half, y_sho + dy_torso + 35.0, 0.85]
        else:
            kps[t, 0, 13] = [cx - hip_half, y_sho + dy_torso + 35.0, 0.02]
        # Joint 14 (R knee): valid everywhere
        kps[t, 0, 14] = [cx + hip_half, y_sho + dy_torso + 35.0, 0.85]
        # Joint 15 (L ankle): NEVER visible off-frame (raw conf 0.02 everywhere)
        kps[t, 0, 15] = [cx - hip_half, y_sho + dy_torso + 70.0, 0.02]
        # Joint 16 (R ankle): only 2 sporadic valid frames (< 3)
        kps[t, 0, 16] = [
            cx + hip_half,
            y_sho + dy_torso + 70.0,
            0.80 if t in (10, 12) else 0.01,
        ]

    sm, stats = rts_smooth_keypoints(kps, boxes=boxes)
    # 1. Width-based scale_t prevents false rejection of close-up shoulders!
    assert stats["bone_outliers"] == 0

    # 2. Never-visible off-frame joint (kp 15) stays genuinely low-confidence (NOT 0.35)!
    assert float(sm[:, 0, 15, 2].max()) < 0.05

    # 3. Joint with < 3 valid frames (kp 16) does NOT promote bridged frame t=11 to 0.35!
    assert float(sm[11, 0, 16, 2]) < 0.05

    # 4. Joint 13: leading (t=0..5), trailing (t=25..29), and short interior bridged
    #    frames (t=13..15) all keep their original low confidence (never promoted to 0.35!).
    assert float(sm[:6, 0, 13, 2].max()) < 0.05
    assert float(sm[25:, 0, 13, 2].max()) < 0.05
    assert float(sm[13:16, 0, 13, 2].max()) == pytest.approx(0.02, abs=1e-5)
