"""Unit tests for 2026 CV SigLIP 2 ReID/clutter gate & DA3 metric depth modules.

All tests use pure-NumPy/Pandas logic or lightweight mocked models — fast,
deterministic, zero GPU or external weights required.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gaze_analysis.depth_metric import (
    DEFAULT_DEPTH_GATE_DELTA_Z_M,
    backproject_pixel_3d,
    build_da3_state_dict,
    compute_torso_distance_3d,
    depth_gate_gaze_labels,
    depth_gate_partner_gaze,
    focal_px_from_hfov,
    predict_metric_depth_batch,
    raw_to_metric_depth,
    sample_depth_patch,
)
from gaze_analysis.gaze_categories import classify_frames, gaze_categories
from gaze_analysis.head_bbox import extract_head_bboxes, match_detected_heads_to_tracks
from video_inference.detection_cache import (
    DetCache,
    build_detection_cache,
)
from video_inference.detection_cache import (
    build_arg_parser as det_cache_arg_parser,
)
from video_inference.offline_assoc import (
    AssocConfig,
    FrameDetections,
    associate_two_people,
    dedup_frame,
)
from video_inference.siglip2_reid import (
    BANK_NEG_PROMPTS,
    BANK_POS_PROMPTS,
    DEFAULT_CLUTTER_BANK_THR,
    HybridReID,
    SigLIP2Backend,
    SigLIP2Scores,
    combine_hybrid_embeddings,
    is_clutter_score,
    score_clutter_bank_from_logits,
)

# ---------------------------------------------------------------------------
# SigLIP 2 clutter bank & HybridReID
# ---------------------------------------------------------------------------


def test_siglip2_clutter_bank_scoring_and_default_threshold() -> None:
    assert DEFAULT_CLUTTER_BANK_THR == pytest.approx(0.25)
    assert len(BANK_POS_PROMPTS) == 2
    assert len(BANK_NEG_PROMPTS) == 4

    # Row 0: real human (pos max = 3.0, neg max = -1.0 -> margin = +4.0 -> p ~ 0.982)
    # Row 1: curtain clutter (pos max = -1.0, neg max = 2.0 -> margin = -3.0 -> p ~ 0.047)
    # Row 2: borderline human (pos max = 0.0, neg max = 0.5 -> margin = -0.5 -> p ~ 0.378 >= 0.25)
    logits = np.array(
        [
            [3.0, 2.5, -2.0, -1.0, -1.5, -2.5],
            [-1.0, -1.2, 2.0, -0.5, -0.8, 0.2],
            [0.0, -0.5, 0.5, -1.0, -1.0, -1.0],
        ],
        dtype=np.float32,
    )
    p_bank = score_clutter_bank_from_logits(logits)
    assert p_bank[0] > 0.95
    assert p_bank[1] < 0.10
    assert 0.30 < p_bank[2] < 0.45

    clutter = is_clutter_score(p_bank)  # default thr = 0.25
    assert clutter.tolist() == [False, True, False]
    # Stricter threshold rejects borderline row 2 as well
    assert is_clutter_score(p_bank, clutter_bank_thr=0.40).tolist() == [
        False,
        True,
        True,
    ]


def test_siglip2_backend_and_hybrid_reid_mocked() -> None:
    torch = pytest.importorskip("torch")

    # 8 prompts total: 2 person + 2 role + 2 bank_pos + 4 bank_neg = 10 prompts
    class _FakeProcessor:
        def __call__(self, text=None, images=None, **kwargs):
            if text is not None:
                return {"input_ids": torch.arange(len(text), dtype=torch.long)}
            return {
                "pixel_values": torch.zeros(
                    (len(images), 3, 16, 16), dtype=torch.float32
                )
            }

    class _FakeSigLIP:
        def __init__(self) -> None:
            self.logit_scale = torch.tensor(math.log(10.0), dtype=torch.float32)
            self.logit_bias = torch.tensor(0.0, dtype=torch.float32)
            self._param = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

        def parameters(self):
            yield self._param

        def get_text_features(self, input_ids):
            # 10 unit vectors in R^16: dim 0 = human, dim 1 = curtain
            feats = torch.zeros((len(input_ids), 16), dtype=torch.float32)
            feats[0, 0] = 1.0  # PERSON pos
            feats[1, 1] = 1.0  # PERSON neg
            feats[2, 2] = 1.0  # ROLE adult
            feats[3, 3] = 1.0  # ROLE child
            feats[4, 0] = 1.0  # BANK pos 0
            feats[5, 0] = 0.8  # BANK pos 1
            feats[6, 1] = 1.0  # BANK neg 0 (curtain)
            feats[7, 1] = 0.9  # BANK neg 1
            feats[8, 1] = 0.7  # BANK neg 2
            feats[9, 1] = 0.6  # BANK neg 3
            return feats

        def get_image_features(self, pixel_values):
            bsz = pixel_values.shape[0]
            out = torch.zeros((bsz, 16), dtype=torch.float32)
            # Crop 0 -> human (aligns with dim 0 + adult dim 2)
            out[0, 0] = 0.95
            out[0, 2] = 0.30
            if bsz > 1:
                # Crop 1 -> curtain clutter (aligns with dim 1)
                out[1, 1] = 1.0
            return out

    backend = SigLIP2Backend(
        "mock-siglip2",
        device="cpu",
        half=False,
        clutter_bank_thr=0.25,
        model=_FakeSigLIP(),
        processor=_FakeProcessor(),
    )
    img = np.full((200, 300, 3), 128, dtype=np.uint8)
    boxes = [np.array([[10, 10, 100, 180], [200, 10, 280, 180]], dtype=np.float32)]
    scores = backend.score_crops([img], boxes)
    assert scores.embeddings.shape == (2, 16)
    assert np.allclose(np.linalg.norm(scores.embeddings, axis=1), 1.0, atol=1e-5)
    assert scores.p_person_bank[0] > 0.9
    assert scores.p_person_bank[1] < 0.05
    assert scores.is_clutter.tolist() == [False, True]
    assert scores.pos_minus_neg_margin is not None
    assert scores.pos_minus_neg_margin.shape == (2,)
    assert float(scores.pos_minus_neg_margin[0]) > 0.0
    assert float(scores.pos_minus_neg_margin[1]) < 0.0

    # HybridReID L2-concatenates OSNet (dim 8) + SigLIP2 (dim 16) -> dim 24, unit-norm!
    def _fake_osnet(_imgs, _boxes):
        return np.array(
            [[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]], dtype=np.float32
        )

    hybrid = HybridReID(_fake_osnet, backend)
    hyb_embs, hyb_scores = hybrid.extract_features([img], boxes)
    assert hyb_embs.shape == (2, 24)
    assert np.allclose(np.linalg.norm(hyb_embs, axis=1), 1.0, atol=1e-5)
    assert hyb_scores.is_clutter.tolist() == [False, True]

    # Direct combine_hybrid_embeddings check
    c = combine_hybrid_embeddings(
        np.array([[3.0, 4.0]], np.float32),
        np.array([[0.0, 5.0, 0.0]], np.float32),
    )
    assert c.shape == (1, 5)
    assert np.linalg.norm(c[0]) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Opt-in wiring in detection_cache.py & offline_assoc.py
# ---------------------------------------------------------------------------


def test_det_cache_clutter_scores_roundtrip_and_cli_flags(tmp_path: Path) -> None:
    cache_plain = DetCache(
        frame_idx=np.array([0, 1]),
        timestamp_s=np.array([0.0, 0.2]),
        offsets=np.array([0, 1, 2]),
        boxes=np.array([[10, 10, 50, 90], [12, 10, 52, 90]], np.float32),
        conf=np.array([0.8, 0.85], np.float32),
        keypoints=np.zeros((2, 17, 3), np.float32),
        embeddings=np.ones((2, 8), np.float32) / np.sqrt(8),
        image_size=(640, 480),
    )
    p1 = tmp_path / "plain.npz"
    cache_plain.save(p1)
    loaded1 = DetCache.load(p1)
    assert loaded1.clutter_scores is None
    assert loaded1.to_frames()[0].clutter_scores is None

    cache_sig = DetCache(
        frame_idx=cache_plain.frame_idx,
        timestamp_s=cache_plain.timestamp_s,
        offsets=cache_plain.offsets,
        boxes=cache_plain.boxes,
        conf=cache_plain.conf,
        keypoints=cache_plain.keypoints,
        embeddings=cache_plain.embeddings,
        image_size=(640, 480),
        clutter_scores=np.array([0.92, 0.08], np.float32),
    )
    p2 = tmp_path / "sig.npz"
    cache_sig.save(p2)
    loaded2 = DetCache.load(p2)
    assert loaded2.clutter_scores is not None
    assert loaded2.clutter_scores.tolist() == pytest.approx([0.92, 0.08])
    frames2 = loaded2.to_frames()
    assert frames2[1].clutter_scores.tolist() == pytest.approx([0.08])

    # CLI flags default to master behavior (osnet, clutter gate off)
    parser = det_cache_arg_parser()
    defaults = parser.parse_args(["--camera-dir", str(tmp_path)])
    assert defaults.reid_model == "osnet"
    assert defaults.siglip2_clutter_gate is False
    opt_in = parser.parse_args(
        [
            "--camera-dir",
            str(tmp_path),
            "--reid-model",
            "hybrid",
            "--siglip2-clutter-gate",
        ]
    )
    assert opt_in.reid_model == "hybrid"
    assert opt_in.siglip2_clutter_gate is True

    with pytest.raises(ValueError, match="Unsupported reid_model"):
        build_detection_cache([], [], [], "yolo11l-pose.pt", reid_model="invalid")


def test_offline_assoc_siglip2_clutter_gate_purges_curtain_and_rescues_seated() -> None:
    # Build 65 frames (13 seconds at 5 fps):
    # - Det 0: real parent (conf 0.85, tall, p_bank=0.96)
    # - Det 1: real STILL-SEATED child (conf 0.28, motionless -> static FP rule kills it!
    #          but SigLIP 2 p_bank=0.91 rescues it!)
    # - Det 2: HIGH-CONF curtain clutter (conf 0.55 -> static FP rule misses it!
    #          but SigLIP 2 p_bank=0.08 < 0.25 purges it!)
    frames: list[FrameDetections] = []
    emb_p = np.array([1, 0, 0, 0], np.float32)
    emb_c = np.array([0, 1, 0, 0], np.float32)
    emb_curt = np.array([0, 0, 1, 0], np.float32)
    for f in range(65):
        t = f * 0.2
        dx = 5.0 * math.sin(f * 0.3)
        boxes = np.array(
            [
                [100 + dx, 80, 220 + dx, 380],  # parent
                [350, 200, 420, 340],  # still seated child
                [700, 50, 790, 320],  # high-conf curtain
            ],
            dtype=np.float32,
        )
        confs = np.array([0.85, 0.28, 0.55], dtype=np.float32)
        kps = np.zeros((3, 17, 3), dtype=np.float32)
        embs = np.stack([emb_p, emb_c, emb_curt])
        clutter = np.array([0.96, 0.91, 0.08], dtype=np.float32)
        frames.append(
            FrameDetections(
                frame_idx=f,
                timestamp_s=t,
                boxes=boxes,
                conf=confs,
                keypoints=kps,
                embeddings=embs,
                clutter_scores=clutter,
            )
        )

    # Default (siglip2_clutter_gate=False): curtain (det 2) leaks as child while
    # motionless faint child (det 1) is killed by static FP heuristic!
    default_assign = associate_two_people(frames, [], AssocConfig())
    child_dets_default = set(
        default_assign[default_assign["role"] == "child"]["det_index"].tolist()
    )
    assert child_dets_default == {2}

    # Opt-in (siglip2_clutter_gate=True, thr=0.25): curtain purged AND seated child rescued!
    gated_assign = associate_two_people(
        frames, [], AssocConfig(siglip2_clutter_gate=True, clutter_bank_thr=0.25)
    )
    child_dets_gated = set(
        gated_assign[gated_assign["role"] == "child"]["det_index"].tolist()
    )
    assert child_dets_gated == {1}
    assert 2 not in set(gated_assign["det_index"].tolist())


# ---------------------------------------------------------------------------
# DA3METRIC-LARGE depth loading, 3D torso distance & depth-gated gaze
# ---------------------------------------------------------------------------


def test_da3_metric_formula_and_focal_length() -> None:
    f_504 = focal_px_from_hfov(504, hfov_deg=86.0)
    assert f_504 == pytest.approx(270.3, abs=0.5)

    raw = np.array([[0.0, math.log(2.0)], [-math.log(2.0), 1.0]], dtype=np.float32)
    z = raw_to_metric_depth(raw, focal_px=300.0)
    assert z[0, 0] == pytest.approx(1.0, abs=1e-5)
    assert z[0, 1] == pytest.approx(2.0, abs=1e-5)
    assert z[1, 0] == pytest.approx(0.5, abs=1e-5)
    assert z[1, 1] == pytest.approx(math.e, abs=1e-4)

    z_scaled = raw_to_metric_depth(raw, focal_px=300.0, scale_factor=1.7)
    assert z_scaled[0, 0] == pytest.approx(1.7, abs=1e-5)


def test_build_da3_state_dict_maps_all_402_depth_weights() -> None:
    torch = pytest.importorskip("torch")

    # Synthesize minimal DA3METRIC-LARGE raw state dict with exact key names & shapes
    raw: dict[str, torch.Tensor] = {
        "model.backbone.pretrained.cls_token": torch.zeros(1, 1, 1024),
        "model.backbone.pretrained.pos_embed": torch.zeros(1, 1370, 1024),
        "model.backbone.pretrained.patch_embed.proj.weight": torch.zeros(
            1024, 3, 14, 14
        ),
        "model.backbone.pretrained.patch_embed.proj.bias": torch.zeros(1024),
        "model.backbone.pretrained.norm.weight": torch.zeros(1024),
        "model.backbone.pretrained.norm.bias": torch.zeros(1024),
    }
    for i in range(24):
        sp = f"model.backbone.pretrained.blocks.{i}"
        raw[f"{sp}.norm1.weight"] = torch.zeros(1024)
        raw[f"{sp}.norm1.bias"] = torch.zeros(1024)
        raw[f"{sp}.norm2.weight"] = torch.zeros(1024)
        raw[f"{sp}.norm2.bias"] = torch.zeros(1024)
        raw[f"{sp}.attn.qkv.weight"] = torch.zeros(3072, 1024)
        raw[f"{sp}.attn.qkv.bias"] = torch.zeros(3072)
        raw[f"{sp}.attn.proj.weight"] = torch.zeros(1024, 1024)
        raw[f"{sp}.attn.proj.bias"] = torch.zeros(1024)
        raw[f"{sp}.ls1.gamma"] = torch.zeros(1024)
        raw[f"{sp}.ls2.gamma"] = torch.zeros(1024)
        raw[f"{sp}.mlp.fc1.weight"] = torch.zeros(4096, 1024)
        raw[f"{sp}.mlp.fc1.bias"] = torch.zeros(4096)
        raw[f"{sp}.mlp.fc2.weight"] = torch.zeros(1024, 4096)
        raw[f"{sp}.mlp.fc2.bias"] = torch.zeros(1024)
    for i, ch in enumerate((256, 512, 1024, 1024)):
        raw[f"model.head.projects.{i}.weight"] = torch.zeros(ch, 1024, 1, 1)
        raw[f"model.head.projects.{i}.bias"] = torch.zeros(ch)
        raw[f"model.head.scratch.layer{i+1}_rn.weight"] = torch.zeros(256, ch, 3, 3)
    raw["model.head.resize_layers.0.weight"] = torch.zeros(256, 256, 4, 4)
    raw["model.head.resize_layers.0.bias"] = torch.zeros(256)
    raw["model.head.resize_layers.1.weight"] = torch.zeros(512, 512, 2, 2)
    raw["model.head.resize_layers.1.bias"] = torch.zeros(512)
    raw["model.head.resize_layers.3.weight"] = torch.zeros(1024, 1024, 3, 3)
    raw["model.head.resize_layers.3.bias"] = torch.zeros(1024)
    for da_idx in (1, 2, 3, 4):
        sp = f"model.head.scratch.refinenet{da_idx}"
        raw[f"{sp}.out_conv.weight"] = torch.zeros(256, 256, 1, 1)
        raw[f"{sp}.out_conv.bias"] = torch.zeros(256)
        if da_idx != 4:
            raw[f"{sp}.resConfUnit1.conv1.weight"] = torch.zeros(256, 256, 3, 3)
            raw[f"{sp}.resConfUnit1.conv1.bias"] = torch.zeros(256)
            raw[f"{sp}.resConfUnit1.conv2.weight"] = torch.zeros(256, 256, 3, 3)
            raw[f"{sp}.resConfUnit1.conv2.bias"] = torch.zeros(256)
        raw[f"{sp}.resConfUnit2.conv1.weight"] = torch.zeros(256, 256, 3, 3)
        raw[f"{sp}.resConfUnit2.conv1.bias"] = torch.zeros(256)
        raw[f"{sp}.resConfUnit2.conv2.weight"] = torch.zeros(256, 256, 3, 3)
        raw[f"{sp}.resConfUnit2.conv2.bias"] = torch.zeros(256)
    raw["model.head.scratch.output_conv1.weight"] = torch.zeros(128, 256, 3, 3)
    raw["model.head.scratch.output_conv1.bias"] = torch.zeros(128)
    raw["model.head.scratch.output_conv2.0.weight"] = torch.zeros(32, 128, 3, 3)
    raw["model.head.scratch.output_conv2.0.bias"] = torch.zeros(32)
    raw["model.head.scratch.output_conv2.2.weight"] = torch.zeros(1, 32, 1, 1)
    raw["model.head.scratch.output_conv2.2.bias"] = torch.zeros(1)
    # Auxiliary sky head keys should be cleanly excluded
    raw["model.head.scratch.sky_output_conv2.0.weight"] = torch.zeros(32, 128, 3, 3)

    hf_sd = build_da3_state_dict(raw)
    assert not any("sky_output" in k for k in hf_sd)
    assert "neck.fusion_stage.layers.0.residual_layer2.convolution1.weight" in hf_sd
    assert "neck.fusion_stage.layers.0.residual_layer1.convolution1.weight" not in hf_sd
    assert hf_sd["backbone.encoder.layer.0.attention.attention.query.weight"].shape == (
        1024,
        1024,
    )


def test_predict_metric_depth_batch_mocked() -> None:
    torch = pytest.importorskip("torch")

    class _FakeDA3:
        def parameters(self):
            yield torch.zeros(1, dtype=torch.float32)

        def __call__(self, pixel_values):
            bsz, _, h, w = pixel_values.shape
            # Return constant log(2.0) -> Z = (300/300) * 2.0 = 2.0 m
            return SimpleNamespace(
                predicted_depth=torch.full(
                    (bsz, h, w), math.log(2.0), dtype=torch.float32
                )
            )

    imgs = [np.zeros((540, 960, 3), dtype=np.uint8) for _ in range(3)]
    maps = predict_metric_depth_batch(
        _FakeDA3(), imgs, focal_px=300.0, batch_size=2, resize_to_orig=True
    )
    assert len(maps) == 3
    for dmap in maps:
        assert dmap.shape == (540, 960)
        assert float(np.median(dmap)) == pytest.approx(2.0, abs=1e-4)


def test_compute_torso_distance_3d_exact_pinhole_geometry() -> None:
    # 960x540 image, principal point (480, 270), focal length fx=fy=500 px.
    # Parent torso at pixel (280, 270), depth Z=2.0 m -> X = (280-480)*2/500 = -0.8 m, Y = 0, Z = 2.0 m
    # Child torso  at pixel (680, 270), depth Z=2.0 m -> X = (680-480)*2/500 = +0.8 m, Y = 0, Z = 2.0 m
    # Analytical 3D distance = 1.6 m!
    dmap = np.full((540, 960), 2.0, dtype=np.float32)
    p_kps = np.zeros((17, 3), dtype=np.float32)
    c_kps = np.zeros((17, 3), dtype=np.float32)
    for k in (5, 6, 11, 12):
        p_kps[k] = [280.0, 270.0, 0.9]
        c_kps[k] = [680.0, 270.0, 0.9]

    res = compute_torso_distance_3d(
        dmap, p_kps, c_kps, fx=500.0, fy=500.0, cx=480.0, cy=270.0
    )
    assert res.distance_m == pytest.approx(1.6, abs=1e-4)
    assert res.parent_xyz_m == pytest.approx((-0.8, 0.0, 2.0), abs=1e-4)
    assert res.child_xyz_m == pytest.approx((0.8, 0.0, 2.0), abs=1e-4)
    assert res.delta_z_m == pytest.approx(0.0, abs=1e-4)

    # Box fallback when keypoints are unavailable + depth separation
    dmap[:, 500:] = 2.6  # child is 0.6 m deeper
    res_box = compute_torso_distance_3d(
        dmap,
        None,
        None,
        parent_box=(230, 170, 330, 370),
        child_box=(630, 170, 730, 370),
        fx=500.0,
        fy=500.0,
        cx=480.0,
        cy=270.0,
    )
    assert res_box.parent_z_m == pytest.approx(2.0, abs=1e-4)
    assert res_box.child_z_m == pytest.approx(2.6, abs=1e-4)
    assert res_box.delta_z_m == pytest.approx(0.6, abs=1e-4)
    assert math.isfinite(res_box.distance_m) and res_box.distance_m > 1.6

    # sample_depth_patch & backproject invalid handling
    assert math.isnan(sample_depth_patch(np.zeros((10, 10), np.float32), 5, 5))
    assert math.isnan(backproject_pixel_3d(0, 0, -1.0, fx=500, cx=5, cy=5)[0])


def test_depth_gate_partner_gaze_and_gaze_categories_wiring() -> None:
    assert DEFAULT_DEPTH_GATE_DELTA_Z_M == pytest.approx(0.20)

    # 3 samples:
    # 0: true partner gaze (dZ = 0.05 <= 0.20) -> KEEP
    # 1: background wall FP behind partner (dZ = 1.26 > 0.20) -> DEMOTE
    # 2: missing depth (NaN) -> conservatively KEEP
    # 3: already not looking at partner -> stays False, not demoted
    hits = np.array([True, True, True, False])
    zg = np.array([2.33, 3.64, np.nan, 4.00])
    zp = np.array([2.38, 2.38, 2.20, 2.00])
    gated, demoted = depth_gate_partner_gaze(hits, zg, zp, delta_z_m=0.20)
    assert gated.tolist() == [True, False, True, False]
    assert demoted.tolist() == [False, True, False, False]

    labels_out, dem_lbl = depth_gate_gaze_labels(
        ["partner_face", "partner_body", "partner_face", "not_partner"],
        zg,
        zp,
        delta_z_m=0.20,
    )
    assert labels_out == ["partner_face", "not_partner", "partner_face", "not_partner"]
    assert dem_lbl.tolist() == [False, True, False, False]

    # Opt-in wiring in gaze_categories.classify_frames
    frames = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "p_gx": 720.0,
                "p_gy": 220.0,
                "p_in": 0.9,
                "c_gx": 130.0,
                "c_gy": 130.0,
                "c_in": 0.9,
                "p_head": (100, 100, 160, 160),
                "c_head": (700, 200, 740, 240),
                "p_body": (80, 100, 200, 500),
                "c_body": (680, 200, 760, 450),
                "p_gaze_z_m": 3.64,  # parent actually looking at wall behind child!
                "c_z_m": 2.38,
                "c_gaze_z_m": 2.32,  # child truly looking at parent's face!
                "p_z_m": 2.35,
            }
        ]
    )
    # Default depth_gate=False -> 2D mutual_gaze
    assert classify_frames(frames).tolist() == ["mutual_gaze"]
    # Opt-in depth_gate=True -> parent's wall FP demoted -> child_watching!
    assert classify_frames(frames, depth_gate=True, delta_z_m=0.20).tolist() == [
        "child_watching"
    ]
    gc_df = gaze_categories(frames, smooth=False, depth_gate=True, delta_z_m=0.20)
    assert gc_df["gaze_category"].tolist() == ["child_watching"]


# ---------------------------------------------------------------------------
# Opt-in Awiros head_boxes override hook in head_bbox.py
# ---------------------------------------------------------------------------


def test_head_bbox_awiros_override_and_fallback() -> None:
    # Frame 0: parent (track 0) + child (track 1), both have good keypoints.
    # Frame 1: parent has no confident head kps (body fallback), child has keypoints.
    pose_rows = []
    for f in (0, 1):
        for tid, base_x in ((0, 120.0), (1, 700.0)):
            for k in range(5):
                conf = 0.05 if (f == 1 and tid == 0) else 0.90
                pose_rows.append(
                    {
                        "frame_idx": f,
                        "timestamp_s": f * 0.2,
                        "track_id": tid,
                        "keypoint_name": f"kp_{k:03d}",
                        "x_m": base_x + 4.0 * k,
                        "y_m": 120.0 + 2.0 * k,
                        "keypoint_confidence": conf,
                    }
                )
    tracks_df = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "track_id": 0,
                "bbox_x1": 80,
                "bbox_y1": 90,
                "bbox_x2": 200,
                "bbox_y2": 490,
            },
            {
                "frame_idx": 0,
                "track_id": 1,
                "bbox_x1": 660,
                "bbox_y1": 100,
                "bbox_x2": 760,
                "bbox_y2": 420,
            },
            {
                "frame_idx": 1,
                "track_id": 0,
                "bbox_x1": 80,
                "bbox_y1": 90,
                "bbox_x2": 200,
                "bbox_y2": 490,
            },
            {
                "frame_idx": 1,
                "track_id": 1,
                "bbox_x1": 660,
                "bbox_y1": 100,
                "bbox_x2": 760,
                "bbox_y2": 420,
            },
        ]
    )
    pose_df = pd.DataFrame(pose_rows)

    # Match Awiros raw head detections on frame 0 only (both people) + frame 1 parent only.
    heads_by_frame = {
        0: np.array([[100, 95, 160, 165], [685, 105, 735, 160]], dtype=np.float32),
        1: np.array([[102, 92, 162, 162]], dtype=np.float32),
    }
    matched = match_detected_heads_to_tracks(
        tracks_df, heads_by_frame, image_width=960, image_height=540
    )
    assert set(matched.keys()) == {(0, 0), (0, 1), (1, 0)}

    out = extract_head_bboxes(
        pose_df, tracks_df, image_width=960, image_height=540, head_boxes=matched
    )
    by_key = {
        (int(r.frame_idx), int(r.track_id)): r for r in out.itertuples(index=False)
    }
    # Awiros full-head box used where available (even rescuing frame 1 parent fallback!)
    assert by_key[(0, 0)].head_source == "awiros_head"
    assert by_key[(0, 0)].head_x1 == pytest.approx(100 / 960, abs=1e-5)
    assert by_key[(0, 1)].head_source == "awiros_head"
    assert by_key[(1, 0)].head_source == "awiros_head"
    # Frame 1 child missing from Awiros -> cleanly falls back to 5-keypoint path!
    assert by_key[(1, 1)].head_source == "keypoints"

    # Also verify pixel-space dict override auto-normalizes cleanly.
    out_px = extract_head_bboxes(
        pose_df,
        tracks_df,
        image_width=960,
        image_height=540,
        head_boxes={(0, 0): (96.0, 54.0, 192.0, 162.0)},
    )
    row00 = out_px[(out_px["frame_idx"] == 0) & (out_px["track_id"] == 0)].iloc[0]
    assert row00["head_source"] == "awiros_head"
    assert row00["head_x1"] == pytest.approx(0.1)
    assert row00["head_y2"] == pytest.approx(0.3)

    # Default head_boxes=None unchanged (frame 1 parent uses body_bbox_fallback).
    out_default = extract_head_bboxes(
        pose_df, tracks_df, image_width=960, image_height=540
    )
    row10_def = out_default[
        (out_default["frame_idx"] == 1) & (out_default["track_id"] == 0)
    ].iloc[0]
    assert row10_def["head_source"] == "body_bbox_fallback"


# ---------------------------------------------------------------------------
# Exp I Hardening: SAM-mask-gated DA3 depth, stationary coat & close-up dedup
# ---------------------------------------------------------------------------


def test_compute_torso_distance_3d_sam_mask_gated_occluder_and_fallbacks() -> None:
    """SAM-mask-gated depth defeats foreground curtain/stand occlusion with zero regression."""
    dmap = np.full((540, 960), 2.20, dtype=np.float32)
    # Foreground olive curtain at Z = 1.00 m covering x < 290, plus 1-px bilinear bleed
    # at x = 290..291 (Z = 1.05 m) right along the person mask edge.
    dmap[:, :290] = 1.00
    dmap[:, 290:292] = 1.05
    # Child region on right side at Z = 2.00 m
    dmap[:, 600:] = 2.00

    # Parent torso keypoints: R shoulder (6) & R hip (12) occluded behind curtain;
    # L shoulder (5) near mask edge; L hip (11) deep inside visible parent torso.
    p_kps = np.zeros((17, 3), dtype=np.float32)
    p_kps[5] = [291.0, 240.0, 0.90]
    p_kps[6] = [260.0, 240.0, 0.85]
    p_kps[11] = [315.0, 300.0, 0.90]
    p_kps[12] = [260.0, 300.0, 0.85]

    c_kps = np.zeros((17, 3), dtype=np.float32)
    for k in (5, 6, 11, 12):
        c_kps[k] = [680.0, 270.0, 0.90]

    p_mask = np.zeros((540, 960), dtype=bool)
    p_mask[180:360, 290:360] = True
    c_mask = np.zeros((540, 960), dtype=bool)
    c_mask[200:360, 640:720] = True

    # Unmasked depth is severely contaminated by the 1.00 m foreground curtain!
    res_unmasked = compute_torso_distance_3d(
        dmap, p_kps, c_kps, fx=500.0, fy=500.0, cx=480.0, cy=270.0
    )
    assert res_unmasked.parent_z_m < 1.50

    # SAM-mask-gated with erode_px=2 strips the curtain and the 1-px edge bleed!
    res_masked = compute_torso_distance_3d(
        dmap,
        p_kps,
        c_kps,
        parent_mask=p_mask,
        child_mask=c_mask,
        erode_px=2,
        fx=500.0,
        fy=500.0,
        cx=480.0,
        cy=270.0,
    )
    assert res_masked.parent_z_m == pytest.approx(2.20, abs=1e-4)
    assert res_masked.child_z_m == pytest.approx(2.00, abs=1e-4)
    assert res_masked.delta_z_m == pytest.approx(0.20, abs=1e-4)

    # All 4 child torso keypoints occluded behind a wooden grocery stand (1.10 m) ->
    # falls back to vertical torso band [y_min + 0.15*h, y_min + 0.65*h] of child's mask!
    dmap_stand = np.full((540, 960), 2.20, dtype=np.float32)
    dmap_stand[200:230, 640:720] = 2.90  # head band (< 0.15*h)
    dmap_stand[230:330, 640:720] = 3.10  # vertical torso band [0.15*h, 0.65*h]
    dmap_stand[330:400, 640:720] = 2.50  # lower legs (> 0.65*h)
    dmap_stand[:, 560:630] = 1.10  # foreground grocery stand
    c_kps_occ = np.zeros((17, 3), dtype=np.float32)
    for k in (5, 6, 11, 12):
        c_kps_occ[k] = [600.0, 280.0, 0.85]  # all 4 outside child_mask on the stand
    c_mask_band = np.zeros((540, 960), dtype=bool)
    c_mask_band[200:400, 640:720] = True
    res_band = compute_torso_distance_3d(
        dmap_stand,
        p_kps,
        c_kps_occ,
        parent_mask=p_mask,
        child_mask=c_mask_band,
        erode_px=2,
        fx=500.0,
        fy=500.0,
        cx=480.0,
        cy=270.0,
    )
    assert res_band.child_z_m == pytest.approx(3.10, abs=1e-4)

    # Thin mask emptied by erosion keeps raw mask instead of leaking to occluder!
    dmap_thin = np.full((540, 960), 1.00, dtype=np.float32)
    dmap_thin[200:340, 680:682] = 2.40
    thin_mask = np.zeros((540, 960), dtype=bool)
    thin_mask[200:340, 680:682] = True
    res_thin = compute_torso_distance_3d(
        dmap_thin,
        p_kps,
        c_kps_occ,
        parent_mask=p_mask,
        child_mask=thin_mask,
        erode_px=2,
        fx=500.0,
        fy=500.0,
        cx=480.0,
        cy=270.0,
    )
    assert res_thin.child_z_m == pytest.approx(2.40, abs=1e-4)

    # Empty mask falls back to unmasked sampling (matches mask=None identically).
    empty_mask = np.zeros((540, 960), dtype=bool)
    res_empty = compute_torso_distance_3d(
        dmap,
        p_kps,
        c_kps,
        parent_mask=empty_mask,
        child_mask=empty_mask,
        fx=500.0,
        fy=500.0,
        cx=480.0,
        cy=270.0,
    )
    assert res_empty.distance_m == pytest.approx(res_unmasked.distance_m, abs=1e-5)

    # Zero regression on clean unobstructed frames.
    dmap_clean = np.full((540, 960), 2.00, dtype=np.float32)
    p_kps_clean = np.zeros((17, 3), dtype=np.float32)
    for k in (5, 6, 11, 12):
        p_kps_clean[k] = [320.0, 270.0, 0.90]
    res_clean_no_mask = compute_torso_distance_3d(
        dmap_clean, p_kps_clean, c_kps, fx=500.0, fy=500.0, cx=480.0, cy=270.0
    )
    res_clean_mask = compute_torso_distance_3d(
        dmap_clean,
        p_kps_clean,
        c_kps,
        parent_mask=p_mask,
        child_mask=c_mask,
        fx=500.0,
        fy=500.0,
        cx=480.0,
        cy=270.0,
    )
    assert res_clean_mask.distance_m == pytest.approx(
        res_clean_no_mask.distance_m, abs=1e-5
    )


def test_siglip2_margin_and_is_clutter_score_hardening() -> None:
    """SigLIP2Scores preserves optional margin default and is_clutter_score supports margin."""
    # Backward-compatible construction without pos_minus_neg_margin defaults to None.
    legacy = SigLIP2Scores(
        embeddings=np.zeros((1, 4), dtype=np.float32),
        p_person_bank=np.array([0.8], dtype=np.float32),
        p_person_2p=np.array([0.8], dtype=np.float32),
        p_adult=np.array([0.7], dtype=np.float32),
        is_clutter=np.array([False], dtype=bool),
    )
    assert legacy.pos_minus_neg_margin is None

    # Scalar helper API: dark chair-coat (p_bank=0.46, margin=-0.14) vs real human.
    res_no_margin = is_clutter_score(0.46, bank_thr=0.25)
    assert isinstance(res_no_margin, bool) and res_no_margin is False
    res_with_margin = is_clutter_score(0.46, -0.14, bank_thr=0.25, min_margin=0.0)
    assert isinstance(res_with_margin, bool) and res_with_margin is True
    assert is_clutter_score(0.90, 2.20, bank_thr=0.25, min_margin=0.0) is False
    assert is_clutter_score(0.18, bank_thr=0.25) is True

    # Vectorized API with margin + min_margin.
    probs = np.array([0.92, 0.46, 0.12], dtype=np.float32)
    margins = np.array([2.4, -0.14, -2.0], dtype=np.float32)
    assert is_clutter_score(probs, margins, bank_thr=0.25, min_margin=0.0).tolist() == [
        False,
        True,
        True,
    ]


def test_offline_assoc_stationary_borderline_coat_rejected_while_humans_safe() -> None:
    """Stationary borderline doorway coat (p_bank=0.46) is rejected; seated & moving humans survive."""
    # Verify AssocConfig defaults remain unchanged.
    default_cfg = AssocConfig()
    assert default_cfg.siglip2_clutter_gate is False
    assert default_cfg.clutter_bank_thr == pytest.approx(0.25)
    assert default_cfg.dedup_iou == pytest.approx(0.8)

    emb_p = np.array([1, 0, 0, 0], np.float32)
    emb_coat = np.array([0, 1, 0, 0], np.float32)
    emb_c = np.array([0, 0, 1, 0], np.float32)

    # 40 frames = 7.8 s (>= 5 s) at 5 fps:
    # Det 0: real parent (moving, conf 0.85, p_bank 0.96)
    # Det 1: stationary dark doorway coat (HIGH conf 0.72, 0 motion, p_bank 0.46 < 0.55)
    # Det 2: real still-seated child (conf 0.55, 0 motion, p_bank 0.82 >= 0.79)
    frames_static_coat: list[FrameDetections] = []
    for f in range(40):
        t = f * 0.2
        dx = 6.0 * math.sin(f * 0.3)
        frames_static_coat.append(
            FrameDetections(
                frame_idx=f,
                timestamp_s=t,
                boxes=np.array(
                    [
                        [100 + dx, 80, 220 + dx, 380],  # parent
                        [228, 189, 318, 351],  # stationary doorway coat (P002/camA)
                        [550, 210, 620, 350],  # real seated child
                    ],
                    dtype=np.float32,
                ),
                conf=np.array([0.85, 0.72, 0.55], dtype=np.float32),
                keypoints=np.zeros((3, 17, 3), dtype=np.float32),
                embeddings=np.stack([emb_p, emb_coat, emb_c]),
                clutter_scores=np.array([0.96, 0.46, 0.82], dtype=np.float32),
            )
        )

    gated = associate_two_people(
        frames_static_coat,
        [],
        AssocConfig(siglip2_clutter_gate=True, clutter_bank_thr=0.25),
    )
    used_dets = set(gated["det_index"].tolist())
    assert 1 not in used_dets  # stationary borderline coat rejected!
    assert used_dets == {0, 2}  # parent + seated human child both kept!

    # Moving human with borderline p_bank=0.46 MUST NOT be rejected.
    frames_moving_borderline: list[FrameDetections] = []
    for f in range(40):
        t = f * 0.2
        frames_moving_borderline.append(
            FrameDetections(
                frame_idx=f,
                timestamp_s=t,
                boxes=np.array(
                    [
                        [100, 80, 220, 380],  # parent
                        [350 + 4.0 * f, 200, 420 + 4.0 * f, 340],  # moving child
                    ],
                    dtype=np.float32,
                ),
                conf=np.array([0.85, 0.65], dtype=np.float32),
                keypoints=np.zeros((2, 17, 3), dtype=np.float32),
                embeddings=np.stack([emb_p, emb_c]),
                clutter_scores=np.array([0.95, 0.46], dtype=np.float32),
            )
        )
    gated_moving = associate_two_people(
        frames_moving_borderline,
        [],
        AssocConfig(siglip2_clutter_gate=True, clutter_bank_thr=0.25),
    )
    assert set(gated_moving["role"].tolist()) == {"parent", "child"}
    assert set(gated_moving["det_index"].tolist()) == {0, 1}


def test_dedup_frame_closeup_duplicate_guard_and_lap_child_preservation() -> None:
    """Close-up duplicate boxes are collapsed while lap child and hugging dyad survive."""
    cfg = AssocConfig()
    emb = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)

    # 1. Close-up adult filling frame (469x430 & 416x461, IoU ~ 0.773 >= 0.75) with no keypoints.
    f_high_iou = FrameDetections(
        frame_idx=0,
        timestamp_s=0.0,
        boxes=np.array([[80, 50, 549, 480], [130, 40, 546, 501]], dtype=np.float32),
        conf=np.array([0.88, 0.72], dtype=np.float32),
        keypoints=np.zeros((2, 17, 3), dtype=np.float32),
        embeddings=emb,
    )
    assert dedup_frame(f_high_iou, cfg).tolist() == [0]

    # 2. Close-up duplicate with IoU ~ 0.691 (in [0.65, 0.75)) + overlapping torso center
    #    (< 0.15*min_h), even when peripheral limb keypoints differ so OKS < 0.5.
    kps_torso = np.zeros((2, 17, 3), dtype=np.float32)
    # Shared torso center around (320, 240), offset by 10 px (< 0.15 * 430 = 64.5 px)
    for k, (x, y) in (
        (5, (250, 180)),
        (6, (390, 180)),
        (11, (260, 300)),
        (12, (380, 300)),
    ):
        kps_torso[0, k] = [x, y, 0.9]
        kps_torso[1, k] = [x + 10.0, y + 5.0, 0.9]
    # Widely disagreeing arms/legs so overall OKS stays below 0.5
    for k in (7, 8, 9, 10, 13, 14, 15, 16):
        kps_torso[0, k] = [100.0, 100.0, 0.9]
        kps_torso[1, k] = [500.0, 460.0, 0.9]
    f_torso_dup = FrameDetections(
        frame_idx=1,
        timestamp_s=0.2,
        boxes=np.array([[80, 50, 549, 480], [175, 40, 591, 501]], dtype=np.float32),
        conf=np.array([0.88, 0.72], dtype=np.float32),
        keypoints=kps_torso,
        embeddings=emb,
    )
    assert dedup_frame(f_torso_dup, cfg).tolist() == [0]

    # 3. Smaller lap child 100% inside larger parent box MUST NEVER be suppressed!
    f_lap = FrameDetections(
        frame_idx=2,
        timestamp_s=0.4,
        boxes=np.array([[100, 80, 320, 440], [155, 200, 265, 390]], dtype=np.float32),
        conf=np.array([0.92, 0.65], dtype=np.float32),
        keypoints=np.zeros((2, 17, 3), dtype=np.float32),
        embeddings=emb,
    )
    assert sorted(dedup_frame(f_lap, cfg).tolist()) == [0, 1]

    # 4. Two similar-sized people hugging side-by-side (IoU ~ 0.691 in [0.65, 0.75)) with
    #    distinct torso centers (>= 0.15 * min_h apart) and different skeletons MUST both survive!
    kps_hug = np.zeros((2, 17, 3), dtype=np.float32)
    for k, (x, y) in (
        (5, (200, 180)),
        (6, (280, 180)),
        (11, (210, 300)),
        (12, (270, 300)),
    ):
        kps_hug[0, k] = [x, y, 0.9]
        kps_hug[1, k] = [x + 180.0, y, 0.9]  # torso center shifted 180 px >> 0.15 * 430
    f_hug = FrameDetections(
        frame_idx=3,
        timestamp_s=0.6,
        boxes=np.array([[80, 50, 549, 480], [175, 40, 591, 501]], dtype=np.float32),
        conf=np.array([0.88, 0.80], dtype=np.float32),
        keypoints=kps_hug,
        embeddings=emb,
    )
    assert sorted(dedup_frame(f_hug, cfg).tolist()) == [0, 1]
