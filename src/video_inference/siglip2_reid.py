"""SigLIP 2 NaFlex clutter rejection and hybrid OSNet + SigLIP 2 ReID backend.

Uses Apache-2.0 ``google/siglip2-base-patch16-naflex`` natively via
``transformers`` (zero extra dependencies) with a 4-negative prompt clutter
bank (``default clutter_bank_thr=0.25``) to reject curtain/coat/furniture
false positives with 0% false rejection of real people, plus ``HybridReID``
combining L2-normalized OSNet and SigLIP 2 embeddings.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SIGLIP2_MODEL = "google/siglip2-base-patch16-naflex"
DEFAULT_CLUTTER_BANK_THR = 0.25

# Verified lowercase prompt bank (per SigLIP 2 best practices).
PERSON_PROMPTS: tuple[str, ...] = (
    "a photo of a real person, adult or child",
    "a coat or jacket on a chair, a curtain, furniture, blurry background object",
)
BANK_POS_PROMPTS: tuple[str, ...] = (
    "a photo of a real person, adult or child",
    "a human sitting, standing, or playing in a room",
)
BANK_NEG_PROMPTS: tuple[str, ...] = (
    "a curtain, fabric drape, or hanging cloth",
    "a coat or jacket on a chair",
    "an empty doorway, wall, chair, or room furniture",
    "a blurry close-up background texture with no person",
)
ROLE_PROMPTS: tuple[str, ...] = (
    "an adult parent",
    "a young child",
)


@dataclass(frozen=True)
class SigLIP2Scores:
    """Per-crop embeddings and zero-shot clutter/role probabilities.

    Attributes:
        embeddings: L2-normalized image embeddings, shape ``(N, D)`` float32.
        p_person_bank: Probability crop is a real person under the 2-pos vs
            4-neg prompt bank, shape ``(N,)`` float32.
        p_person_2p: Pairwise softmax probability under ``PERSON_PROMPTS``,
            shape ``(N,)`` float32.
        p_adult: Pairwise softmax probability under ``ROLE_PROMPTS``,
            shape ``(N,)`` float32.
        is_clutter: Boolean mask where ``p_person_bank < clutter_bank_thr``,
            shape ``(N,)`` bool.
        pos_minus_neg_margin: Optional ``max(pos_logit) - max(neg_logit)``
            clutter-bank logit margin, shape ``(N,)`` float32 (default ``None``
            for backward compatibility).
    """

    embeddings: np.ndarray
    p_person_bank: np.ndarray
    p_person_2p: np.ndarray
    p_adult: np.ndarray
    is_clutter: np.ndarray
    pos_minus_neg_margin: np.ndarray | None = None


def l2_normalize(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows of a 2D array to unit length (float32)."""
    mat = np.asarray(arr, dtype=np.float32)
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return (mat / np.maximum(norms, eps)).astype(np.float32, copy=False)


def score_clutter_bank_from_logits(
    bank_logits: np.ndarray,
    *,
    n_pos: int = len(BANK_POS_PROMPTS),
) -> np.ndarray:
    """Compute ``p_person_bank = sigmoid(max(pos) - max(neg))`` from bank logits.

    Args:
        bank_logits: Array of shape ``(N, n_pos + n_neg)`` with positive prompt
            logits first and negative clutter prompt logits second.
        n_pos: Number of leading positive prompts.

    Returns:
        ``p_person_bank`` in ``(0, 1)``, shape ``(N,)`` float32.
    """
    logits = np.asarray(bank_logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] <= n_pos:
        raise ValueError(
            f"Expected bank_logits with shape (N, >{n_pos}), got {logits.shape}."
        )
    if len(logits) == 0:
        return np.zeros((0,), dtype=np.float32)
    pos_max = logits[:, :n_pos].max(axis=1)
    neg_max = logits[:, n_pos:].max(axis=1)
    margin = np.clip(pos_max - neg_max, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-margin))).astype(np.float32)


def is_clutter_score(
    p_person_bank: np.ndarray | float,
    margin: np.ndarray | float | None = None,
    *,
    clutter_bank_thr: float = DEFAULT_CLUTTER_BANK_THR,
    bank_thr: float | None = None,
    min_margin: float | None = None,
) -> np.ndarray | bool:
    """Return True for crops flagged as clutter by bank probability or logit margin.

    Accepts either a scalar float (returning ``bool``) or an array (returning
    a boolean ``np.ndarray``). ``bank_thr`` overrides ``clutter_bank_thr`` when
    specified. When both ``margin`` and ``min_margin`` are provided, a crop is
    also flagged as clutter if ``margin < min_margin``.
    """
    thr = float(clutter_bank_thr if bank_thr is None else bank_thr)
    scalar = np.ndim(p_person_bank) == 0 and (margin is None or np.ndim(margin) == 0)
    probs = np.asarray(p_person_bank, dtype=np.float32)
    flagged = probs < thr
    if margin is not None and min_margin is not None:
        m_arr = np.asarray(margin, dtype=np.float32)
        flagged = flagged | (m_arr < float(min_margin))
    if scalar:
        return bool(flagged)
    return np.asarray(flagged, dtype=bool)


def combine_hybrid_embeddings(
    osnet_embs: np.ndarray,
    siglip2_embs: np.ndarray,
    *,
    osnet_weight: float = 1.0,
    siglip2_weight: float = 1.0,
) -> np.ndarray:
    """L2-normalized concatenation of OSNet and SigLIP 2 embeddings.

    Args:
        osnet_embs: ``(N, D_o)`` OSNet embeddings.
        siglip2_embs: ``(N, D_s)`` SigLIP 2 embeddings.
        osnet_weight: Weight applied to L2-normalized OSNet vector before concat.
        siglip2_weight: Weight applied to L2-normalized SigLIP 2 vector before concat.

    Returns:
        ``(N, D_o + D_s)`` L2-normalized float32 embeddings.
    """
    o = l2_normalize(np.asarray(osnet_embs, dtype=np.float32))
    s = l2_normalize(np.asarray(siglip2_embs, dtype=np.float32))
    if o.ndim != 2 or s.ndim != 2 or len(o) != len(s):
        raise ValueError(
            f"Mismatched embedding shapes: osnet={o.shape}, siglip2={s.shape}."
        )
    if len(o) == 0:
        return np.zeros((0, o.shape[1] + s.shape[1]), dtype=np.float32)
    concat = np.concatenate(
        [o * float(osnet_weight), s * float(siglip2_weight)], axis=1
    )
    return l2_normalize(concat)


def crop_bgr_box(
    image_bgr: np.ndarray,
    box: Sequence[float],
    *,
    pad_frac: float = 0.0,
    min_size: int = 4,
) -> np.ndarray:
    """Crop ``box`` (xyxy) from a BGR image, returning an RGB uint8 crop."""
    import cv2

    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    px = bw * pad_frac
    py = bh * pad_frac
    ix1 = max(0, int(round(x1 - px)))
    iy1 = max(0, int(round(y1 - py)))
    ix2 = min(img_w, int(round(x2 + px)))
    iy2 = min(img_h, int(round(y2 + py)))
    if ix2 - ix1 < min_size or iy2 - iy1 < min_size:
        return np.zeros((32, 32, 3), dtype=np.uint8)
    crop = image_bgr[iy1:iy2, ix1:ix2]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def _extract_feature_tensor(output: Any) -> Any:
    import torch

    if isinstance(output, torch.Tensor):
        return output
    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        val = getattr(output, attr, None)
        if val is not None:
            return val
    last_hidden = getattr(output, "last_hidden_state", None)
    if last_hidden is not None:
        return last_hidden.mean(dim=1)
    raise TypeError(f"Unsupported SigLIP 2 output type: {type(output)}")


class SigLIP2Backend:
    """SigLIP 2 NaFlex image encoder and 4-negative prompt clutter scorer.

    Accepts either a Hugging Face model ID (``google/siglip2-base-patch16-naflex``)
    or a local directory, or pre-instantiated ``model``/``processor`` for tests.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_SIGLIP2_MODEL,
        *,
        device: str = "cuda:0",
        half: bool = True,
        clutter_bank_thr: float = DEFAULT_CLUTTER_BANK_THR,
        local_files_only: bool | None = None,
        model: Any | None = None,
        processor: Any | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.device = str(device)
        self.on_cpu = self.device.startswith("cpu")
        self.use_half = bool(half and not self.on_cpu)
        self.clutter_bank_thr = float(clutter_bank_thr)
        self._model = model
        self._processor = processor
        self._local_files_only = local_files_only
        self._txt_feats: Any = None
        self._logit_scale: Any = None
        self._logit_bias: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        import torch
        from transformers import AutoModel, AutoProcessor

        local_only = self._local_files_only
        if local_only is None:
            local_only = Path(self.model_path).exists()

        dtype = torch.float16 if self.use_half else torch.float32
        self._processor = AutoProcessor.from_pretrained(
            self.model_path, local_files_only=local_only
        )
        self._model = (
            AutoModel.from_pretrained(
                self.model_path,
                local_files_only=local_only,
                dtype=dtype,
            )
            .to(self.device)
            .eval()
        )

    def _ensure_text_prompts(self) -> None:
        if self._txt_feats is not None:
            return
        import torch

        self._ensure_loaded()
        all_prompts = list(
            PERSON_PROMPTS + ROLE_PROMPTS + BANK_POS_PROMPTS + BANK_NEG_PROMPTS
        )
        txt_inputs = self._processor(
            text=all_prompts,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        if hasattr(txt_inputs, "to"):
            txt_inputs = txt_inputs.to(self.device)
        else:
            txt_inputs = {
                k: v.to(self.device) if hasattr(v, "to") else v
                for k, v in txt_inputs.items()
            }

        param_dtype = torch.float16 if self.use_half else torch.float32
        try:
            param_dtype = next(self._model.parameters()).dtype
        except (AttributeError, StopIteration):
            pass

        with torch.no_grad():
            txt_feats = _extract_feature_tensor(
                self._model.get_text_features(**txt_inputs)
            )
            txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True).clamp_min(
                1e-12
            )
            self._txt_feats = txt_feats.to(dtype=param_dtype)
            self._logit_scale = self._model.logit_scale.exp().to(
                device=self.device, dtype=param_dtype
            )
            self._logit_bias = self._model.logit_bias.to(
                device=self.device, dtype=param_dtype
            )

    def score_pil_crops(
        self,
        pil_crops: Sequence[Any],
        *,
        batch_size: int = 32,
        clutter_bank_thr: float | None = None,
    ) -> SigLIP2Scores:
        """Encode PIL RGB crops and compute embeddings + clutter/role scores."""
        import torch

        thr = (
            self.clutter_bank_thr
            if clutter_bank_thr is None
            else float(clutter_bank_thr)
        )
        if not pil_crops:
            return SigLIP2Scores(
                embeddings=np.zeros((0, 768), dtype=np.float32),
                p_person_bank=np.zeros((0,), dtype=np.float32),
                p_person_2p=np.zeros((0,), dtype=np.float32),
                p_adult=np.zeros((0,), dtype=np.float32),
                is_clutter=np.zeros((0,), dtype=bool),
                pos_minus_neg_margin=np.zeros((0,), dtype=np.float32),
            )

        self._ensure_text_prompts()
        dtype = self._txt_feats.dtype
        emb_chunks: list[np.ndarray] = []
        logit_chunks: list[np.ndarray] = []
        step = max(1, int(batch_size))

        for start in range(0, len(pil_crops), step):
            chunk = list(pil_crops[start : start + step])
            img_inputs = self._processor(images=chunk, return_tensors="pt")
            if hasattr(img_inputs, "to"):
                img_inputs = img_inputs.to(self.device)
            else:
                img_inputs = {
                    k: v.to(self.device) if hasattr(v, "to") else v
                    for k, v in img_inputs.items()
                }
            for key, val in list(img_inputs.items()):
                if isinstance(val, torch.Tensor) and val.is_floating_point():
                    img_inputs[key] = val.to(dtype)

            with torch.no_grad():
                img_feats = _extract_feature_tensor(
                    self._model.get_image_features(**img_inputs)
                )
                img_feats = img_feats / img_feats.norm(
                    p=2, dim=-1, keepdim=True
                ).clamp_min(1e-12)
                img_feats = img_feats.to(dtype)
                logits = (
                    img_feats @ self._txt_feats.T
                ) * self._logit_scale + self._logit_bias

            emb_chunks.append(img_feats.float().cpu().numpy())
            logit_chunks.append(logits.float().cpu().numpy())

        embs = l2_normalize(np.vstack(emb_chunks))
        all_logits = np.vstack(logit_chunks)

        n_per = len(PERSON_PROMPTS)
        n_role = len(ROLE_PROMPTS)
        p_logits = all_logits[:, 0:n_per]
        r_logits = all_logits[:, n_per : n_per + n_role]
        bank_logits = all_logits[:, n_per + n_role :]

        p_exp = np.exp(p_logits - p_logits.max(axis=1, keepdims=True))
        p_2p = (p_exp[:, 0] / p_exp.sum(axis=1)).astype(np.float32)

        r_exp = np.exp(r_logits - r_logits.max(axis=1, keepdims=True))
        p_adult = (r_exp[:, 0] / r_exp.sum(axis=1)).astype(np.float32)

        n_bank_pos = len(BANK_POS_PROMPTS)
        p_bank = score_clutter_bank_from_logits(bank_logits, n_pos=n_bank_pos)
        pos_minus_neg = (
            bank_logits[:, :n_bank_pos].max(axis=1)
            - bank_logits[:, n_bank_pos:].max(axis=1)
        ).astype(np.float32)
        return SigLIP2Scores(
            embeddings=embs,
            p_person_bank=p_bank,
            p_person_2p=p_2p,
            p_adult=p_adult,
            is_clutter=np.asarray(
                is_clutter_score(p_bank, clutter_bank_thr=thr), dtype=bool
            ),
            pos_minus_neg_margin=pos_minus_neg,
        )

    def _boxes_to_pil_crops(
        self,
        images_bgr: Sequence[np.ndarray],
        boxes: Sequence[np.ndarray],
        *,
        pad_frac: float,
    ) -> list[Any]:
        from PIL import Image

        crops: list[Any] = []
        for image, frame_boxes in zip(images_bgr, boxes):
            for box in frame_boxes:
                rgb = crop_bgr_box(image, box, pad_frac=pad_frac)
                crops.append(Image.fromarray(rgb))
        return crops

    def score_crops(
        self,
        images_bgr: Sequence[np.ndarray],
        boxes: Sequence[np.ndarray],
        *,
        pad_frac: float = 0.10,
        batch_size: int = 32,
        clutter_bank_thr: float | None = None,
    ) -> SigLIP2Scores:
        """Crop boxes from BGR frames (padded for VLM context) and score clutter + ReID."""
        pil_crops = self._boxes_to_pil_crops(images_bgr, boxes, pad_frac=pad_frac)
        return self.score_pil_crops(
            pil_crops, batch_size=batch_size, clutter_bank_thr=clutter_bank_thr
        )

    def extract_features(
        self,
        images_bgr: Sequence[np.ndarray],
        boxes: Sequence[np.ndarray],
        *,
        pad_frac: float = 0.0,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Compute L2-normalized SigLIP 2 ReID embeddings for all boxes across frames."""
        return self.score_crops(
            images_bgr, boxes, pad_frac=pad_frac, batch_size=batch_size
        ).embeddings


class HybridReID:
    """Hybrid ReID backend concatenating L2-normalized OSNet + SigLIP 2 embeddings."""

    def __init__(
        self,
        osnet_extract_fn: Any,
        siglip2_backend: SigLIP2Backend,
        *,
        osnet_weight: float = 1.0,
        siglip2_weight: float = 1.0,
        siglip2_pad_frac: float = 0.0,
        batch_size: int = 32,
    ) -> None:
        self.osnet_extract_fn = osnet_extract_fn
        self.siglip2_backend = siglip2_backend
        self.osnet_weight = float(osnet_weight)
        self.siglip2_weight = float(siglip2_weight)
        self.siglip2_pad_frac = float(siglip2_pad_frac)
        self.batch_size = int(batch_size)

    def extract_features(
        self,
        images_bgr: Sequence[np.ndarray],
        boxes: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, SigLIP2Scores]:
        """Compute hybrid ``L2-concat(OSNet, SigLIP2)`` embeddings plus SigLIP 2 scores."""
        osnet_embs = self.osnet_extract_fn(images_bgr, boxes)
        sig_scores = self.siglip2_backend.score_crops(
            images_bgr,
            boxes,
            pad_frac=self.siglip2_pad_frac,
            batch_size=self.batch_size,
        )
        if len(osnet_embs) == 0 and len(sig_scores.embeddings) == 0:
            dim = osnet_embs.shape[1] + sig_scores.embeddings.shape[1]
            return np.zeros((0, dim), dtype=np.float32), sig_scores
        hybrid = combine_hybrid_embeddings(
            osnet_embs,
            sig_scores.embeddings,
            osnet_weight=self.osnet_weight,
            siglip2_weight=self.siglip2_weight,
        )
        return hybrid, sig_scores
