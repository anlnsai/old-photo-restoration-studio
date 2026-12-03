"""Unit tests for Stage 2 damage detection, tiled inference, and reference masks (no GPU/weights)."""

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.damage_detection import (
    DamageDetectionUNet,
    DamageDetector,
    OpenCVDamageDetector,
    predict_damage_mask_tiled,
)
from src.detector_finetune import MaskCrops
from src.reference_masks import mask_scores, reference_mask


class _BrightPixelDetectorNet(nn.Module):
    """Deterministic surrogate U-Net returning high logits for pixels > 0.8."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lum = x.mean(dim=1, keepdim=True)
        return (lum - 0.8) * 30.0


def test_damage_detection_unet_forward_shape():
    net = DamageDetectionUNet(in_channels=3, out_channels=1).eval()
    with torch.no_grad():
        out_even = net(torch.zeros(2, 3, 64, 64))
        out_odd = net(torch.zeros(1, 3, 70, 90))
    assert out_even.shape == (2, 1, 64, 64)
    assert out_odd.shape == (1, 1, 70, 90)


def test_predict_damage_mask_tiled_blends_and_filters_small_specks():
    net = _BrightPixelDetectorNet()
    img = np.full((96, 112, 3), 40, dtype=np.uint8)
    # 5x5 bright block (area=25 >= min_blob_area=6) -> kept
    img[30:35, 40:45] = 250
    # 1x2 tiny speck (area=2 < min_blob_area=6) -> filtered out
    img[10, 10:12] = 250

    mask, prob = predict_damage_mask_tiled(
        net,
        img,
        device=torch.device("cpu"),
        tile_size=64,
        overlap=16,
        threshold=0.5,
        dilate_radius=1,
        min_blob_area=6,
    )
    assert mask.shape == (96, 112) and mask.dtype == np.uint8
    assert prob.shape == (96, 112) and prob.dtype == np.float32
    assert set(np.unique(mask).tolist()).issubset({0, 1})
    assert mask[32, 42] == 1
    assert mask[10, 10] == 0
    assert prob[10, 10] > 0.8


def test_damage_detector_without_checkpoint_populates_last_prob_map():
    det = DamageDetector(checkpoint_path=None, device="cpu", tile_size=32, overlap=8)
    img = np.full((40, 48, 3), 120, dtype=np.uint8)
    mask = det.predict(img)
    assert mask.shape == (40, 48)
    assert mask.dtype == np.uint8
    assert det.last_prob_map is not None
    assert det.last_prob_map.shape == (40, 48)


def test_opencv_damage_detector_flags_bright_and_dark_scratches_only():
    clean = np.full((64, 64, 3), 128, dtype=np.uint8)
    det = OpenCVDamageDetector(threshold=38, dilate_radius=1)
    assert det.predict(clean).sum() == 0

    damaged = clean.copy()
    cv2.line(damaged, (8, 8), (56, 8), (245, 245, 245), thickness=1)
    cv2.line(damaged, (8, 48), (56, 48), (10, 10, 10), thickness=1)
    mask = det.predict(damaged)
    assert mask[8, 32] == 1
    assert mask[48, 32] == 1
    assert mask[28, 32] == 0


def test_reference_mask_ignores_global_tone_shift_and_finds_local_scratch():
    grad = np.linspace(40, 200, 96, dtype=np.float32)[None, :, None]
    clean = np.clip(np.broadcast_to(grad, (96, 96, 3)), 0, 255).astype(np.uint8)
    # Apply global sepia/fading tone shift; no physical damage -> empty reference mask
    faded = np.clip(clean.astype(np.float32) * 0.7 + np.array([25.0, 18.0, 8.0]), 0, 255).astype(np.uint8)
    assert reference_mask(faded, clean).sum() == 0

    damaged = faded.copy()
    cv2.line(damaged, (16, 48), (80, 48), (250, 250, 250), thickness=2)
    ref = reference_mask(damaged, clean, grow=1)
    assert ref[48, 48] == 1
    assert ref[10, 10] == 0

    recall, precision, iou = mask_scores(ref, ref)
    assert (recall, precision, iou) == (1.0, 1.0, 1.0)


def test_mask_crops_dataset_shape_and_range():
    images = np.full((2, 64, 64, 3), 128, dtype=np.uint8)
    masks = np.ones((2, 64, 64), dtype=np.uint8)
    ds = MaskCrops(images, masks, size=32, crops_per_epoch=5)
    assert len(ds) == 5
    im_t, m_t = ds[0]
    assert im_t.shape == (3, 32, 32) and im_t.dtype == torch.float32
    assert m_t.shape == (1, 32, 32) and m_t.dtype == torch.float32
    assert torch.allclose(m_t, torch.ones((1, 32, 32)))
