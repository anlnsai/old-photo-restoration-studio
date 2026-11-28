"""Image-quality metrics shared by every notebook, the tests and the demo.

Two groups live here:

* Luminance metrics for the repair stage (notebook 03): ``psnr_y``, ``ssim_y``, ``masked_psnr_y``, ``LPIPSMetric``.
* Full-colour and mask metrics for colorization, enhancement and the whole pipeline (notebooks 04-06):
  ``psnr``, ``ssim``, ``lpips_distance``, ``delta_e``, ``colorfulness``, ``iou_f1``, ``image_metrics``.

Image-quality metrics shared by the repair notebook (03) and the pipeline evaluation.

All functions take H x W x 3 uint8 RGB arrays.

Why luminance: OpenPhoto Restore's damage pipeline turns every photo grayscale (and
sometimes sepia), while the reference is in colour. Colour is the colorization stage's
job (DDColor, notebook 04), so the repair stage is scored on luminance (ITU-R BT.601 Y). Scoring
repair in RGB would mostly measure the missing colour, which no repair method adds.

* ``psnr_y`` / ``ssim_y``: full-image PSNR and SSIM on luminance.
* ``masked_psnr_y``: PSNR on luminance inside the damage mask only. This is the
  like-for-like comparison between methods that only touch masked pixels and methods
  that change every pixel (NLM + CLAHE, the Wan et al. network).
* ``LPIPSMetric``: real LPIPS (Zhang et al., 2018, AlexNet backbone, ``lpips`` package),
  computed on the luminance image repeated to 3 channels. It is not used as a training
  loss anywhere in this project.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from skimage.metrics import structural_similarity

PSNR_CAP = 100.0  # dB, returned for identical images so means stay finite


def to_luma(image_u8: np.ndarray) -> np.ndarray:
    """RGB uint8 -> float64 luminance Y in [0, 255] (ITU-R BT.601)."""
    img = image_u8.astype(np.float64)
    if img.ndim == 2:
        return img
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def luma_rgb_u8(image_u8: np.ndarray) -> np.ndarray:
    """Grayscale version of an RGB image, still H x W x 3 uint8 (used as the repair target)."""
    y = np.clip(np.round(to_luma(image_u8)), 0, 255).astype(np.uint8)
    return np.repeat(y[..., None], 3, axis=2)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return PSNR_CAP
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def psnr_y(pred_u8: np.ndarray, target_u8: np.ndarray) -> float:
    return _psnr(to_luma(pred_u8), to_luma(target_u8))


def psnr_rgb(pred_u8: np.ndarray, target_u8: np.ndarray) -> float:
    return _psnr(pred_u8.astype(np.float64), target_u8.astype(np.float64))


def masked_psnr_y(pred_u8: np.ndarray, target_u8: np.ndarray, mask: np.ndarray) -> float:
    """Luminance PSNR over pixels where ``mask > 0``. Returns NaN for an empty mask."""
    m = mask > 0
    if not m.any():
        return float("nan")
    return _psnr(to_luma(pred_u8)[m], to_luma(target_u8)[m])


def ssim_y(pred_u8: np.ndarray, target_u8: np.ndarray) -> float:
    return float(
        structural_similarity(
            to_luma(pred_u8), to_luma(target_u8), data_range=255.0, gaussian_weights=True,
            sigma=1.5, use_sample_covariance=False,
        )
    )


class LPIPSMetric:
    """Real LPIPS distance (lower is better) on luminance images."""

    def __init__(self, device: Optional[torch.device] = None, net: str = "alex"):
        import lpips  # pip install lpips

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = lpips.LPIPS(net=net, verbose=False).to(self.device).eval()

    def _prep(self, image_u8: np.ndarray) -> torch.Tensor:
        y = to_luma(image_u8).astype(np.float32) / 127.5 - 1.0  # LPIPS expects [-1, 1]
        t = torch.from_numpy(y)[None, None].repeat(1, 3, 1, 1)
        return t.to(self.device)

    @torch.no_grad()
    def __call__(self, pred_u8: np.ndarray, target_u8: np.ndarray) -> float:
        return float(self.model(self._prep(pred_u8), self._prep(target_u8)).item())


# ---- full-colour and mask metrics (colorization, enhancement, whole pipeline) ----

_LPIPS_MODELS: dict = {}


def _check_pair(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"image shapes differ: {a.shape} vs {b.shape}")


def psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB. Identical images return ``inf``."""
    _check_pair(pred, target)
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(data_range ** 2 / mse))


def ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 255.0) -> float:
    """Structural similarity (Wang et al., 2004), averaged over colour channels."""
    from skimage.metrics import structural_similarity

    _check_pair(pred, target)
    channel_axis = 2 if pred.ndim == 3 else None
    return float(structural_similarity(target, pred, channel_axis=channel_axis, data_range=data_range))


def lpips_distance(pred: np.ndarray, target: np.ndarray, device: Optional[str] = None, net: str = "alex") -> float:
    """Learned perceptual image patch similarity (Zhang et al., 2018). Lower is better."""
    import lpips
    import torch

    _check_pair(pred, target)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (net, device)
    if key not in _LPIPS_MODELS:
        _LPIPS_MODELS[key] = lpips.LPIPS(net=net, verbose=False).to(device).eval()
    model = _LPIPS_MODELS[key]

    def to_tensor(x: np.ndarray):
        return (torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float() / 127.5 - 1).unsqueeze(0).to(device)

    with torch.inference_mode():
        return float(model(to_tensor(pred), to_tensor(target)).item())


def delta_e(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean CIEDE2000 colour difference in Lab space (about 1 is barely visible)."""
    from skimage.color import deltaE_ciede2000, rgb2lab

    _check_pair(pred, target)
    return float(deltaE_ciede2000(rgb2lab(target), rgb2lab(pred)).mean())


def colorfulness(rgb: np.ndarray) -> float:
    """Hasler and Susstrunk (2003) colourfulness. Near 0 for gray, higher for vivid images."""
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def iou_f1(pred_mask: np.ndarray, true_mask: np.ndarray, eps: float = 1e-6) -> Dict[str, float]:
    """IoU and F1 (Dice) of two binary damage masks. Two empty masks score 1.0."""
    _check_pair(pred_mask, true_mask)
    p, t = pred_mask.astype(bool), true_mask.astype(bool)
    inter = float(np.logical_and(p, t).sum())
    union = float(np.logical_or(p, t).sum())
    total = float(p.sum() + t.sum())
    if union == 0:
        return {"iou": 1.0, "f1": 1.0}
    return {"iou": (inter + eps) / (union + eps), "f1": (2 * inter + eps) / (total + eps)}


def image_metrics(pred: np.ndarray, target: np.ndarray, device: Optional[str] = None) -> Dict[str, float]:
    """PSNR, SSIM and LPIPS in one call (repair, enhancement, whole pipeline)."""
    return {
        "psnr": psnr(pred, target),
        "ssim": ssim(pred, target),
        "lpips": lpips_distance(pred, target, device=device),
    }

__all__ = [
    "PSNR_CAP",
    "to_luma",
    "luma_rgb_u8",
    "psnr_y",
    "psnr_rgb",
    "masked_psnr_y",
    "ssim_y",
    "LPIPSMetric",
    "psnr",
    "ssim",
    "lpips_distance",
    "delta_e",
    "colorfulness",
    "iou_f1",
    "image_metrics",
]
