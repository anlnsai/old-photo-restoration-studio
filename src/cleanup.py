"""Two optional clean-up steps around colorization, re-implemented from the description in the colorization notes
(the notes describe ``remove_crack.py`` and ``tone_fix.py`` and give their settings; their code was not available).

* ``remove_bright_cracks``: large, long, thin bright cracks on dark areas are colorized like everything else (a white
  crack comes out yellow), so they are removed before colorizing. A white top-hat finds thin bright structures; only long,
  thin connected components whose surroundings are dark are kept, which protects fur and bright objects next to a crack;
  the result is inpainted. It cannot see a crack over a white area (white on white).
* ``clamp_chroma``: DDColor invents hues in low-color scenes (snow, night, fog). Clamping the Lab chroma at a maximum
  keeps its color but limits how strong any hue can be, and leaves lightness unchanged.

Both work on uint8 RGB arrays. Their settings are the ones named in the notes.
"""

from __future__ import annotations

import cv2
import numpy as np


def bright_crack_mask(image: np.ndarray, kernel: int = 21, thresh: int = 60, max_bg: int = 110,
                      min_length: int = 150, max_width: int = 16) -> np.ndarray:
    """H x W uint8 mask (1 = crack). ``kernel`` must be wider than the crack; ``max_bg`` is the brightest
    surrounding (0-255) that still counts as a dark area; ``min_length`` is the shortest crack kept, in pixels."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)                    # thin bright structures
    cand = (tophat > thresh).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    mask = np.zeros_like(cand)
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kernel + 1, 2 * kernel + 1))
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        length = max(w, h)
        if length < min_length or area / max(length, 1) > max_width:        # keep long, thin components only
            continue
        comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        pad = 2 * kernel + 1
        ys, xs = max(y - pad, 0), max(x - pad, 0)
        full = np.zeros((min(y + h + pad, gray.shape[0]) - ys, min(x + w + pad, gray.shape[1]) - xs), np.uint8)
        full[y - ys:y - ys + h, x - xs:x - xs + w] = comp
        ring = cv2.dilate(full, ring_k) & (1 - full)
        if ring.sum() == 0 or float(gray[ys:ys + full.shape[0], xs:xs + full.shape[1]][ring > 0].mean()) > max_bg:
            continue                                                         # not on a dark area
        mask[ys:ys + full.shape[0], xs:xs + full.shape[1]] |= full
    return cv2.dilate(mask, np.ones((5, 5), np.uint8))


def remove_bright_cracks(image: np.ndarray, **kwargs) -> np.ndarray:
    """Inpaint long, thin bright cracks on dark areas (see ``bright_crack_mask``). Returns the image unchanged if none."""
    mask = bright_crack_mask(image, **kwargs)
    if not mask.any():
        return image
    bgr = cv2.inpaint(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), mask * 255, 3, cv2.INPAINT_TELEA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def clamp_chroma(image: np.ndarray, max_chroma: float = 10.0) -> np.ndarray:
    """Limit the Lab chroma sqrt(a^2 + b^2) of every pixel to ``max_chroma``; lightness is unchanged."""
    from skimage.color import lab2rgb, rgb2lab

    lab = rgb2lab(image)
    c = np.hypot(lab[..., 1], lab[..., 2])
    scale = np.minimum(1.0, max_chroma / np.maximum(c, 1e-6))
    lab[..., 1] *= scale
    lab[..., 2] *= scale
    return np.clip(lab2rgb(lab) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def average_chroma(images: list) -> np.ndarray:
    """Average the Lab color channels ``a`` and ``b`` of several colorizations of the same photo.

    Lightness is taken from the first image (colorizers keep the photo's own lightness, so they agree on it). Two
    checkpoints make partly independent color errors, so their average can be closer to the true color than either.
    """
    from skimage.color import lab2rgb, rgb2lab

    labs = [rgb2lab(im) for im in images]
    out = labs[0].copy()
    out[..., 1:] = np.mean([lab[..., 1:] for lab in labs], axis=0)
    return np.clip(lab2rgb(out) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def tint_hint(colorized: np.ndarray, tinted: np.ndarray, weight: float) -> np.ndarray:
    """Mix the color of a tinted photo (a sepia print or a faded color photo) into a colorization.

    ``a`` and ``b`` become ``(1 - weight) * colorized + weight * tinted`` (both in Lab, same size); lightness is the
    colorization's. A sepia print's tint is only a rough hint of the true colors, so ``weight`` should be small.
    """
    from skimage.color import lab2rgb, rgb2lab

    if weight <= 0.0:
        return colorized
    lab = rgb2lab(colorized)
    lab[..., 1:] = (1.0 - weight) * lab[..., 1:] + weight * rgb2lab(tinted)[..., 1:]
    return np.clip(lab2rgb(lab) * 255.0 + 0.5, 0, 255).astype(np.uint8)


__all__ = ["bright_crack_mask", "remove_bright_cracks", "clamp_chroma", "average_chroma", "tint_hint"]
