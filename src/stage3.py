"""Loads Stage 3 (repair), so later stages can start from its output.

Pipeline order:  photo -> Stage 2 detector -> Stage 3 repair -> colorize (04) -> enhance (05).

Stage 3 = damage detector fine-tuned on OpenPhoto and real damage (threshold 0.6) + learned tone correction + LaMa
inpainting.

The default is :class:`ColorPreservingRepair` (notebook 03, section 16): a color photo is changed only where damage is found,
gray and sepia photos get tone correction + LaMa as in notebook 03, and on color photos a mask guard drops large
detected regions, which on real scans are mostly text, edges and smooth areas. ``fix_fading=True`` also corrects fading
on a color photo. ``load_repair_pipeline(mode="shipped")`` returns the notebook-03 pipeline, which grays every
photo. The model classes are Diaesh's (``src/inpaint.py``, ``src/tone.py``); the detector is Sai's
(``src/damage_detection.py``); ``ChromaKeepingRepair`` is Ashok's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ADAPTED_DETECTOR_CKPT = ROOT / "models" / "damage_detection_unet_openphoto.pt"   # OpenPhoto-adapted (notebook 03, Section 5)
REAL_DETECTOR_CKPT = ROOT / "models" / "damage_detection_unet_real.pt"           # + real damage, ARTeFACT (notebook 03, 16.12)
TONE_CKPT = ROOT / "models" / "repair_tone_curve.pt"
LAMA_CACHE = ROOT / "data" / "work" / "big-lama.pt"      # downloaded on first use (about 200 MB)
DETECTOR_THRESHOLD = 0.6                                  # real-damage detector; chosen on validation in notebook 03, 16.12
ADAPTED_DETECTOR_THRESHOLD = 0.7                          # the OpenPhoto-adapted detector's threshold (notebook 03, Section 5)
MASK_MIN_CONTRAST = None          # guard_mask: min mean local contrast of a kept region (off; notebook 03, 16.5 tested 15-30)
MASK_MAX_AREA = 0.0005            # guard_mask (color photos): max area of a kept region, fraction of the photo (notebook 03, 16.6)
CRACK_MAX_WIDTH = 12.0            # crack_like: max mean width (px) of a large region kept as a crack or tear (option, off; notebook 03, 16.11)
CRACK_MIN_DELTA_E = 10.0          # crack_like: min Delta E between the region and the ring around it
MASK_DILATE = 0                   # extra pixels repaired around each region (0: 1 to 3 lowered PSNR on validation; notebook 03, 16.11)
TONE_MAX_SPREAD = 240.0           # gray/sepia photos whose luminance p99 - p1 reaches this are not faded: no tone correction (notebook 03, 16.6)


class ChromaKeepingRepair:
    """Wraps the repair pipeline so that photos already in color keep their color.

    The tone network and LaMa were adapted to OpenPhoto, whose damaged photos are gray, so run on a color
    photo they return a gray one (notebook 06, real film scans). For a color input this wrapper repairs the
    luminance only: it runs the repair on the gray version, keeps the original chroma (Cr, Cb) and fills the
    chroma under the damage mask by OpenCV inpainting. Gray and sepia photos take the unchanged path. ``.inner`` is the wrapped repair pipeline.
    """

    def __init__(self, inner):
        self.inner = inner
        self.detector = inner.detector
        self.last_info: dict = {}

    def restore(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        from src.colorization import is_grayscale, to_gray

        if is_grayscale(image):
            out = self.inner.restore(image, mask)
            self.last_info = dict(self.inner.last_info)
            return out
        repaired_gray = self.inner.restore(to_gray(image), mask)
        info = self.inner.last_info
        self.last_info = dict(info, note=(info.get("note") or "color photo: luminance repaired, original color kept"))
        m = (info["mask"] > 0).astype(np.uint8) * 255
        ycc = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
        for ch in (1, 2):                                  # chroma under the damage: inpainted from its surroundings
            ycc[..., ch] = cv2.inpaint(ycc[..., ch], m, 3, cv2.INPAINT_TELEA) if m.any() else ycc[..., ch]
        ycc[..., 0] = repaired_gray[..., 0]
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def luminance_spread(image: np.ndarray) -> float:
    """p99 - p1 of the luminance (0-255). Faded photos use a narrow range; unfaded ones are near 255."""
    y = 0.299 * image[..., 0].astype(np.float32) + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    return float(np.percentile(y, 99) - np.percentile(y, 1))


def guard_mask(mask: np.ndarray, image: np.ndarray, min_contrast: Optional[float] = MASK_MIN_CONTRAST,
               max_area: Optional[float] = MASK_MAX_AREA, keep_cracks: bool = False) -> np.ndarray:
    """Drop detected regions that do not look like defects.

    Dust, scratches and hairs stand out from their immediate surroundings; text, edges and smooth areas that
    the OpenPhoto-adapted detector also flags on real scans mostly do not. A connected region is kept only if
    its mean absolute difference from a 7 x 7 median-filtered copy of the photo (luminance, 0-255) is at least
    ``min_contrast`` and its area is at most ``max_area`` (fraction of the photo). ``None`` turns a test off.
    With ``keep_cracks`` a region larger than ``max_area`` is still kept when it looks like a crack or tear
    (:func:`crack_like`): long, thin and clearly different in color from its surroundings. It is off by default: on
    the OpenPhoto validation photos and on real damaged photos (ARTeFACT) it did not repair more real damage than
    it repainted undamaged structure (notebook 03, section 16.11).
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if (min_contrast is None and max_area is None) or not m.any():
        return m
    y = np.clip(np.round(0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]), 0, 255).astype(np.uint8)
    resid = np.abs(y.astype(np.float32) - cv2.medianBlur(y, 7).astype(np.float32))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    mean_resid = np.bincount(lab.ravel(), weights=resid.ravel(), minlength=n) / np.maximum(area, 1)
    keep = np.ones(n, bool)
    if min_contrast is not None:
        keep &= mean_resid >= min_contrast
    if max_area is not None:
        small = area <= max_area * m.size
        if keep_cracks and (~small[1:]).any():
            lab_img = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
            for i in np.nonzero(~small)[0]:
                if i > 0 and crack_like(lab == i, lab_img):
                    small[i] = True
        keep &= small
    keep[0] = False
    return keep[lab].astype(np.uint8)


def crack_like(region: np.ndarray, lab: np.ndarray, max_width: float = None, min_delta_e: float = None) -> bool:
    """True when a detected region looks like a crack or tear: long and thin, and clearly different in color from
    the pixels around it.

    ``region`` is a boolean mask of one connected region, ``lab`` the photo in CIE Lab (float). The mean width is the
    area divided by the length of the region's skeleton; the color difference is the Delta E (CIE76) between the
    region's mean color and that of a ring a few pixels wide around it. The idea: an edge or highlight that the
    detector flags straddles the photo's own structure, so its ring has about the same color, while a crack or tear
    does not. In practice the two overlapped too much to rely on (notebook 03, section 16.11), so it is an option.
    """
    from skimage.morphology import skeletonize

    max_width = CRACK_MAX_WIDTH if max_width is None else max_width
    min_delta_e = CRACK_MIN_DELTA_E if min_delta_e is None else min_delta_e
    ys, xs = np.nonzero(region)
    if ys.size == 0:
        return False
    y0, y1, x0, x1 = max(ys.min() - 8, 0), ys.max() + 9, max(xs.min() - 8, 0), xs.max() + 9
    r = region[y0:y1, x0:x1].astype(np.uint8)
    length = max(int(skeletonize(r > 0).sum()), 1)
    if r.sum() / length > max_width:
        return False
    ring = (cv2.dilate(r, np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate(r, np.ones((3, 3), np.uint8)) == 0)
    if not ring.any():
        return False
    sub = lab[y0:y1, x0:x1]
    return float(np.linalg.norm(sub[r > 0].mean(0) - sub[ring].mean(0))) >= min_delta_e


def keep_original_chroma(image: np.ndarray, toned: np.ndarray) -> np.ndarray:
    """The lightness (Y) of ``toned`` with the chroma (Cr, Cb) of ``image``: tone correction that changes no color.

    The tone network returns a gray photo; this puts the original photo's color (a sepia tint, or the colors of a
    color photo) back on top of the corrected lightness.
    """
    ycc = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    ycc[..., 0] = cv2.cvtColor(toned, cv2.COLOR_RGB2YCrCb)[..., 0]
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


class ColorPreservingRepair:
    """Default repair stage: a color photo is changed only where it is damaged.

    * Color photos: no tone correction. LaMa fills the detected damage on the original color image and copies
      back only the masked pixels, so every pixel outside the damage mask is returned unchanged (bit for bit).
    * Gray and sepia photos: learned tone correction of the lightness on the whole photo, then LaMa inside the mask.
      The photo's own chroma is kept, so a sepia print stays sepia and the repair never turns a photo gray; the
      colorization stage adds color afterwards. A gray/sepia photo that is not faded (luminance spread at least
      ``tone_max_spread``) skips the tone correction, so it too changes only where damaged.
    * ``fix_fading=True`` also runs the tone correction on a color photo (luminance only, the original chroma is
      kept). It changes the whole photo, so it is opt-in, per call or per instance.
    * Color photos only: a mask guard keeps small detected regions only (dust, scratches, hairs), because on real
      color scans the detector also flags text, edges and large smooth areas (repairing every detected region took
      the held-out film scans from 37.1 to 28.8 dB). ``repair_large_damage=True`` turns the
      guard off, for color photos with tears or stains. Gray and sepia photos are repaired over the whole detected
      mask, cracks and tears included (on OpenPhoto validation photos the guard cost them quality; notebook 03,
      section 16.6).
    * Damage the user marks (``marked=``, painted in the app) is always repaired, whatever the photo and the guard.
      This is how a tear or crack is guaranteed to be filled completely: on real damaged photos the detector finds
      only a small part of such damage (notebook 03, section 16.11).

    ``restore(image)`` detects damage itself; ``restore(image, mask)`` uses the mask given. Either way the mask is
    passed through :func:`guard_mask` for color photos; damage the user marks (``marked=``) is always repaired. ``last_info`` holds the mask actually repaired, its coverage, the color
    class, whether tone correction ran, and a note for the app log.
    """

    def __init__(self, detector, tone, inpainter, fix_fading: bool = False,
                 mask_min_contrast: Optional[float] = MASK_MIN_CONTRAST, mask_max_area: Optional[float] = MASK_MAX_AREA,
                 tone_max_spread: Optional[float] = TONE_MAX_SPREAD, keep_cracks: bool = False,
                 mask_dilate: int = MASK_DILATE):
        self.detector, self.tone, self.inpainter = detector, tone, inpainter
        self.keep_cracks, self.mask_dilate = keep_cracks, mask_dilate
        self.fix_fading = fix_fading
        self.mask_min_contrast, self.mask_max_area = mask_min_contrast, mask_max_area
        self.tone_max_spread = tone_max_spread
        self.last_info: dict = {}

    def restore(self, image: np.ndarray, mask: Optional[np.ndarray] = None, fix_fading: Optional[bool] = None,
                repair_large_damage: bool = False, marked: Optional[np.ndarray] = None) -> np.ndarray:
        """``marked`` is damage the user painted in the app (H x W, nonzero = damaged). It is always repaired, added
        to the detected damage after the guard, so a tear or crack the detector missed or the guard dropped is still
        filled completely."""
        from src.colorization import classify_color
        from src.inpaint import LARGE_MISSING_THRESHOLD

        fix_fading = self.fix_fading if fix_fading is None else fix_fading
        kind = classify_color(image)
        detected = self.detector.predict(image) if mask is None else mask
        if kind == "color" and not repair_large_damage:
            mask = guard_mask(detected, image, self.mask_min_contrast, self.mask_max_area, keep_cracks=self.keep_cracks)
        else:
            mask = (np.asarray(detected) > 0).astype(np.uint8)
        if marked is not None and np.asarray(marked).any():
            mask = mask | (np.asarray(marked) > 0).astype(np.uint8)
        if self.mask_dilate > 0 and mask.any():          # cover the outline of each repaired region too
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.mask_dilate + 1, 2 * self.mask_dilate + 1))
            mask = cv2.dilate(mask, k)
        ratio = float(mask.mean())
        if kind == "color" and not fix_fading:
            base, toned = image, False
            note = "color photo: only the damaged pixels were changed"
        elif kind == "color":
            base, toned = keep_original_chroma(image, self.tone(image)), True
            note = "color photo: fading corrected on the whole photo (original colors kept), damage repaired"
        elif self.tone_max_spread is not None and luminance_spread(image) >= self.tone_max_spread and not fix_fading:
            base, toned = image, False
            note = f"{kind} photo, not faded: only the damaged pixels were changed"
        else:
            base, toned = keep_original_chroma(image, self.tone(image)), True
            note = f"{kind} photo: tone corrected and damage repaired (its own tint kept; colorization comes next)"
        if ratio > LARGE_MISSING_THRESHOLD:
            note += "; large missing region: result is a plausible fill, not a recovery"
        dropped = float(((np.asarray(detected) > 0) & (mask == 0)).mean())
        self.last_info = {"mask": mask, "mask_ratio": ratio, "low_confidence": ratio > LARGE_MISSING_THRESHOLD,
                          "kind": kind, "tone_corrected": toned, "mask_dropped_ratio": dropped, "note": note}
        return self.inpainter(base, mask)


def load_repair_pipeline(device: Optional[str] = None, root: Path = ROOT, keep_chroma: bool = False,
                         mode: str = "color_preserving", fix_fading: bool = False, detector: str = "real"):
    """Return the repair stage. ``.detector`` is the damage detector it uses.

    ``detector="real"`` (default) is the detector fine-tuned on real damage (ARTeFACT) as well as OpenPhoto, at
    threshold 0.6; ``detector="openphoto"`` is the earlier OpenPhoto-adapted one at 0.7 (notebook 03, section 16.12).

    ``mode="color_preserving"`` (default) returns :class:`ColorPreservingRepair`: color photos change only where
    damaged, gray and sepia photos get tone correction + LaMa. ``mode="shipped"`` returns the notebook-03
    ``RepairPipeline``, which grays every photo (the behavior notebooks 03 to 06 report); ``keep_chroma=True``
    with ``mode="shipped"`` wraps it in the older ``ChromaKeepingRepair``.
    """
    from src.damage_detection import DamageDetector
    from src.inpaint import LamaInpainter, RepairPipeline
    from src.tone import ToneCorrector, load_tone_net

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if detector == "real":
        ckpt, thr = REAL_DETECTOR_CKPT, DETECTOR_THRESHOLD
    elif detector == "openphoto":
        ckpt, thr = ADAPTED_DETECTOR_CKPT, ADAPTED_DETECTOR_THRESHOLD
    else:
        raise ValueError(f"unknown detector {detector!r}: use 'real' or 'openphoto'")
    detector = DamageDetector(checkpoint_path=root / "models" / ckpt.name, device=device,
                              threshold=thr, tile_size=512, overlap=64)
    tone = ToneCorrector(load_tone_net(root / "models" / TONE_CKPT.name, device=device), device=device)
    lama = LamaInpainter(root / "data" / "work" / LAMA_CACHE.name, device=device)
    if mode == "color_preserving":
        return ColorPreservingRepair(detector, tone, lama, fix_fading=fix_fading)
    if mode != "shipped":
        raise ValueError(f"unknown repair mode {mode!r}: use 'color_preserving' or 'shipped'")
    repair = RepairPipeline(detector, tone, lama)
    return ChromaKeepingRepair(repair) if keep_chroma else repair
