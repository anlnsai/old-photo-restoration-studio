"""Loads Stage 3 (repair) exactly as notebook 03 ships it, so later stages can start from its output.

Pipeline order:  photo -> Stage 2 detector -> Stage 3 repair -> colorize (04) -> enhance (05).

Stage 3 = OpenPhoto-adapted damage detector (threshold 0.7) + learned tone correction + LaMa inpainting.
Its output is a repaired, *grayscale* photo (OpenPhoto damage turns photos gray), which is why
colorization comes next. The class definitions are Diaesh's (``src/inpaint.py``, ``src/tone.py``,
``src/damage_detection.py``); this module only assembles them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ADAPTED_DETECTOR_CKPT = ROOT / "models" / "damage_detection_unet_openphoto.pt"
TONE_CKPT = ROOT / "models" / "repair_tone_curve.pt"
LAMA_CACHE = ROOT / "data" / "work" / "big-lama.pt"      # downloaded on first use (about 200 MB)
DETECTOR_THRESHOLD = 0.7                                  # chosen on validation in notebook 03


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


def load_repair_pipeline(device: Optional[str] = None, root: Path = ROOT, keep_chroma: bool = False):
    """Return the shipped repair stage. ``.detector`` is the damage detector it uses.

    ``restore(image)`` detects damage itself; ``restore(image, mask)`` uses the mask given.
    By default this is the plain ``RepairPipeline``, which grays every photo (the behavior notebooks 03 to 06
    report). With ``keep_chroma=True`` photos classified as color keep their color (``ChromaKeepingRepair``);
    21 of 40 local OpenPhoto damaged photos count as color, so this changes their result.
    """
    from src.damage_detection import DamageDetector
    from src.inpaint import LamaInpainter, RepairPipeline
    from src.tone import ToneCorrector, load_tone_net

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    detector = DamageDetector(checkpoint_path=root / "models" / ADAPTED_DETECTOR_CKPT.name, device=device,
                              threshold=DETECTOR_THRESHOLD, tile_size=512, overlap=64)
    tone = ToneCorrector(load_tone_net(root / "models" / TONE_CKPT.name, device=device), device=device)
    lama = LamaInpainter(root / "data" / "work" / LAMA_CACHE.name, device=device)
    repair = RepairPipeline(detector, tone, lama)
    return ChromaKeepingRepair(repair) if keep_chroma else repair
