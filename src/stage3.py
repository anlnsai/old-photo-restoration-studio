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

import torch

ROOT = Path(__file__).resolve().parents[1]
ADAPTED_DETECTOR_CKPT = ROOT / "models" / "damage_detection_unet_openphoto.pt"
TONE_CKPT = ROOT / "models" / "repair_tone_curve.pt"
LAMA_CACHE = ROOT / "data" / "work" / "big-lama.pt"      # downloaded on first use (about 200 MB)
DETECTOR_THRESHOLD = 0.7                                  # chosen on validation in notebook 03


def load_repair_pipeline(device: Optional[str] = None, root: Path = ROOT):
    """Return the shipped ``RepairPipeline``. ``.detector`` is the damage detector it uses.

    ``restore(image)`` detects damage itself; ``restore(image, mask)`` uses the mask given.
    """
    from src.damage_detection import DamageDetector
    from src.inpaint import LamaInpainter, RepairPipeline
    from src.tone import ToneCorrector, load_tone_net

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    detector = DamageDetector(checkpoint_path=root / "models" / ADAPTED_DETECTOR_CKPT.name, device=device,
                              threshold=DETECTOR_THRESHOLD, tile_size=512, overlap=64)
    tone = ToneCorrector(load_tone_net(root / "models" / TONE_CKPT.name, device=device), device=device)
    lama = LamaInpainter(root / "data" / "work" / LAMA_CACHE.name, device=device)
    return RepairPipeline(detector, tone, lama)
