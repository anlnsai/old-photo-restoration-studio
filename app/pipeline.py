"""run_pipeline(): the one function the notebooks, the tests and the Gradio demo all call.

Stages run in this order, and each can be switched off: detect damage, repair, colorize, enhance.
Colorization and enhancement are implemented in ``src/colorization.py`` and ``src/enhancement.py``.
Stages 2 and 3 (detector, repair) belong to other team members and are loaded from ``src/stage3.py``;
any object with these methods can be plugged in instead:

    detector.predict(image) -> H x W uint8 mask (1 = damaged)
    restorer.restore(image, mask) -> H x W x 3 uint8 image

If a requested stage has no implementation yet it is skipped and the reason is logged in
``result["log"]``, so the demo always shows exactly what ran.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.colorization import is_grayscale  # noqa: E402

ALL_STAGES = ("detect", "repair", "colorize", "enhance")


def prepare_image(img: Image.Image) -> np.ndarray:
    """PIL image -> RGB uint8 array. Applies EXIF rotation and flattens alpha on white."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba)
    return np.array(img.convert("RGB"))


class Pipeline:
    """Holds the stage objects. Pass ``None`` for a stage that is not available yet."""

    def __init__(self, detector=None, restorer=None, colorizer=None, enhancer=None):
        self.detector, self.restorer = detector, restorer
        self.colorizer, self.enhancer = colorizer, enhancer
        self.load_errors: list = []

    def run(self, image: np.ndarray, stages: Sequence[str] = ALL_STAGES,
            face_weight: Optional[float] = None, fix_fading: bool = False, repair_large_damage: bool = False,
            marked: Optional[np.ndarray] = None) -> Dict:
        """Run the enabled stages in order and return every intermediate image plus a log.

        ``fix_fading=True`` lets the repair stage correct fading on a color photo too (it then changes the whole
        photo); by default a color photo is changed only where damage was found. ``repair_large_damage=True`` also
        repairs large detected regions (tears, stains), which the repair stage skips by default. ``marked`` is damage the user
        painted (H x W, nonzero = damaged): it is always repaired, whatever the detector found."""
        out: Dict = {"input": image, "mask": None, "log": list(self.load_errors)}
        log = out["log"]
        mask = None

        def missing(name: str) -> None:
            log.append(f"{name}: skipped (not available yet)")

        if "detect" in stages:
            if self.detector is None:
                missing("detect")
            else:
                mask = self.detector.predict(image)
                out["mask"] = mask
                log.append(f"detect: {100 * float(np.mean(mask > 0)):.2f}% of pixels flagged")

        if "repair" in stages:
            if self.restorer is None:
                missing("repair")
            else:
                params = inspect.signature(self.restorer.restore).parameters
                if "marked" in params:
                    image = self.restorer.restore(image, mask, fix_fading=fix_fading, repair_large_damage=repair_large_damage,
                                                  marked=marked)
                elif "fix_fading" in params:
                    image = self.restorer.restore(image, mask, fix_fading=fix_fading, repair_large_damage=repair_large_damage)
                else:                                               # restorers without the option (older stages, fakes)
                    image = self.restorer.restore(image, mask)
                info = getattr(self.restorer, "last_info", {}) or {}
                if info.get("mask") is not None:
                    out["mask"] = info["mask"]                      # the mask actually repaired (after the guard)
                note = f"; {info['note']}" if info.get("note") else ""
                log.append("repair: done" + (f" (damage covered {100 * info['mask_ratio']:.1f}% of pixels)" if "mask_ratio" in info else "") + note)
        out["repaired"] = image

        if "colorize" in stages:
            if self.colorizer is None:
                missing("colorize")
            else:
                kind = (getattr(self.restorer, "last_info", {}) or {}).get("kind") if "repair" in stages else None
                if kind and "kind" in inspect.signature(self.colorizer.colorize).parameters:
                    image = self.colorizer.colorize(image, kind=kind)       # the repair's class of the original photo
                else:
                    image = self.colorizer.colorize(image)
                info = self.colorizer.last_info
                log.append(f"colorize: {'ran' if info['ran'] else 'skipped'} ({info['reason']}); "
                           "colors are a plausible guess, not the true colors" if info["ran"]
                           else f"colorize: skipped ({info['reason']})")
        out["colorized"] = image

        if "enhance" in stages:
            if self.enhancer is None:
                missing("enhance")
            else:
                if face_weight is not None:
                    self.enhancer.face_weight = face_weight
                image = self.enhancer.enhance(image)
                info = self.enhancer.last_info
                log.append(f"enhance: {info.get('face_step', info.get('reason', ''))}; "
                           f"scale {info.get('outscale', 1):.2f}x" + ("; colors kept from its input" if info.get("preserve_color") else "")
                           + ("; faces are AI-restored" if info.get("faces_restored") else "") + (f"; {info['note']}" if info.get("note") else "") if info.get("ran")
                           else f"enhance: skipped ({info.get('reason', '')})")
        out["output"] = image
        return out


_default: Optional[Pipeline] = None


def get_default_pipeline() -> Pipeline:
    """Build the default pipeline once. Each stage loads on its own; one that fails to load
    (missing package, no weights) is left out and the reason is shown in the log."""
    global _default
    if _default is None:
        p = Pipeline()
        try:
            from src.stage3 import load_repair_pipeline

            repair = load_repair_pipeline()
            p.detector, p.restorer = repair.detector, repair
        except Exception as exc:  # noqa: BLE001
            p.load_errors.append(f"detect/repair unavailable: {type(exc).__name__}: {exc}")
        try:
            from src.colorization import Colorizer
            ddcolor_dir = ROOT.parent / "DDColor"
            p.colorizer = Colorizer(ddcolor_dir=str(ddcolor_dir) if ddcolor_dir.exists() else None)
        except Exception as exc:  # noqa: BLE001 - report any load failure to the user
            p.load_errors.append(f"colorize unavailable: {type(exc).__name__}: {exc}")
        try:
            from src.enhancement import Enhancer, load_models

            up, gfp = load_models(model_dir=str(ROOT / "models"))
            p.enhancer = Enhancer(up, gfp)
        except Exception as exc:  # noqa: BLE001
            p.load_errors.append(f"enhance unavailable: {type(exc).__name__}: {exc}")
        _default = p
    return _default


def run_pipeline(image: np.ndarray, stages: Sequence[str] = ALL_STAGES, **kwargs) -> Dict:
    return get_default_pipeline().run(image, stages, **kwargs)


__all__ = ["ALL_STAGES", "Pipeline", "prepare_image", "run_pipeline", "get_default_pipeline", "is_grayscale"]
