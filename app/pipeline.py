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
from typing import Callable, Dict, Optional, Sequence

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
        self.models: list = []          # (stage, model, weights) of what is loaded, shown in the app

    def run(self, image: np.ndarray, stages: Sequence[str] = ALL_STAGES,
            face_weight: Optional[float] = None, fix_fading: bool = False, repair_large_damage: bool = False,
            marked: Optional[np.ndarray] = None, on_stage: Optional[Callable[[str], None]] = None) -> Dict:
        """Run the enabled stages in order and return every intermediate image plus a log.

        ``fix_fading=True`` lets the repair stage correct fading on a color photo too (it then changes the whole
        photo); by default a color photo is changed only where damage was found. ``repair_large_damage=True`` also
        repairs large detected regions (tears, stains), which the repair stage skips by default. ``marked`` is damage the user
        painted (H x W, nonzero = damaged): it is always repaired, whatever the detector found. ``on_stage`` is called with
        each stage's name just before it runs and with ``"done"`` at the end (the app uses it for its progress bar)."""
        out: Dict = {"input": image, "mask": None, "log": list(self.load_errors)}
        log = out["log"]
        mask = None

        def missing(name: str) -> None:
            log.append(f"{name}: skipped (not available yet)")

        def starting(name: str) -> None:
            if on_stage is not None and name in stages:
                on_stage(name)

        starting("detect")
        if "detect" in stages:
            if self.detector is None:
                missing("detect")
            else:
                mask = self.detector.predict(image)
                out["mask"] = mask
                log.append(f"detect: {100 * float(np.mean(mask > 0)):.2f}% of pixels flagged")

        starting("repair")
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

        starting("colorize")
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

        starting("enhance")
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
        if on_stage is not None:
            on_stage("done")
        return out


_default: Optional[Pipeline] = None

# The DDColor network code (the weights come from Hugging Face). Cloned next to this repository on first use,
# at the commit the notebooks were run with.
DDCOLOR_REPO = "https://github.com/piddnad/DDColor.git"
DDCOLOR_COMMIT = "2adb63f"


def _ddcolor_dir() -> Optional[str]:
    """Return a DDColor checkout: next to the repository, or /content/DDColor in Colab. Clone it if missing."""
    import subprocess

    for d in (ROOT.parent / "DDColor", Path("/content/DDColor")):
        if (d / "ddcolor").exists():
            return str(d)
    target = ROOT.parent / "DDColor"
    subprocess.run(["git", "clone", "--quiet", DDCOLOR_REPO, str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--quiet", DDCOLOR_COMMIT], check=True)
    return str(target)


def get_default_pipeline() -> Pipeline:
    """Build the default pipeline once, with the same models and settings as the notebooks.

    Each stage loads on its own; one that fails to load (missing package, no weights) is left out and the
    reason is shown in the log. ``pipeline.models`` lists what was loaded, for the app's "Models" panel."""
    global _default
    if _default is None:
        p = Pipeline()
        p.models = []
        try:
            from src.stage3 import DETECTOR_THRESHOLD, REAL_DETECTOR_CKPT, TONE_CKPT, load_repair_pipeline

            repair = load_repair_pipeline()          # real-damage detector (t=0.6) + tone network + LaMa (notebook 03)
            p.detector, p.restorer = repair.detector, repair
            p.models += [("Detect damage", "U-Net fine-tuned on OpenPhoto and real damage (ARTeFACT)",
                          f"models/{REAL_DETECTOR_CKPT.name}, threshold {DETECTOR_THRESHOLD}"),
                         ("Repair", "Tone-correction network (gray and sepia photos)", f"models/{TONE_CKPT.name}"),
                         ("Repair", "LaMa inpainting (big-lama), pretrained", "downloaded on first use")]
        except Exception as exc:  # noqa: BLE001
            p.load_errors.append(f"detect/repair unavailable: {type(exc).__name__}: {exc}")
        try:
            from src.colorization import COLORIZE_ALL, DDCOLOR_REVISION, DEFAULT_CHROMA_SCALE, DEFAULT_MODEL_ID, Colorizer

            p.colorizer = Colorizer(model_id=DEFAULT_MODEL_ID, chroma_scale=DEFAULT_CHROMA_SCALE,   # chosen in notebook 04
                                    colorize_all=COLORIZE_ALL, ddcolor_dir=_ddcolor_dir())
            p.models.append(("Colorize", f"DDColor ({DEFAULT_MODEL_ID.split('/')[-1]}), half strength, every photo",
                             f"{DEFAULT_MODEL_ID} @ {DDCOLOR_REVISION[:8]}"))
        except Exception as exc:  # noqa: BLE001 - report any load failure to the user
            p.load_errors.append(f"colorize unavailable: {type(exc).__name__}: {exc}")
        try:
            from src.enhancement import DEFAULT_DETAIL, Enhancer, load_models

            up, gfp = load_models(model_dir=str(ROOT / "models"))
            p.enhancer = Enhancer(up, gfp, scale=4.0, face_weight=0.7, detail=DEFAULT_DETAIL)   # as in notebook 05
            p.models += [("Enhance", "Real-ESRGAN x4plus, 4x upscaling", "RealESRGAN_x4plus.pth"),
                         ("Enhance", "GFPGAN v1.4, face restoration", "GFPGANv1.4.pth")]
        except Exception as exc:  # noqa: BLE001
            p.load_errors.append(f"enhance unavailable: {type(exc).__name__}: {exc}")
        _default = p
    return _default


def run_pipeline(image: np.ndarray, stages: Sequence[str] = ALL_STAGES, **kwargs) -> Dict:
    return get_default_pipeline().run(image, stages, **kwargs)


__all__ = ["ALL_STAGES", "Pipeline", "prepare_image", "run_pipeline", "get_default_pipeline", "is_grayscale"]
