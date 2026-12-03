"""Colorization stage: DDColor (Kang et al., 2023) plus the "already in color" skip rule.

Develop and explain this stage in ``notebooks/04_colorization``; the code lives here so the
notebook, the tests and the Gradio demo all run the same implementation.

DDColor itself is imported lazily from a clone of https://github.com/piddnad/DDColor, so this
module can be imported (and the skip rule tested) without the model installed.
"""

from __future__ import annotations

import logging
import sys
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

from src.gpu import free_gpu, is_oom

log = logging.getLogger("colorizer")

# ddcolor_artistic was chosen in notebook 04 (section 5): lowest LPIPS of the three colorizers when every photo is
# colorized (0.008 lower than ddcolor_modelscope, 95% CI 0.003 to 0.014). Memory fallback: "piddnad/ddcolor_paper_tiny".
DEFAULT_MODEL_ID = "piddnad/ddcolor_artistic"
DEFAULT_INPUT_SIZE = 512

# Skip-rule thresholds (Lab chroma / hue spread). First guesses; tuned in notebook 04.
GRAY_CHROMA = 6.0       # mean Lab chroma below this -> gray
SEPIA_CHROMA = 30.0     # mean chroma below this AND one dominant hue -> sepia
SEPIA_HUE_STD = 0.18    # radians; sepia pixels share one hue. Tightened from 0.35: an orange-toned color photo (hue spread 0.21) was mislabelled sepia

_SEPIA_MATRIX = np.array([[0.393, 0.769, 0.189],
                          [0.349, 0.686, 0.168],
                          [0.272, 0.534, 0.131]])


# --------------------------------------------------------------------------- skip rule
def chroma_stats(rgb: np.ndarray) -> Tuple[float, float]:
    """Return (mean Lab chroma, circular std of hue in radians) for a uint8 RGB image."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    a, b = lab[..., 1], lab[..., 2]
    chroma = np.hypot(a, b)
    mean_chroma = float(chroma.mean())
    mask = chroma > 2.0                      # ignore near-neutral pixels when measuring hue spread
    if mask.sum() < 50:
        return mean_chroma, 0.0
    hue = np.arctan2(b[mask], a[mask])
    r = np.hypot(np.cos(hue).mean(), np.sin(hue).mean())    # 1.0 = all pixels share one hue
    return mean_chroma, float(np.sqrt(-2.0 * np.log(max(r, 1e-6))))


def classify_color(rgb: np.ndarray) -> str:
    """Return 'gray', 'sepia' or 'color'."""
    chroma, hue_std = chroma_stats(rgb)
    if chroma < GRAY_CHROMA:
        return "gray"
    if chroma < SEPIA_CHROMA and hue_std < SEPIA_HUE_STD:
        return "sepia"
    return "color"


def is_grayscale(rgb: np.ndarray) -> bool:
    """True when the photo should be colorized (gray or sepia)."""
    return classify_color(rgb) in ("gray", "sepia")


def to_gray(rgb: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.stack([g] * 3, axis=-1)


def to_sepia(rgb: np.ndarray) -> np.ndarray:
    """Sepia-tone an image. The matrix is scaled so white maps to 255 in the red channel: with the
    raw matrix, highlights clip, which shifts the hue and makes bright sepia look less uniform."""
    m = _SEPIA_MATRIX / _SEPIA_MATRIX.sum(axis=1).max()
    return np.clip(rgb.astype(np.float32) @ m.T, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- model
# The weights are pinned so every run uses the same checkpoint (Hugging Face revisions, both 2024-01-29).
# The code that defines the network is the DDColor repository at commit 2adb63f (2026-01-18).
DDCOLOR_REVISIONS = {
    "piddnad/ddcolor_artistic": "aa10f72fffc89a6658e37b48556050b4d9a26f63",
    "piddnad/ddcolor_modelscope": "060f67494e31883a4b13cb27f889f3154847ada4",
}
DDCOLOR_REVISION = DDCOLOR_REVISIONS[DEFAULT_MODEL_ID]
DDCOLOR_REPO_COMMIT = "2adb63f"


def load_ddcolor(model_id: str = DEFAULT_MODEL_ID, input_size: int = DEFAULT_INPUT_SIZE,
                 ddcolor_dir: Optional[str] = None):
    """Load a pretrained DDColor pipeline from Hugging Face.

    ``ddcolor_dir`` is a clone of the DDColor repository. Its ``ddcolor`` package imports helper
    modules from its own bundled ``basicsr``. When the real ``basicsr`` is installed (Real-ESRGAN
    needs it) that copy must not shadow it, so the DDColor folder is appended to ``sys.path`` and
    only its ``archs`` folder is added to the real package's search path.
    """
    import os

    from huggingface_hub import PyTorchModelHubMixin

    if ddcolor_dir:
        try:
            import basicsr.archs as archs                         # real basicsr is installed
            extra = os.path.join(ddcolor_dir, "basicsr", "archs")
            if extra not in archs.__path__:
                archs.__path__.append(extra)                      # exposes basicsr.archs.ddcolor_arch_utils
            if ddcolor_dir not in sys.path:
                sys.path.append(ddcolor_dir)                      # append: the real basicsr keeps priority
        except ImportError:                                       # no real basicsr: use DDColor's bundled copy
            if ddcolor_dir not in sys.path:
                sys.path.insert(0, ddcolor_dir)
    from ddcolor import ColorizationPipeline, DDColor

    class DDColorHF(DDColor, PyTorchModelHubMixin):
        def __init__(self, config=None, **kwargs):
            if isinstance(config, dict):
                kwargs = {**config, **kwargs}
            super().__init__(**kwargs)

    repo = model_id if os.path.isdir(model_id) or "/" in model_id else f"piddnad/{model_id}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pinned = {"revision": DDCOLOR_REVISIONS[repo]} if repo in DDCOLOR_REVISIONS else {}   # the two DDColor checkpoints we use are pinned
    model = DDColorHF.from_pretrained(repo, **pinned).to(device).eval()
    return ColorizationPipeline(model, input_size=input_size, device=device)


# DDColor at full strength is more vivid than real photos (colorfulness 45 against 32 for the originals) and its
# LPIPS to the original is lowest at 0.25 to 0.5 of the color (notebook 04, section 7b). Half strength is the default.
DEFAULT_CHROMA_SCALE = 0.5
# Every photo is colorized, color photos included (project decision, 2026-12-03). The repair keeps a color photo's
# colors; the colorizer then predicts new colors from its lightness. On the color OpenPhoto test photos this is worse
# on average than keeping their colors (notebook 04, section 4), so ``colorize_all=False`` restores the skip rule.
COLORIZE_ALL = True


class Colorizer:
    """DDColor wrapper. By default every photo is colorized (``colorize_all=True``); with ``colorize_all=False`` a
    photo that already has color is returned unchanged (the 'already in color' skip rule).

    ``chroma_scale`` multiplies DDColor's color (1.0 = DDColor as it is, 0.0 = gray); see ``blend_chroma``.
    ``last_info`` records what happened on the latest call: ``ran``, ``kind``, ``reason``, ``chroma_scale``.
    """

    def __init__(self, pipeline=None, enabled: bool = True, chroma_scale: float = DEFAULT_CHROMA_SCALE,
                 colorize_all: bool = COLORIZE_ALL, **load_kwargs):
        self.pipeline = pipeline if pipeline is not None else load_ddcolor(**load_kwargs)
        self.enabled = enabled
        self.colorize_all = colorize_all
        self.chroma_scale = chroma_scale
        self.last_info: dict = {}

    @torch.inference_mode()
    def colorize(self, image: np.ndarray, force: bool = False, kind: Optional[str] = None) -> np.ndarray:
        """image: H x W x 3 uint8 RGB. Returns uint8 RGB of the same size.

        ``kind`` ('gray', 'sepia' or 'color') is the class of the original photo when the caller already knows it
        (the pipeline passes the repair stage's decision); it is reported in ``last_info``. With the skip rule on
        (``colorize_all=False``) a 'color' photo is not colorized unless ``force=True``."""
        kind = kind or classify_color(image)
        if not self.enabled:
            self.last_info = dict(ran=False, kind=kind, reason="colorization switched off")
        elif kind == "color" and not (force or self.colorize_all):
            self.last_info = dict(ran=False, kind=kind, reason="photo already has color")
        else:
            reason = "color photo recolored (every photo is colorized)" if kind == "color" else f"{kind} photo colorized"
            self.last_info = dict(ran=True, kind=kind, reason=reason, chroma_scale=self.chroma_scale)
        log.info("%s", self.last_info)
        if not self.last_info["ran"]:
            return image

        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        use_cuda = torch.cuda.is_available()
        try:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda):
                out_bgr = self.pipeline.process(bgr)
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            if not is_oom(exc):
                raise
            free_gpu()
            log.warning("out of GPU memory: retrying at input_size=256")
            old = self.pipeline.input_size
            self.pipeline.input_size = 256
            try:
                out_bgr = self.pipeline.process(bgr)
            finally:
                self.pipeline.input_size = old
        free_gpu()
        out = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        if out.shape[:2] != image.shape[:2]:
            out = cv2.resize(out, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC)
        return blend_chroma(out, self.chroma_scale)


def blend_chroma(colorized: np.ndarray, alpha: float) -> np.ndarray:
    """Scale the color of a colorized photo toward gray.

    Works in Lab: lightness ``L`` is kept and the color channels ``a`` and ``b`` are multiplied by
    ``alpha``. ``alpha=1`` returns the photo unchanged, ``alpha=0`` returns its gray version, and values
    in between give a more muted guess. A colorizer's color is a plausible guess, so a smaller ``alpha``
    trades vividness for a smaller average error against the true color.
    """
    from skimage.color import lab2rgb, rgb2lab

    if alpha == 1.0:
        return colorized
    lab = rgb2lab(colorized)
    lab[..., 1:] *= float(alpha)
    return np.clip(lab2rgb(lab) * 255.0 + 0.5, 0, 255).astype(np.uint8)
