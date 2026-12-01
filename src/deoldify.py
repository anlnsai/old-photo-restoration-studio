"""DeOldify colorization (Antic, 2018; reviewed and re-implemented in Salmona, Bouza and Delon, IPOL 2022).

DeOldify colors a gray photo with a U-Net generator: a ResNet-34 encoder, four decoder blocks with
pixel-shuffle upsampling and spectral normalization, one self-attention layer, and a final residual block that
also sees the input. It was trained as a GAN (the "NoGAN" schedule) and, unlike DDColor, predicts the color of
the whole image with one network, so its colors tend to be more muted and more conservative.

This file re-implements the generator in plain PyTorch so it loads the published ``ColorizeArtistic_gen.pth``
weights without installing fastai (whose dependencies do not install on current Python). The layer layout was
read from the checkpoint's keys and checked by loading it with ``strict=True``. The weights are not committed;
``load_deoldify`` downloads them once to ``models/``.

The pre- and post-processing follow DeOldify's own filter: the photo is made gray, resized to a square of
``render_factor * 16`` pixels, normalized with ImageNet statistics, passed through the generator, and the
predicted chroma is put back on the original photo's luminance (YUV), so the photo keeps its own detail.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm, weight_norm
from torchvision.models import resnet34

from src.colorization import DEFAULT_CHROMA_SCALE, blend_chroma, classify_color
from src.gpu import free_gpu, is_oom

log = logging.getLogger(__name__)

ARTISTIC_URL = "https://data.deepai.org/deoldify/ColorizeArtistic_gen.pth"
DEFAULT_RENDER_FACTOR = 35                       # DeOldify's default for the artistic model: 35 * 16 = 560 px
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _conv(ni, nf, ks=3, bias=False, act=True, bn=True):
    """conv (spectral norm) [+ ReLU] [+ BatchNorm], in the order DeOldify's layers use."""
    layers = [spectral_norm(nn.Conv2d(ni, nf, ks, padding=ks // 2, bias=bias))]
    if act:
        layers.append(nn.ReLU(inplace=True))
    if bn:
        layers.append(nn.BatchNorm2d(nf))
    return nn.Sequential(*layers)


class _SelfAttention(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.query = spectral_norm(nn.Conv1d(n, n // 8, 1, bias=False))
        self.key = spectral_norm(nn.Conv1d(n, n // 8, 1, bias=False))
        self.value = spectral_norm(nn.Conv1d(n, n, 1, bias=False))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        size = x.size()
        x = x.view(*size[:2], -1)
        f, g, h = self.query(x), self.key(x), self.value(x)
        beta = F.softmax(torch.bmm(f.transpose(1, 2), g), dim=1)
        return (self.gamma * torch.bmm(h, beta) + x).view(*size).contiguous()


class _PixelShuffleICNR(nn.Module):
    """1x1 conv to 4x the channels, pixel shuffle (2x upsampling) and an optional blur against checkerboards."""

    def __init__(self, ni, nf, spectral=True):
        super().__init__()
        if spectral:
            self.conv = _conv(ni, nf * 4, ks=1, act=False, bn=True)
        else:                                                   # the output layer uses weight norm and a bias
            self.conv = nn.Sequential(weight_norm(nn.Conv2d(ni, nf * 4, 1, bias=True)))
        self.shuf, self.relu = nn.PixelShuffle(2), nn.ReLU(inplace=True)
        self.pad, self.blur = nn.ReplicationPad2d((1, 0, 1, 0)), nn.AvgPool2d(2, stride=1)

    def forward(self, x):
        return self.blur(self.pad(self.shuf(self.relu(self.conv(x)))))


class _UnetBlock(nn.Module):
    def __init__(self, up_in, x_in, nf_factor, final_div=True, self_attention=False):
        super().__init__()
        self.shuf = _PixelShuffleICNR(up_in, up_in // 2)
        self.bn = nn.BatchNorm2d(x_in)
        ni = up_in // 2 + x_in
        nf = int(nf_factor * (ni if final_div else ni // 2))
        self.conv1 = _conv(ni, nf)
        c2 = list(_conv(nf, nf))
        if self_attention:
            c2.append(_SelfAttention(nf))
        self.conv2 = nn.Sequential(*c2)
        self.relu = nn.ReLU(inplace=True)
        self.nf = nf

    def forward(self, up_in, skip):
        up = self.shuf(up_in)
        if up.shape[-2:] != skip.shape[-2:]:
            up = F.interpolate(up, skip.shape[-2:], mode="nearest")
        return self.conv2(self.conv1(self.relu(torch.cat([up, self.bn(skip)], dim=1))))


class _ResBlock(nn.Module):
    """Two 3x3 convs with a residual connection, the last block of the generator."""

    def __init__(self, nf):
        super().__init__()
        self.layers = nn.Sequential(_conv(nf, nf, bias=True, bn=False), _conv(nf, nf, bias=True, bn=False))

    def forward(self, x):
        return x + self.layers(x)


class DeOldifyGenerator(nn.Module):
    """The ``ColorizeArtistic`` generator: ResNet-34 U-Net, ``nf_factor`` 1.5, self-attention in the second block."""

    def __init__(self, nf_factor: float = 1.5):
        super().__init__()
        enc = list(resnet34().children())[:8]                    # conv, bn, relu, maxpool, layer1-4
        enc = nn.Sequential(*enc)
        self.layers = nn.ModuleList([
            enc,                                                 # 0
            nn.BatchNorm2d(512),                                 # 1
            nn.ReLU(inplace=True),                               # 2
            nn.Sequential(_conv(512, 1024), _conv(1024, 512)),   # 3 middle
            _UnetBlock(512, 256, nf_factor),                     # 4  skip: layer3
            _UnetBlock(768, 128, nf_factor, self_attention=True),  # 5  skip: layer2
            _UnetBlock(768, 64, nf_factor),                      # 6  skip: layer1
            _UnetBlock(672, 64, nf_factor, final_div=False),     # 7  skip: stem
            _PixelShuffleICNR(300, 300, spectral=False),         # 8
            nn.Identity(),                                       # 9  (concatenation with the input)
            _ResBlock(303),                                      # 10
            nn.Sequential(spectral_norm(nn.Conv2d(303, 3, 1, bias=True))),   # 11
        ])

    def forward(self, x):
        enc = self.layers[0]
        feats, h = {}, x
        for i, m in enumerate(enc):
            h = m(h)
            if i in (2, 4, 5, 6):                                # relu, layer1, layer2, layer3
                feats[i] = h
        h = self.layers[2](self.layers[1](h))
        h = self.layers[3](h)
        for blk, k in zip(self.layers[4:8], (6, 5, 4, 2)):
            h = blk(h, feats[k])
        h = self.layers[8](h)
        if h.shape[-2:] != x.shape[-2:]:
            h = F.interpolate(h, x.shape[-2:], mode="nearest")
        h = torch.cat([h, x], dim=1)
        h = self.layers[11](self.layers[10](h))
        return torch.sigmoid(h) * 6.0 - 3.0                      # SigmoidRange(-3, 3)


def load_deoldify(weights: Optional[Path] = None, device: Optional[str] = None) -> DeOldifyGenerator:
    """Build the generator and load the published weights (downloaded once to ``models/``)."""
    root = Path(__file__).resolve().parents[1]
    weights = Path(weights) if weights else root / "models" / "ColorizeArtistic_gen.pth"
    if not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(ARTISTIC_URL, str(weights))
    # weights_only keeps the load safe (tensors only); the checkpoint also holds an optimizer state that uses `slice`.
    with torch.serialization.safe_globals([slice]):
        sd = torch.load(weights, map_location="cpu", weights_only=True)["model"]
    model = DeOldifyGenerator()
    sd = {k[len("layers."):] if k.startswith("layers.") else k: v for k, v in sd.items()}
    model.layers.load_state_dict(sd, strict=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device).eval()


class DeOldifyColorizer:
    """Same interface as ``src.colorization.Colorizer`` (``colorize``, ``last_info``, skip rule), with DeOldify inside."""

    def __init__(self, model: Optional[DeOldifyGenerator] = None, enabled: bool = True,
                 render_factor: int = DEFAULT_RENDER_FACTOR, chroma_scale: float = 1.0):
        self.model = model if model is not None else load_deoldify()
        self.device = next(self.model.parameters()).device
        self.enabled, self.render_factor, self.chroma_scale = enabled, render_factor, chroma_scale
        self.last_info: dict = {}

    @torch.inference_mode()
    def _raw(self, gray_rgb: np.ndarray, size: int) -> np.ndarray:
        x = cv2.resize(gray_rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = torch.from_numpy(((x - _MEAN) / _STD).transpose(2, 0, 1))[None].to(self.device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            y = self.model(x)
        y = y.float()[0].cpu().numpy().transpose(1, 2, 0) * _STD + _MEAN
        return (np.clip(y, 0, 1) * 255).astype(np.uint8)

    def colorize(self, image: np.ndarray, force: bool = False) -> np.ndarray:
        kind = classify_color(image)
        if not self.enabled:
            self.last_info = dict(ran=False, kind=kind, reason="colorization switched off")
        elif kind == "color" and not force:
            self.last_info = dict(ran=False, kind=kind, reason="photo already has color")
        else:
            self.last_info = dict(ran=True, kind=kind, reason="gray/sepia input colorized (DeOldify)", chroma_scale=self.chroma_scale)
        if not self.last_info["ran"]:
            return image
        gray = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        size = self.render_factor * 16
        try:
            raw = self._raw(gray, size)
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            if not is_oom(exc):
                raise
            free_gpu()
            log.warning("out of GPU memory: retrying DeOldify at 256 px")
            raw = self._raw(gray, 256)
        free_gpu()
        raw = cv2.resize(raw, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        out_yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)        # keep the photo's own luminance, take DeOldify's chroma
        out_yuv[..., 1:3] = cv2.cvtColor(raw, cv2.COLOR_RGB2YUV)[..., 1:3]
        out = cv2.cvtColor(out_yuv, cv2.COLOR_YUV2RGB)
        return blend_chroma(out, self.chroma_scale)


__all__ = ["DeOldifyGenerator", "DeOldifyColorizer", "load_deoldify", "DEFAULT_CHROMA_SCALE"]
