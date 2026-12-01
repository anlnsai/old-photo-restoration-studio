import numpy as np
import pytest
import torch
import torch.nn as nn

from src.deoldify import DeOldifyColorizer, DeOldifyGenerator


def test_generator_output_shape_and_range():
    model = DeOldifyGenerator().eval()
    with torch.no_grad():
        y = model(torch.zeros(1, 3, 64, 96))
    assert y.shape == (1, 3, 64, 96) and float(y.abs().max()) <= 3.0       # SigmoidRange(-3, 3)


def test_weights_load_strictly_when_present():
    from pathlib import Path

    w = Path(__file__).resolve().parents[1] / "models" / "ColorizeArtistic_gen.pth"
    if not w.exists():
        pytest.skip("DeOldify weights not downloaded")
    from src.deoldify import load_deoldify

    assert sum(p.numel() for p in load_deoldify(w, device="cpu").parameters()) > 60e6


def _fake_colorizer(**kw):
    return DeOldifyColorizer(model=nn.Conv2d(3, 3, 1), render_factor=4, **kw)


def test_color_photo_is_skipped():
    rng = np.random.default_rng(0)
    im = (rng.integers(0, 255, (48, 40, 3))).astype(np.uint8)
    c = _fake_colorizer()
    assert np.array_equal(c.colorize(im), im) and not c.last_info["ran"]


def test_gray_photo_keeps_size_and_luminance():
    g = np.repeat(np.random.default_rng(1).integers(40, 200, (48, 40, 1)), 3, axis=2).astype(np.uint8)
    c = _fake_colorizer()
    out = c.colorize(g)
    assert out.shape == g.shape and c.last_info["ran"]
    y_in, y_out = g[..., 0].astype(int), (0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2])
    assert np.abs(y_in - y_out).mean() < 4                                    # the photo's own luminance is kept


def test_switched_off_returns_input():
    g = np.zeros((16, 16, 3), np.uint8)
    assert np.array_equal(_fake_colorizer(enabled=False).colorize(g), g)
