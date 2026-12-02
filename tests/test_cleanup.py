import cv2
import numpy as np

from src.cleanup import bright_crack_mask, clamp_chroma, remove_bright_cracks


def _dark_with_crack():
    im = np.full((400, 400, 3), 20, np.uint8)
    cv2.line(im, (50, 20), (330, 380), (255, 255, 255), 3)          # a long, thin, bright crack
    return im


def test_long_thin_crack_on_dark_background_is_found_and_removed():
    im = _dark_with_crack()
    assert bright_crack_mask(im).any()
    out = remove_bright_cracks(im)
    assert out[..., 0].max() < 120 and out.shape == im.shape        # the crack is filled from the dark surroundings


def test_short_or_wide_bright_things_are_kept():
    im = np.full((400, 400, 3), 20, np.uint8)
    cv2.circle(im, (200, 200), 40, (255, 255, 255), -1)             # a bright blob, not a crack
    cv2.line(im, (10, 10), (60, 10), (255, 255, 255), 3)            # a crack shorter than 150 px
    assert not bright_crack_mask(im).any()
    assert remove_bright_cracks(im) is im


def test_clamp_chroma_limits_color_and_keeps_lightness():
    from skimage.color import rgb2lab

    rng = np.random.default_rng(0)
    im = rng.integers(0, 255, (32, 32, 3)).astype(np.uint8)
    out = clamp_chroma(im, 10.0)
    lab_in, lab_out = rgb2lab(im), rgb2lab(out)
    assert np.hypot(lab_out[..., 1], lab_out[..., 2]).max() <= 11.0      # 8-bit rounding of extreme colors allows a little over the cap
    assert np.abs(lab_in[..., 0] - lab_out[..., 0]).mean() < 1.0


def test_average_chroma_is_between_the_inputs():
    from skimage.color import rgb2lab

    from src.cleanup import average_chroma

    rng = np.random.default_rng(0)
    a = rng.integers(40, 220, (16, 16, 3)).astype(np.uint8)
    b = np.clip(a.astype(int)[:, :, ::-1], 0, 255).astype(np.uint8)
    avg = average_chroma([a, b])
    la, lb, lm = rgb2lab(a), rgb2lab(b), rgb2lab(avg)
    lo, hi = np.minimum(la[..., 1:], lb[..., 1:]) - 1.5, np.maximum(la[..., 1:], lb[..., 1:]) + 1.5
    assert avg.shape == a.shape and np.all(lm[..., 1:] >= lo) and np.all(lm[..., 1:] <= hi)


def test_tint_hint_weights():
    from skimage.color import rgb2lab

    from src.cleanup import tint_hint

    gray = np.full((16, 16, 3), 128, np.uint8)
    tinted = np.stack([np.full((16, 16), 160), np.full((16, 16), 128), np.full((16, 16), 90)], -1).astype(np.uint8)
    assert tint_hint(gray, tinted, 0.0) is gray
    c_half = np.hypot(*rgb2lab(tint_hint(gray, tinted, 0.5))[..., 1:].transpose(2, 0, 1)).mean()
    c_full = np.hypot(*rgb2lab(tint_hint(gray, tinted, 1.0))[..., 1:].transpose(2, 0, 1)).mean()
    assert 0.5 < c_half < c_full
