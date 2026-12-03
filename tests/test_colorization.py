"""Skip-rule tests that need no model. Model-based checks run in notebooks/04_colorization."""
import numpy as np
import pytest

from src.colorization import Colorizer, classify_color, is_grayscale, to_gray, to_sepia


@pytest.fixture(scope="module")
def color_image():
    rng = np.random.default_rng(0)
    import cv2
    im = cv2.GaussianBlur(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8), (0, 0), 12)
    return cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX)


class FakePipeline:
    input_size = 512
    calls = 0

    def process(self, bgr):
        self.calls += 1
        out = bgr.copy()
        out[..., 2] = 200          # add red so the output visibly has color
        return out


def test_classes(color_image):
    assert classify_color(color_image) == "color"
    assert classify_color(to_gray(color_image)) == "gray"
    assert classify_color(to_sepia(to_gray(color_image))) == "sepia"
    assert is_grayscale(to_gray(color_image)) and not is_grayscale(color_image)


def test_color_input_is_colorized_by_default(color_image):
    """Every photo is colorized, color photos included (COLORIZE_ALL)."""
    fake = FakePipeline()
    c = Colorizer(fake)
    c.colorize(color_image)
    assert fake.calls == 1 and c.last_info["ran"] and c.last_info["kind"] == "color"


def test_skip_rule_when_colorize_all_is_off(color_image):
    fake = FakePipeline()
    c = Colorizer(fake, colorize_all=False)
    out = c.colorize(color_image)
    assert fake.calls == 0 and not c.last_info["ran"] and np.array_equal(out, color_image)


def test_gray_input_is_colorized(color_image):
    fake = FakePipeline()
    c = Colorizer(fake)
    src = to_gray(color_image)
    out = c.colorize(src)
    assert fake.calls == 1 and c.last_info["ran"] and out.shape == src.shape


def test_switched_off_returns_input(color_image):
    c = Colorizer(FakePipeline(), enabled=False)
    src = to_gray(color_image)
    assert np.array_equal(c.colorize(src), src) and not c.last_info["ran"]


def test_orange_toned_color_photo_is_not_sepia():
    """Regression: a color photo with one dominant orange hue (hue spread ~0.21) was labelled sepia."""
    pytest.importorskip("skimage")
    import cv2
    from skimage import data

    cat = cv2.resize(data.chelsea(), (512, 341), interpolation=cv2.INTER_AREA)
    assert classify_color(cat) == "color"
    assert classify_color(to_sepia(to_gray(cat))) == "sepia"      # real sepia must still be recognised


def test_blend_chroma_scales_color_toward_gray():
    from src.colorization import blend_chroma, chroma_stats

    rng = np.random.default_rng(0)
    im = rng.integers(40, 220, (24, 24, 3)).astype(np.uint8)
    assert blend_chroma(im, 1.0) is im
    gray = blend_chroma(im, 0.0)
    assert np.abs(gray[..., 0].astype(int) - gray[..., 1]).max() <= 2             # no color left
    half = blend_chroma(im, 0.5)
    assert chroma_stats(gray)[0] < chroma_stats(half)[0] < chroma_stats(im)[0]


def test_default_is_half_strength_and_full_strength_is_available(color_image):
    from src.colorization import DEFAULT_CHROMA_SCALE, chroma_stats

    assert DEFAULT_CHROMA_SCALE == 0.5
    src = to_gray(color_image)
    half = Colorizer(FakePipeline()).colorize(src)
    full = Colorizer(FakePipeline(), chroma_scale=1.0).colorize(src)
    assert chroma_stats(half)[0] < chroma_stats(full)[0]
    c = Colorizer(FakePipeline())
    c.colorize(src)
    assert c.last_info["chroma_scale"] == 0.5


def test_default_weights_are_pinned():
    import re

    from src.colorization import DDCOLOR_REVISION, DDCOLOR_REVISIONS, DDCOLOR_REPO_COMMIT, DEFAULT_MODEL_ID

    assert DEFAULT_MODEL_ID == "piddnad/ddcolor_artistic"
    assert re.fullmatch(r"[0-9a-f]{40}", DDCOLOR_REVISION) and DDCOLOR_REVISION.startswith("aa10f72f")
    assert DDCOLOR_REVISIONS["piddnad/ddcolor_modelscope"].startswith("060f6749")
    assert DDCOLOR_REPO_COMMIT == "2adb63f"


def test_kind_from_the_caller_decides(color_image):
    """With the skip rule on, the repair stage's class of the original photo decides: 'color' is not colorized."""
    fake = FakePipeline()
    c = Colorizer(fake, colorize_all=False)
    out = c.colorize(to_gray(color_image), kind="color")
    assert fake.calls == 0 and not c.last_info["ran"] and c.last_info["kind"] == "color"
    c.colorize(to_gray(color_image), kind="sepia")
    assert fake.calls == 1 and c.last_info["ran"]
