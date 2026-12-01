import numpy as np

from src.stage3 import ChromaKeepingRepair


class FakeInner:
    """Stands in for RepairPipeline: returns a gray image, brighter by 10, and records its input."""

    detector = object()

    def __init__(self):
        self.seen = None
        self.last_info = {}

    def restore(self, image, mask=None):
        self.seen = image
        self.last_info = {"mask": np.zeros(image.shape[:2], np.uint8), "mask_ratio": 0.0, "note": ""}
        y = np.clip(image[..., 0].astype(int) + 10, 0, 255).astype(np.uint8)
        return np.stack([y] * 3, axis=-1)


def _color_photo():
    rng = np.random.default_rng(0)
    base = rng.integers(60, 180, (32, 32, 1))
    return np.clip(base + np.array([60, 0, -50]), 0, 255).astype(np.uint8)       # strongly red-tinted


def test_color_photo_keeps_its_color():
    im = _color_photo()
    inner = FakeInner()
    out = ChromaKeepingRepair(inner).restore(im)
    assert out.shape == im.shape and out.dtype == np.uint8
    assert np.all(inner.seen[..., 0] == inner.seen[..., 1])                       # the repair saw a gray image
    assert (out[..., 0].astype(int) - out[..., 2]).mean() > 40                    # still red, not gray


def test_gray_photo_takes_the_plain_path():
    g = np.repeat(np.random.default_rng(1).integers(0, 255, (16, 16, 1)), 3, axis=2).astype(np.uint8)
    inner = FakeInner()
    out = ChromaKeepingRepair(inner).restore(g)
    assert inner.seen is g and np.array_equal(out[..., 0], np.clip(g[..., 0].astype(int) + 10, 0, 255))
