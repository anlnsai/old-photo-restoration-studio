"""Helper-logic tests that need no model. Model-based checks run in notebooks/05_enhancement."""
from src.enhancement import MAX_OUTPUT_SIDE, compute_outscale, keep_face


def test_output_cap():
    assert compute_outscale(1000, 1000, 4.0) == 4.0
    assert compute_outscale(3000, 4000, 4.0) == 1.024
    assert compute_outscale(8000, 6000, 4.0) == 1.0
    assert max(3000, 4000) * compute_outscale(3000, 4000) <= MAX_OUTPUT_SIDE


def test_face_size_filter():
    assert keep_face([0, 0, 40, 50, 0.9])
    assert not keep_face([0, 0, 20, 50, 0.9])
    assert not keep_face([0, 0, 50, 31, 0.9])


def test_oom_detection():
    import torch

    from src.gpu import is_oom

    assert is_oom(RuntimeError("CUDA error: out of memory"))
    assert is_oom(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate"))
    assert not is_oom(RuntimeError("shape mismatch"))
    assert not is_oom(ValueError("out of memory"))


def test_upscale_falls_back_when_memory_is_short():
    """Tiles halve down to 64, then the upscale drops to 2x, then a clear error is raised."""
    import numpy as np
    import pytest

    from src.enhancement import Enhancer

    class FakeUp:
        tile = 256
        calls = []

        def enhance(self, bgr, outscale):
            FakeUp.calls.append((self.tile, outscale))
            if outscale > 2.0 or self.tile > 64:
                raise RuntimeError("CUDA error: out of memory")
            return np.zeros((8, 8, 3), np.uint8), None

    e = Enhancer(FakeUp(), None, restore_faces=False)
    out = e._upscale(np.zeros((4, 4, 3), np.uint8), 4.0)
    assert out.shape == (8, 8, 3) and FakeUp.calls[-1][1] == 2.0
    assert "2x" in e.last_note

    class AlwaysOom(FakeUp):
        def enhance(self, bgr, outscale):
            raise RuntimeError("CUDA error: out of memory")

    with pytest.raises(RuntimeError, match="Not enough GPU memory"):
        Enhancer(AlwaysOom(), None, restore_faces=False)._upscale(np.zeros((4, 4, 3), np.uint8), 4.0)


def test_default_detail_is_half():
    from src.enhancement import DEFAULT_DETAIL

    assert DEFAULT_DETAIL == 0.5


def _photo(h=24, w=32, seed=0):
    import cv2
    import numpy as np
    rng = np.random.default_rng(seed)
    im = cv2.GaussianBlur(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), (0, 0), 2)
    return cv2.normalize(im, None, 20, 235, cv2.NORM_MINMAX)


def _lab(im):
    import cv2
    import numpy as np
    return cv2.cvtColor(im.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def test_keep_colors_takes_hue_and_saturation_from_the_source():
    """An upscaler that shifts the colors (here: a strong blue cast) leaves with the source's colors."""
    import cv2
    import numpy as np

    from src.enhancement import keep_colors

    src = _photo()
    up = cv2.resize(src, (128, 96), interpolation=cv2.INTER_CUBIC)
    shifted = up.copy(); shifted[..., 2] = np.clip(shifted[..., 2].astype(int) + 60, 0, 255)
    out = keep_colors(shifted, src)
    assert out.shape == up.shape
    d_ab = np.abs(_lab(out)[..., 1:] - _lab(up)[..., 1:]).mean()
    assert d_ab < 1.0 < np.abs(_lab(shifted)[..., 1:] - _lab(up)[..., 1:]).mean()


def test_keep_colors_keeps_fine_detail_and_the_source_tone():
    import cv2
    import numpy as np

    from src.enhancement import keep_colors

    src = _photo(seed=1)
    up = cv2.resize(src, (128, 96), interpolation=cv2.INTER_CUBIC)
    detail = (np.indices(up.shape[:2]).sum(0) % 2 * 16 - 8)[..., None]          # 1-px checkerboard: added detail
    enhanced = np.clip(up.astype(int) + detail + 25, 0, 255).astype(np.uint8)   # detail plus a brightness shift
    out = keep_colors(enhanced, src)
    L_out, L_up = _lab(out)[..., 0], _lab(up)[..., 0]
    assert abs(L_out.mean() - L_up.mean()) < 1.0                                 # the brightness shift is undone
    assert np.abs(L_out - cv2.GaussianBlur(L_out, (0, 0), 1)).mean() > 2.0        # the fine detail is kept
    no_tone = keep_colors(enhanced, src, keep_tone=False)
    assert _lab(no_tone)[..., 0].mean() > L_up.mean() + 5                        # keep_tone=False keeps the shift


def test_enhancer_keeps_the_input_colors_by_default():
    import numpy as np

    from src.enhancement import Enhancer

    class CastUp:                                  # 2x upscaler that adds a color cast (BGR in, BGR out)
        tile = 256

        def enhance(self, bgr, outscale):
            big = np.kron(bgr, np.ones((2, 2, 1), np.uint8)).astype(int)
            big[..., 0] += 50                      # more blue
            return np.clip(big, 0, 255).astype(np.uint8), None

    src = _photo()
    on = Enhancer(CastUp(), None, scale=2.0, restore_faces=False, detail=1.0)
    off = Enhancer(CastUp(), None, scale=2.0, restore_faces=False, detail=1.0, preserve_color=False)
    import cv2
    ref = _lab(cv2.resize(src, (64, 48), interpolation=cv2.INTER_CUBIC))         # the source's colors at 2x
    d_on = np.abs(_lab(on.enhance(src))[..., 1:] - ref[..., 1:]).mean()
    d_off = np.abs(_lab(off.enhance(src))[..., 1:] - ref[..., 1:]).mean()
    assert on.last_info["preserve_color"] and d_on < 1.0 and d_off > 5.0
