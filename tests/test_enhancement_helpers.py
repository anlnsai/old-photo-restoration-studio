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
