import numpy as np
from PIL import Image

from pipeline import Pipeline, prepare_image


class FakeColorizer:
    last_info = {}

    def colorize(self, im):
        self.last_info = dict(ran=True, kind="gray", reason="ok")
        return im


class FakeEnhancer:
    last_info = {}
    face_weight = 0.7

    def enhance(self, im):
        self.last_info = dict(ran=True, outscale=2.0, face_step="skipped (no face found)")
        return np.kron(im, np.ones((2, 2, 1), np.uint8))


def test_missing_stages_are_skipped_and_logged():
    im = np.zeros((16, 16, 3), np.uint8)
    out = Pipeline().run(im)
    assert np.array_equal(out["output"], im)
    assert sum("not available yet" in l for l in out["log"]) == 4


def test_stage_order_and_switches():
    im = np.zeros((16, 16, 3), np.uint8)
    p = Pipeline(colorizer=FakeColorizer(), enhancer=FakeEnhancer())
    assert p.run(im, ["colorize"])["output"].shape == im.shape            # enhance off
    assert p.run(im, ["colorize", "enhance"])["output"].shape == (32, 32, 3)
    assert p.run(im, [])["output"] is im                                    # everything off


def test_face_weight_is_forwarded():
    p = Pipeline(enhancer=FakeEnhancer())
    p.run(np.zeros((8, 8, 3), np.uint8), ["enhance"], face_weight=0.3)
    assert p.enhancer.face_weight == 0.3


def test_prepare_image_flattens_alpha_and_returns_rgb():
    rgba = Image.new("RGBA", (10, 10), (0, 0, 0, 0))                      # fully transparent
    arr = prepare_image(rgba)
    assert arr.shape == (10, 10, 3) and arr.min() == 255                   # flattened onto white


def test_stage3_output_is_the_input_of_colorize_and_enhance():
    """Chain check: detect -> repair -> colorize -> enhance, each stage gets the previous stage's output."""
    seen = {}

    class Det:
        def predict(self, im):
            seen["detector_in"] = im
            return np.ones(im.shape[:2], np.uint8)

    class Rep:
        last_info = {"mask_ratio": 1.0, "note": ""}

        def restore(self, im, mask):
            seen["repair_mask_sum"] = int(mask.sum())
            return np.full_like(im, 77)                      # recognisable repaired image

    class Col(FakeColorizer):
        def colorize(self, im):
            seen["colorizer_in"] = im
            return super().colorize(im)

    class Enh(FakeEnhancer):
        def enhance(self, im):
            seen["enhancer_in"] = im
            return super().enhance(im)

    src = np.zeros((8, 8, 3), np.uint8)
    out = Pipeline(Det(), Rep(), Col(), Enh()).run(src)
    assert seen["repair_mask_sum"] == 64                      # repair received the detector's mask
    assert (seen["colorizer_in"] == 77).all()                 # colorizer received the repaired image
    assert (seen["enhancer_in"] == 77).all()                  # enhancer received the colorizer's output
    assert (out["repaired"] == 77).all() and out["output"].shape == (16, 16, 3)
    assert any(l.startswith("repair: done") for l in out["log"])


def test_repair_options_are_forwarded_and_repaired_mask_is_shown():
    seen = {}

    class Det:
        def predict(self, im):
            return np.ones(im.shape[:2], np.uint8)

    class Rep:
        last_info = {}

        def restore(self, im, mask=None, fix_fading=None, repair_large_damage=False):
            seen.update(fix_fading=fix_fading, large=repair_large_damage)
            self.last_info = {"mask": np.zeros(im.shape[:2], np.uint8), "mask_ratio": 0.0, "note": ""}
            return im

    out = Pipeline(Det(), Rep()).run(np.zeros((8, 8, 3), np.uint8), ["detect", "repair"], fix_fading=True,
                                     repair_large_damage=True)
    assert seen == {"fix_fading": True, "large": True}
    assert out["mask"].sum() == 0                                   # the mask the repair used, not the raw detection


def test_colorizer_gets_the_repair_stages_class_of_the_photo():
    seen = {}

    class Rep:
        last_info = {}

        def restore(self, im, mask=None, fix_fading=None, repair_large_damage=False):
            self.last_info = {"kind": "color", "mask_ratio": 0.0, "note": ""}
            return im

    class Col:
        last_info = {}

        def colorize(self, im, kind=None):
            seen["kind"] = kind
            self.last_info = dict(ran=False, kind=kind, reason="photo already has color")
            return im

    Pipeline(None, Rep(), Col()).run(np.zeros((8, 8, 3), np.uint8), ["repair", "colorize"])
    assert seen["kind"] == "color"
    Pipeline(None, Rep(), Col()).run(np.zeros((8, 8, 3), np.uint8), ["colorize"])     # repair off: classified later
    assert seen["kind"] is None


def test_marked_damage_is_forwarded_to_the_repair():
    seen = {}

    class Rep:
        last_info = {}

        def restore(self, im, mask=None, fix_fading=None, repair_large_damage=False, marked=None):
            seen["marked"] = marked
            self.last_info = {"mask_ratio": 0.0, "note": ""}
            return im

    mark = np.ones((8, 8), bool)
    Pipeline(None, Rep()).run(np.zeros((8, 8, 3), np.uint8), ["repair"], marked=mark)
    assert seen["marked"] is mark


def test_on_stage_reports_each_enabled_stage_in_order():
    seen = []
    p = Pipeline(colorizer=FakeColorizer(), enhancer=FakeEnhancer())
    p.run(np.zeros((8, 8, 3), np.uint8), stages=["colorize", "enhance"], on_stage=seen.append)
    assert seen == ["colorize", "enhance", "done"]
    seen.clear()
    p.run(np.zeros((8, 8, 3), np.uint8), on_stage=seen.append)       # missing stages are still reported
    assert seen == ["detect", "repair", "colorize", "enhance", "done"]
