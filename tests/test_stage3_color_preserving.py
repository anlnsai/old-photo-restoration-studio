"""ColorPreservingRepair: a color photo changes only where it is damaged; gray and sepia photos get tone correction
of the lightness + inpainting and keep their own tint (the repair never turns a photo gray); fix_fading is opt-in.
Fakes stand in for the models."""
import numpy as np

from src.stage3 import ColorPreservingRepair, guard_mask


class FakeDetector:
    def __init__(self, mask):
        self.mask, self.calls = mask, 0

    def predict(self, image):
        self.calls += 1
        return self.mask


class FakeTone:
    """Brightens luminance by 40 and returns a gray image, like ToneCorrector."""

    def __init__(self):
        self.calls = 0

    def __call__(self, rgb):
        self.calls += 1
        y = np.clip(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2] + 40, 0, 255).astype(np.uint8)
        return np.repeat(y[..., None], 3, axis=2)


class FakeInpainter:
    """Like LamaInpainter: fills masked pixels (here with 0) and copies nothing else."""

    def __call__(self, rgb, mask):
        out = rgb.copy()
        out[mask > 0] = 0
        return out


def color_photo(seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 180, (48, 48, 1))
    return np.clip(base + np.array([60, 0, -50]), 0, 255).astype(np.uint8)          # strongly red-tinted


def gray_photo(seed=1):
    return np.repeat(np.random.default_rng(seed).integers(40, 200, (48, 48, 1)), 3, axis=2).astype(np.uint8)


def scratch_mask(shape=(48, 48)):
    m = np.zeros(shape, np.uint8)
    m[20:23, 5:40] = 1
    return m


def make(mask, **kw):
    kw = dict(dict(mask_min_contrast=None, mask_max_area=None, tone_max_spread=None), **kw)
    return ColorPreservingRepair(FakeDetector(mask), FakeTone(), FakeInpainter(), **kw)


def test_color_photo_is_unchanged_outside_the_damage():
    im, m = color_photo(), scratch_mask()
    rep = make(m)
    out = rep.restore(im)
    assert out.shape == im.shape and out.dtype == np.uint8
    assert np.array_equal(out[m == 0], im[m == 0])                 # every undamaged pixel identical
    assert (out[m > 0] == 0).all()                                 # damaged pixels were repaired
    assert rep.tone.calls == 0 and rep.last_info["tone_corrected"] is False
    assert rep.last_info["kind"] == "color"


def test_color_photo_without_damage_comes_back_identical():
    im = color_photo(3)
    out = make(np.zeros((48, 48), np.uint8)).restore(im)
    assert np.array_equal(out, im)


def test_given_mask_is_used_and_detector_not_called():
    im, m = color_photo(), scratch_mask()
    rep = make(np.ones((48, 48), np.uint8))
    out = rep.restore(im, m)
    assert rep.detector.calls == 0
    assert np.array_equal(out[m == 0], im[m == 0])


def test_gray_photo_gets_tone_correction():
    im, m = gray_photo(), scratch_mask()
    rep = make(m)
    out = rep.restore(im)
    assert rep.tone.calls == 1 and rep.last_info["tone_corrected"] is True
    assert out[m == 0].astype(int).mean() > im[m == 0].astype(int).mean() + 30    # brightened by the fake tone net


def test_fix_fading_corrects_a_color_photo_and_keeps_its_color():
    im, m = color_photo(), scratch_mask()
    rep = make(m)
    out = rep.restore(im, fix_fading=True)
    assert rep.tone.calls == 1 and rep.last_info["tone_corrected"] is True
    assert out[m == 0].astype(int).mean() > im[m == 0].astype(int).mean() + 20    # brighter everywhere
    assert (out[..., 0].astype(int) - out[..., 2]).mean() > 40                     # still red, not gray


def test_fix_fading_can_be_set_per_instance():
    rep = make(scratch_mask(), fix_fading=True)
    rep.restore(color_photo())
    assert rep.last_info["tone_corrected"] is True


def test_guard_mask_keeps_a_contrasting_scratch_and_drops_a_flat_region():
    im = np.full((64, 64, 3), 120, np.uint8)
    im[30, 5:60] = 250                                              # thin bright scratch
    m = np.zeros((64, 64), np.uint8)
    m[29:32, 5:60] = 1                                              # region around the scratch
    m[5:15, 5:15] = 1                                               # flat area wrongly flagged
    g = guard_mask(m, im, min_contrast=10, max_area=None)
    assert g[30, 30] == 1 and g[10, 10] == 0
    assert np.array_equal(guard_mask(m, im, None, None), m)


def test_unfaded_gray_photo_skips_tone_correction():
    im = np.repeat(np.linspace(0, 255, 48 * 48).reshape(48, 48, 1), 3, axis=2).astype(np.uint8)   # full range: not faded
    m = scratch_mask()
    rep = make(m, tone_max_spread=240)
    out = rep.restore(im)
    assert rep.tone.calls == 0 and np.array_equal(out[m == 0], im[m == 0])


def test_large_regions_are_skipped_unless_asked():
    im, m = color_photo(), np.zeros((48, 48), np.uint8)
    m[10:30, 10:30] = 1                                             # 17% of the photo: a tear, not dust
    m[40, 40] = 1                                                   # one dust pixel
    rep = make(m, mask_max_area=0.01)
    out = rep.restore(im)
    assert np.array_equal(out[10:30, 10:30], im[10:30, 10:30]) and out[40, 40].sum() == 0
    out = rep.restore(im, repair_large_damage=True)
    assert (out[10:30, 10:30] == 0).all()
    assert rep.last_info["mask"].sum() == m.sum()


def test_gray_photo_gets_large_damage_repaired_by_default():
    im, m = gray_photo(), np.zeros((48, 48), np.uint8)
    m[10:30, 10:30] = 1                                             # a tear on a gray photo
    rep = make(m, mask_max_area=0.01)
    rep.restore(im)
    assert rep.last_info["mask"].sum() == m.sum()                  # the guard applies to color photos only


def test_damage_the_user_marks_is_always_repaired():
    """A large blob the guard drops on a color photo is repaired when the user paints it in the app."""
    im, m = color_photo(), np.zeros((48, 48), np.uint8)
    m[8:40, 8:40] = 1                                                # large, square: not crack-like, guard drops it
    rep = make(m, mask_max_area=0.01)
    rep.restore(im)
    assert rep.last_info["mask"].sum() == 0
    rep.restore(im, marked=m)
    assert rep.last_info["mask"].sum() == m.sum()


def test_keep_cracks_option_keeps_a_crack_like_region():
    """keep_cracks (an option): a long thin bright crack larger than the size limit is kept; a large blob that matches its surroundings is not."""
    import cv2

    rng = np.random.default_rng(0)
    im = cv2.GaussianBlur(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8), (0, 0), 6)
    im = cv2.normalize(im, None, 30, 120, cv2.NORM_MINMAX)
    crack = np.zeros((256, 256), np.uint8)
    pts = np.array([[0, 60], [90, 100], [180, 80], [255, 140]])
    cv2.polylines(crack, [pts], False, 1, 4)
    cv2.polylines(im, [pts], False, (235, 230, 215), 4)
    blob = np.zeros_like(crack); blob[150:230, 30:120] = 1
    kept = guard_mask(crack | blob, im, keep_cracks=True)
    assert (kept & crack).sum() == crack.sum() and (kept & blob).sum() == 0
    assert (guard_mask(crack | blob, im) & crack).sum() == 0                         # the default size-only rule drops it


def test_mask_dilation_covers_the_outline():
    im, m = gray_photo(), np.zeros((48, 48), np.uint8)
    m[24, 10:30] = 1
    rep = make(m, mask_dilate=2)
    rep.restore(im)
    assert rep.last_info["mask"].sum() > 3 * m.sum() and rep.last_info["mask"][m > 0].all()


def sepia_photo(seed=2):
    rng = np.random.default_rng(seed)
    g = rng.integers(40, 160, (48, 48)).astype(np.float32)
    return np.clip(np.stack([g * 1.0 + 30, g * 0.85 + 15, g * 0.6], -1), 0, 255).astype(np.uint8)


def test_sepia_photo_keeps_its_tint_after_tone_correction():
    """The tone network returns gray; the repair puts the photo's own chroma back, so sepia stays sepia."""
    import cv2

    im, m = sepia_photo(), scratch_mask()
    rep = make(m, tone_max_spread=None)
    out = rep.restore(im)
    assert rep.last_info["kind"] == "sepia" and rep.last_info["tone_corrected"] is True
    ycc_in, ycc_out = cv2.cvtColor(im, cv2.COLOR_RGB2YCrCb), cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)
    keep = m == 0
    assert np.abs(ycc_out[..., 1:][keep].astype(int) - ycc_in[..., 1:][keep]).max() <= 2       # same chroma
    assert (out[..., 0].astype(int) - out[..., 2])[keep].mean() > 20                           # still warm, not gray
