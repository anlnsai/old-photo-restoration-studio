"""ARTeFACT (Ivanova et al., 2025): real damaged media with hand-drawn damage masks, for the damage detector.

Hugging Face: ``danielaivanova/damaged-media`` (418 items, one ``train`` split). Each item has an RGB image, an
annotation of per-pixel class ids and its material and content. Notebook 03 (section 16.12) fine-tunes the detector
on it.

Class ids: 0 clean, 1 material loss, 2 peel, 3 dust, 4 scratch, 5 hair, 6 dirt, 7 fold, 8 writing, 9 cracks,
10 staining, 11 stamp, 12 sticker, 13 puncture, 14 burn marks, 15 light leak, 255 background (outside the object).

**Which classes count as damage.** The detector feeds an inpainter, so the target is damage that should be filled
from its surroundings: material loss, peel, dust, scratches, hairs, dirt, folds, cracks and punctures
(``REPAIR_CLASSES``). Writing, stamps and stickers are content, and staining, burn marks and light leaks are
discolorations over intact image, so they are left out of the target. Tears appear as material loss, cracks or
folds.

**Split.** The items are sorted by id. Notebook 02 trained its U-Net on tiles of all 418 items, using the first 85%
of the tiles (sorted by name, so roughly the first 85% of the ids) for training. The test split here is the last
10% of the ids, which notebook 02 used only for validation; validation is the 10% before it; training is the rest.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

REPO_ID = "danielaivanova/damaged-media"
REPAIR_CLASSES = (1, 2, 3, 4, 5, 6, 7, 9, 13)
LARGE_CLASSES = (1, 2, 7, 9, 13)          # material loss, peel, fold, cracks, puncture: tears and losses
SMALL_CLASSES = (3, 4, 5, 6)              # dust, scratch, hair, dirt
BACKGROUND = 255


@dataclass
class ArtefactSet:
    ids: List[str] = field(default_factory=list)
    images: List[np.ndarray] = field(default_factory=list)        # uint8 RGB
    annotations: List[np.ndarray] = field(default_factory=list)   # uint8 class ids (255 = background)
    materials: List[str] = field(default_factory=list)
    contents: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.ids)

    def masks(self, classes=REPAIR_CLASSES) -> List[np.ndarray]:
        return [np.isin(a, classes).astype(np.uint8) for a in self.annotations]

    def is_photo(self) -> np.ndarray:
        return np.array([c == "Photographic depiction" for c in self.contents])

    def subset(self, idx) -> "ArtefactSet":
        idx = list(idx)
        return ArtefactSet([self.ids[i] for i in idx], [self.images[i] for i in idx], [self.annotations[i] for i in idx],
                           [self.materials[i] for i in idx], [self.contents[i] for i in idx])


def resize_pair(image: np.ndarray, annotation: np.ndarray, long_side: int):
    """Shrink an image (area filter) and its annotation (nearest neighbour) so the longer side is ``long_side``."""
    h, w = image.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return image, annotation
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return (cv2.resize(image, size, interpolation=cv2.INTER_AREA),
            cv2.resize(annotation, size, interpolation=cv2.INTER_NEAREST))


def load_artefact(cache_dir: Optional[Path] = None, long_side: int = 1024) -> ArtefactSet:
    """Download the parquet files (about 4 GB, once) and decode every item at ``long_side`` pixels, sorted by id."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    root = Path(snapshot_download(REPO_ID, repo_type="dataset", local_dir=str(cache_dir) if cache_dir else None,
                                  allow_patterns=["*.parquet"]))
    rows = []
    for f in sorted(root.rglob("*.parquet")):
        t = pq.read_table(f, columns=["id", "image", "annotation", "material", "content"])
        for r in t.to_pylist():
            im = np.array(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"))
            an = np.array(Image.open(io.BytesIO(r["annotation"]["bytes"])))
            an = np.where(an > 255, BACKGROUND, an).astype(np.uint8)
            im, an = resize_pair(im, an, long_side)
            rows.append((r["id"], im, an, r["material"], r["content"]))
    rows.sort(key=lambda r: r[0])
    return ArtefactSet(*[list(x) for x in zip(*rows)])


def split_ids(n: int):
    """Indices (train, validation, test) of a set sorted by id: the last 10% test, the 10% before it validation."""
    n_test = max(1, round(0.10 * n))
    n_val = max(1, round(0.10 * n))
    idx = np.arange(n)
    return idx[: n - n_test - n_val], idx[n - n_test - n_val: n - n_test], idx[n - n_test:]


def damage_counts(pred: np.ndarray, annotation: np.ndarray, classes=REPAIR_CLASSES, tolerance: int = 3):
    """Recall of the hand-marked damage of ``classes`` and precision of the predicted mask.

    Precision counts a predicted pixel as correct when it lies within ``tolerance`` pixels of any marked damage of
    any class (hand-drawn outlines are not pixel-exact, and a detector that flags a stain is not wrong about there
    being damage). Background pixels (outside the object) are ignored. Returns pixel counts so the scores can be
    pooled over photos: (target pixels found, target pixels, predicted pixels near damage, predicted pixels);
    recall = first / second, precision = third / fourth.
    """
    pred = pred.astype(bool) & (annotation != BACKGROUND)
    target = np.isin(annotation, classes)
    any_dmg = (annotation > 0) & (annotation != BACKGROUND)
    near = cv2.dilate(any_dmg.astype(np.uint8), np.ones((2 * tolerance + 1,) * 2, np.uint8)) > 0
    tp_r, n_t = int((pred & target).sum()), int(target.sum())
    tp_p, n_p = int((pred & near).sum()), int(pred.sum())
    return tp_r, n_t, tp_p, n_p


__all__ = ["REPO_ID", "REPAIR_CLASSES", "LARGE_CLASSES", "SMALL_CLASSES", "ArtefactSet", "load_artefact", "split_ids",
           "resize_pair", "damage_counts"]
