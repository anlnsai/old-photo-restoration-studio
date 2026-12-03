"""Unit tests for Stage 1 dataset abstractions and pair discovery (no GPU or downloads)."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
import pytest

from src.data import (
    ColorizationDataset,
    DamageDataset,
    FaceRestorationDataset,
    SyntheticTripletDataset,
    collect_damage_pairs,
)
import src.dataloader as legacy_dl


def _write_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path)


def _write_mask(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)


def test_damage_dataset_crops_upscales_and_binarizes_masks(tmp_path):
    img_dir = tmp_path / "images"
    msk_dir = tmp_path / "masks"
    # Small image (< crop_size=32) tests automatic upscaling
    _write_rgb(img_dir / "a.png", np.full((20, 24, 3), 180, dtype=np.uint8))
    mask = np.zeros((20, 24), dtype=np.uint8)
    mask[8:12, 10:14] = 255
    _write_mask(msk_dir / "a.png", mask)

    ds = DamageDataset((img_dir, msk_dir), crop_size=32, is_training=False)
    assert len(ds) == 1
    sample = ds[0]

    assert sample["image"].shape == (3, 32, 32)
    assert sample["mask"].shape == (1, 32, 32)
    assert sample["image"].dtype == torch.float32
    assert 0.0 <= float(sample["image"].min()) <= float(sample["image"].max()) <= 1.0
    assert set(torch.unique(sample["mask"]).tolist()).issubset({0.0, 1.0})
    assert float(sample["mask"].sum()) > 0.0
    assert sample["sample_id"] == "a"


def test_damage_dataset_rejects_invalid_samples():
    with pytest.raises(ValueError):
        DamageDataset("not-a-valid-samples-spec")  # type: ignore[arg-type]


def test_synthetic_triplet_dataset_preserves_alignment(tmp_path):
    split = tmp_path / "train"
    _write_rgb(split / "damaged" / "s1.png", np.full((40, 40, 3), 200, dtype=np.uint8))
    _write_rgb(split / "clean" / "s1.png", np.full((40, 40, 3), 100, dtype=np.uint8))
    _write_mask(split / "masks" / "s1.png", np.full((40, 40), 255, dtype=np.uint8))
    # Unpaired file must be ignored
    _write_rgb(split / "damaged" / "orphan.png", np.zeros((40, 40, 3), dtype=np.uint8))

    ds_full = SyntheticTripletDataset(split, crop_size=None, is_training=False)
    assert len(ds_full) == 1
    out = ds_full[0]
    assert out["damaged"].shape == (3, 40, 40)
    assert out["clean"].shape == (3, 40, 40)
    assert out["mask"].shape == (1, 40, 40)
    assert out["sample_id"] == "s1.png"
    assert torch.allclose(out["mask"], torch.ones((1, 40, 40)))

    ds_crop = SyntheticTripletDataset(split, crop_size=24, is_training=True)
    cropped = ds_crop[0]
    assert cropped["damaged"].shape == (3, 24, 24)
    assert cropped["clean"].shape == (3, 24, 24)
    assert cropped["mask"].shape == (1, 24, 24)


def test_face_and_colorization_datasets(tmp_path):
    face_dir = tmp_path / "faces"
    _write_rgb(face_dir / "color" / "f1.png", np.full((48, 48, 3), 160, dtype=np.uint8))
    _write_rgb(face_dir / "gray" / "f1.png", np.full((48, 48, 3), 120, dtype=np.uint8))

    face_ds = FaceRestorationDataset(face_dir, crop_size=32, is_training=False)
    assert len(face_ds) == 1
    face_item = face_ds[0]
    assert face_item["degraded"].shape == (3, 32, 32)
    assert face_item["reference"].shape == (3, 32, 32)
    assert face_item["sample_id"] == "f1.png"

    col_dir = tmp_path / "color_imgs"
    rgb = np.zeros((48, 48, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    rgb[..., 1] = 100
    rgb[..., 2] = 50
    _write_rgb(col_dir / "c1.png", rgb)

    col_ds = ColorizationDataset(col_dir, crop_size=32, is_training=False)
    assert len(col_ds) == 1
    col_item = col_ds[0]
    assert col_item["grayscale"].shape == (1, 32, 32)
    assert col_item["color"].shape == (3, 32, 32)
    assert col_item["sample_id"] == "c1"


def test_collect_damage_pairs_matches_only_paired_files(tmp_path):
    cleaned = tmp_path / "cleaned"
    synth = tmp_path / "synthetic"

    _write_rgb(cleaned / "artefact" / "images" / "art1.png", np.zeros((16, 16, 3), dtype=np.uint8))
    _write_mask(cleaned / "artefact" / "masks" / "art1.png", np.zeros((16, 16), dtype=np.uint8))
    _write_rgb(cleaned / "artefact" / "images" / "art_unpaired.png", np.zeros((16, 16, 3), dtype=np.uint8))

    _write_rgb(synth / "train" / "damaged" / "syn1.png", np.zeros((16, 16, 3), dtype=np.uint8))
    _write_mask(synth / "train" / "masks" / "syn1.png", np.zeros((16, 16), dtype=np.uint8))
    _write_rgb(synth / "train" / "damaged" / "syn_unpaired.png", np.zeros((16, 16, 3), dtype=np.uint8))

    art_pairs, synth_pairs = collect_damage_pairs(cleaned, synth)
    assert [p[0].name for p in art_pairs] == ["art1.png"]
    assert [p[0].name for p in synth_pairs] == ["syn1.png"]


def test_dataloader_backward_compatibility_reexports():
    assert legacy_dl.DamageDataset is DamageDataset
    assert legacy_dl.SyntheticTripletDataset is SyntheticTripletDataset
    assert legacy_dl.FaceRestorationDataset is FaceRestorationDataset
    assert legacy_dl.ColorizationDataset is ColorizationDataset
    assert legacy_dl.collect_damage_pairs is collect_damage_pairs
