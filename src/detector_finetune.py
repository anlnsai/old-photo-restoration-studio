"""OpenPhoto-adapted damage detector (notebook 03).

Starts from the U-Net trained in notebook 02 (``models/damage_detection_unet.pt``, unchanged) and
fine-tunes a copy on OpenPhoto Restore, using the reference masks from ``src/reference_masks.py``
as labels. The adapted weights are saved under their own name,
``models/damage_detection_unet_openphoto.pt``, and are loaded with the standard
``DamageDetector`` class.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from src.damage_detection import DamageDetectionUNet, predict_damage_mask_tiled
from src.reference_masks import mask_scores


class MaskCrops(torch.utils.data.Dataset):
    """Random square crops of damaged photos with their masks; horizontal and vertical flips."""

    def __init__(self, images: np.ndarray, masks: np.ndarray, size: int = 256, crops_per_epoch: int = 8000):
        self.images, self.masks, self.size, self.n = images, masks, size, crops_per_epoch

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, _):
        i = np.random.randint(len(self.images))
        h, w = self.masks[i].shape
        y, x = np.random.randint(0, h - self.size + 1), np.random.randint(0, w - self.size + 1)
        im = self.images[i][y:y + self.size, x:x + self.size].astype(np.float32) / 255.0
        m = self.masks[i][y:y + self.size, x:x + self.size].astype(np.float32)
        if np.random.rand() < 0.5:
            im, m = im[:, ::-1], m[:, ::-1]
        if np.random.rand() < 0.5:
            im, m = im[::-1], m[::-1]
        return torch.from_numpy(im.copy()).permute(2, 0, 1), torch.from_numpy(m.copy())[None]


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    union = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (union + eps)).mean()


def predict_masks(model: torch.nn.Module, images, device, threshold: float = 0.5) -> np.ndarray:
    """Binary masks for a stack of RGB uint8 photos (same post-processing as DamageDetector)."""
    return np.stack([predict_damage_mask_tiled(model, im, device, tile_size=512, overlap=64, threshold=threshold,
                                               dilate_radius=1)[0] for im in images]).astype(np.uint8)


def finetune_detector(base_checkpoint: Path, train_images, train_masks, val_images, val_masks, device,
                      epochs: int = 12, batch_size: int = 16, lr: float = 1e-3, seed: int = 0,
                      log: Optional[Callable[[str], None]] = print):
    """Fine-tunes the notebook-02 U-Net on (image, mask) pairs; keeps the epoch with the best validation IoU.

    Loss: weighted binary cross-entropy (damage pixels are rare) plus Dice loss.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DamageDetectionUNet().to(device)
    model.load_state_dict(torch.load(base_checkpoint, map_location=device, weights_only=True))
    pos = float(train_masks.mean())
    pos_weight = torch.tensor([min(10.0, (1 - pos) / max(pos, 1e-6))], device=device)
    loader = torch.utils.data.DataLoader(MaskCrops(train_images, train_masks), batch_size=batch_size, shuffle=True,
                                         num_workers=4, drop_last=True, generator=torch.Generator().manual_seed(seed),
                                         worker_init_fn=lambda w: np.random.seed(seed * 100 + w))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader))
    best, history, t0 = (-1.0, None, 0), [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + dice_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        recall, precision, iou = mask_scores(predict_masks(model, val_images, device), val_masks)
        history.append({"epoch": ep, "loss": total / len(loader), "recall": recall, "precision": precision, "iou": iou})
        if log:
            log(f"Epoch {ep:2d}: loss {total / len(loader):.3f} | validation recall {recall:.3f} "
                f"precision {precision:.3f} IoU {iou:.3f} | {time.time() - t0:.0f} s")
        if iou > best[0]:
            best = (iou, copy.deepcopy(model.state_dict()), ep)
    model.load_state_dict(best[1])
    return model.eval(), {"best_val_iou": best[0], "best_epoch": best[2], "history": history}


__all__ = ["MaskCrops", "dice_loss", "predict_masks", "finetune_detector"]


# --------------------------------------------------------------------------- real damage (notebook 03, section 16.12)
class MixedCrops(torch.utils.data.Dataset):
    """Random crops from several sources of (image, mask) pairs, each drawn with its own probability.

    Images may have different sizes. Each crop is taken at a random scale (``scales``: the crop covers ``size / s``
    pixels and is resized to ``size``), so the detector sees damage at several sizes; flips as in ``MaskCrops``.
    """

    def __init__(self, sources, weights, size: int = 256, crops_per_epoch: int = 8000, scales=(0.5, 1.0)):
        self.sources = [(list(im), list(m)) for im, m in sources]
        self.p = np.asarray(weights, float) / np.sum(weights)
        self.size, self.n, self.scales = size, crops_per_epoch, scales

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, _):
        import cv2

        images, masks = self.sources[np.random.choice(len(self.sources), p=self.p)]
        i = np.random.randint(len(images))
        img, msk = images[i], masks[i]
        h, w = msk.shape
        s = np.random.uniform(*self.scales)
        c = int(min(h, w, round(self.size / s)))
        y, x = np.random.randint(0, h - c + 1), np.random.randint(0, w - c + 1)
        im = img[y:y + c, x:x + c]
        m = msk[y:y + c, x:x + c]
        if c != self.size:
            im = cv2.resize(im, (self.size, self.size), interpolation=cv2.INTER_AREA)
            m = cv2.resize(m.astype(np.uint8), (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        im = im.astype(np.float32) / 255.0
        m = m.astype(np.float32)
        if np.random.rand() < 0.5:
            im, m = im[:, ::-1], m[:, ::-1]
        if np.random.rand() < 0.5:
            im, m = im[::-1], m[::-1]
        return torch.from_numpy(im.copy()).permute(2, 0, 1), torch.from_numpy(m.copy())[None]


def pooled_scores(model: torch.nn.Module, images, masks, device, threshold: float = 0.5, ignore=None):
    """Pooled (recall, precision, IoU) over photos of any size; ``ignore`` masks (True = not scored) are optional."""
    tp = n_ref = n_pred = n_union = 0
    for k, (im, ref) in enumerate(zip(images, masks)):
        pred = predict_damage_mask_tiled(model, im, device, tile_size=512, overlap=64, threshold=threshold,
                                         dilate_radius=1)[0].astype(bool)
        ref = ref.astype(bool)
        if ignore is not None:
            keep = ~ignore[k]
            pred, ref = pred & keep, ref & keep
        tp += int((pred & ref).sum()); n_ref += int(ref.sum()); n_pred += int(pred.sum()); n_union += int((pred | ref).sum())
    return tp / max(n_ref, 1), tp / max(n_pred, 1), tp / max(n_union, 1)


def finetune_detector_mixed(base_checkpoint: Path, train_sources, weights, val_sets: dict, device, epochs: int = 12,
                            batch_size: int = 16, lr: float = 5e-4, seed: int = 0, crops_per_epoch: int = 8000,
                            max_pos_weight: float = 10.0, save_dir: Optional[Path] = None,
                            log: Optional[Callable[[str], None]] = print):
    """Fine-tune the detector on several sources at once (e.g. OpenPhoto with reference masks and ARTeFACT with
    hand-drawn masks); keeps the epoch with the best mean validation IoU over ``val_sets``.

    ``train_sources``: list of (images, masks); ``weights``: how often each source is sampled.
    ``val_sets``: name -> (images, masks, ignore or None). Loss as in :func:`finetune_detector`, with the weight of
    damage pixels capped at ``max_pos_weight``. ``save_dir``: also save every epoch's weights there (``epoch_XX.pt``),
    so an epoch can be chosen afterwards on more than the IoU at threshold 0.5.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DamageDetectionUNet().to(device)
    model.load_state_dict(torch.load(base_checkpoint, map_location=device, weights_only=True))
    pos = float(np.mean([np.mean([m.mean() for m in ms]) for _, ms in train_sources]))
    pos_weight = torch.tensor([min(max_pos_weight, (1 - pos) / max(pos, 1e-6))], device=device)
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    loader = torch.utils.data.DataLoader(MixedCrops(train_sources, weights, crops_per_epoch=crops_per_epoch),
                                         batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True,
                                         generator=torch.Generator().manual_seed(seed),
                                         worker_init_fn=lambda w: np.random.seed(seed * 100 + w))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader))
    best, history, t0 = (-1.0, None, 0), [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + dice_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        row = {"epoch": ep, "loss": total / len(loader)}
        for name, (ims, ms, ign) in val_sets.items():
            r, p, iou = pooled_scores(model, ims, ms, device, ignore=ign)
            row.update({f"{name}_recall": r, f"{name}_precision": p, f"{name}_iou": iou})
        score = float(np.mean([row[f"{n}_iou"] for n in val_sets]))
        history.append(row)
        if log:
            log(f"Epoch {ep:2d}: loss {row['loss']:.3f} | " + " | ".join(
                f"{n} R {row[f'{n}_recall']:.3f} P {row[f'{n}_precision']:.3f} IoU {row[f'{n}_iou']:.3f}" for n in val_sets)
                + f" | {time.time() - t0:.0f} s")
        if save_dir is not None:
            torch.save(model.state_dict(), Path(save_dir) / f"epoch_{ep:02d}.pt")
        if score > best[0]:
            best = (score, copy.deepcopy(model.state_dict()), ep)
    model.load_state_dict(best[1])
    return model.eval(), {"best_mean_val_iou": best[0], "best_epoch": best[2], "history": history}


__all__ += ["MixedCrops", "pooled_scores", "finetune_detector_mixed"]
