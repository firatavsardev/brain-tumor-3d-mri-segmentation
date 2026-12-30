"""PyTorch 3D MRI Dataset with lazy .npz loading and on-the-fly 3D medical augmentations."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def label_to_brats_regions(lbl: np.ndarray) -> np.ndarray:
    """Convert disjoint label {0,1,2,3} -> 3-channel overlapping regions [WT, TC, ET]."""
    wt = (lbl > 0).astype(np.float32)
    tc = ((lbl == 2) | (lbl == 3)).astype(np.float32)
    et = (lbl == 3).astype(np.float32)
    return np.stack([wt, tc, et], axis=0)


class BrainTumor3DDataset(Dataset):
    """Lazy-loading 3D multi-modal BraTS dataset from preprocessed .npz files."""

    def __init__(self, split: str, augment: bool = False, seed: int = config.SEED) -> None:
        super().__init__()
        assert split in {"train", "val", "test"}
        df = pd.read_csv(config.SPLITS_PATH)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.split = split
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def _augment_3d(self, img: np.ndarray, lbl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply spatially aligned 3D flips/rotations and foreground-masked intensity jitter."""
        # 1. Random 3D axis flips (spatial axes 1, 2, 3 for img; 0, 1, 2 for lbl)
        for ax in (0, 1, 2):
            if self.rng.random() < 0.5:
                img = np.flip(img, axis=ax + 1)
                lbl = np.flip(lbl, axis=ax)

        # 2. Random 90-degree rotation in axial plane if square in-plane
        if img.shape[1] == img.shape[2] and self.rng.random() < 0.30:
            k = int(self.rng.integers(1, 4))
            img = np.rot90(img, k=k, axes=(1, 2))
            lbl = np.rot90(lbl, k=k, axes=(0, 1))

        img = np.ascontiguousarray(img, dtype=np.float32)
        lbl = np.ascontiguousarray(lbl, dtype=np.uint8)
        fg_f = np.any(img != 0.0, axis=0).astype(np.float32)

        if fg_f.any():
            # 3. Per-channel intensity scaling and shift on foreground brain only
            for c in range(img.shape[0]):
                if self.rng.random() < 0.5:
                    scale = float(self.rng.uniform(0.90, 1.10))
                    img[c] *= scale
                if self.rng.random() < 0.5:
                    shift = float(self.rng.uniform(-0.10, 0.10))
                    img[c] += shift * fg_f

            # 4. Random gamma contrast augmentation on foreground
            if self.rng.random() < 0.25:
                gamma = float(self.rng.uniform(0.85, 1.15))
                for c in range(img.shape[0]):
                    ch = img[c]
                    vmin = float(ch.min())
                    vmax = float(ch.max())
                    if vmax - vmin > 1e-5:
                        scaled = np.clip((ch - vmin) / (vmax - vmin), 0.0, 1.0)
                        img[c] = ((scaled ** gamma) * (vmax - vmin) + vmin) * fg_f

            # 5. Mild Gaussian noise on foreground
            if self.rng.random() < 0.25:
                sigma = float(self.rng.uniform(0.02, 0.06))
                noise = self.rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
                img += noise * fg_f[None, ...]

        return img, lbl

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        pid = str(row["patient_id"])
        img_path = config.PREPROCESSED_DIR / f"{pid}_img.npy"
        lbl_path = config.PREPROCESSED_DIR / f"{pid}_lbl.npy"
        img = np.load(img_path).astype(np.float32)  # (4, D, H, W)
        lbl = np.load(lbl_path).astype(np.uint8)    # (D, H, W)
        # Guard against rare hardware bit-flips in DRAM
        if not np.isfinite(img).all():
            img = np.nan_to_num(img, nan=0.0, posinf=5.0, neginf=-5.0)
        img = np.clip(img, -10.0, 10.0)
        lbl = np.where(lbl <= 3, lbl, 0).astype(np.uint8)

        if self.augment:
            img, lbl = self._augment_3d(img, lbl)

        target = label_to_brats_regions(lbl)  # (3, D, H, W)
        return {
            "image": torch.from_numpy(img),
            "target": torch.from_numpy(target),
            "patient_id": pid,
        }
