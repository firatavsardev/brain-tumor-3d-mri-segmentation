"""Preprocess 150 3D multi-modal BraTS NIfTI volumes into cropped, brain-masked Z-score normalized,
resampled .npz files, and create a stratified patient-level Train/Val/Test split (105/20/25).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def make_stratified_splits(manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Create reproducible stratified 105 / 20 / 25 split based on WT volume tertiles + ET presence."""
    df = manifest_df.copy()
    df["wt_tertile"] = pd.qcut(df["wt_vol_cm3"], q=3, labels=["Small", "Medium", "Large"])
    df["strata"] = df["wt_tertile"].astype(str) + "_ET" + df["has_et"].astype(str)

    # Collapse any rare stratum (< 3 samples) so train_test_split never fails
    vc = df["strata"].value_counts()
    rare = vc[vc < 3].index
    if len(rare) > 0:
        df.loc[df["strata"].isin(rare), "strata"] = df.loc[df["strata"].isin(rare), "wt_tertile"].astype(str)

    n_total = len(df)
    n_test = config.SPLIT_COUNTS["test"]
    n_val = config.SPLIT_COUNTS["val"]
    n_train = n_total - n_test - n_val

    train_val_idx, test_idx = train_test_split(
        df.index,
        test_size=n_test,
        random_state=config.SEED,
        stratify=df["strata"],
    )
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=n_val,
        random_state=config.SEED,
        stratify=df.loc[train_val_idx, "strata"],
    )

    df["split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"

    assert (df["split"] == "train").sum() == n_train
    assert (df["split"] == "val").sum() == n_val
    assert (df["split"] == "test").sum() == n_test
    assert len(set(df[df["split"] == "train"]["patient_id"]) & set(df[df["split"] == "test"]["patient_id"])) == 0
    return df


def compute_brain_bbox(brain_mask: np.ndarray, margin: int = config.FOREGROUND_MARGIN) -> Tuple[int, int, int, int, int, int]:
    """Compute tight 3D bounding box [x0, x1, y0, y1, z0, z1] around non-zero brain tissue."""
    coords = np.argwhere(brain_mask)
    if len(coords) == 0:
        sx, sy, sz = brain_mask.shape
        return 0, sx, 0, sy, 0, sz
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    sx, sy, sz = brain_mask.shape
    x0 = max(0, int(mins[0]) - margin)
    y0 = max(0, int(mins[1]) - margin)
    z0 = max(0, int(mins[2]) - margin)
    x1 = min(sx, int(maxs[0]) + margin)
    y1 = min(sy, int(maxs[1]) + margin)
    z1 = min(sz, int(maxs[2]) + margin)
    return x0, x1, y0, y1, z0, z1


def normalize_brain_modalities(img_crop: np.ndarray, brain_mask_crop: np.ndarray) -> np.ndarray:
    """Per-modality [0.5, 99.5] percentile clip + Z-score normalization on brain voxels only."""
    out = np.zeros((4, *img_crop.shape[:3]), dtype=np.float32)
    for c in range(4):
        ch = img_crop[..., c].astype(np.float32)
        fg = ch[brain_mask_crop]
        if fg.size > 0:
            lo, hi = np.percentile(fg, config.CLIP_PERCENTILES)
            if hi > lo:
                ch_clipped = np.clip(ch, lo, hi)
            else:
                ch_clipped = ch
            fg_clipped = ch_clipped[brain_mask_crop]
            mu = float(fg_clipped.mean())
            sd = float(fg_clipped.std())
            norm = (ch_clipped - mu) / (sd + 1e-8)
            norm[~brain_mask_crop] = 0.0
            out[c] = norm
    return out


def preprocess_volume(
    img_data: np.ndarray,
    zooms: Tuple[float, float, float],
    target_shape: Tuple[int, int, int],
    lbl_data: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Crop foreground brain, normalize per modality, and resample to target_shape."""
    orig_shape = np.array(img_data.shape[:3], dtype=np.int32)
    brain_mask = np.any(img_data > 0, axis=-1)
    x0, x1, y0, y1, z0, z1 = compute_brain_bbox(brain_mask, margin=config.FOREGROUND_MARGIN)
    bbox = np.array([x0, x1, y0, y1, z0, z1], dtype=np.int32)

    img_crop = img_data[x0:x1, y0:y1, z0:z1, :]
    brain_mask_crop = brain_mask[x0:x1, y0:y1, z0:z1]
    img_norm = normalize_brain_modalities(img_crop, brain_mask_crop)  # (4, Xc, Yc, Zc)

    img_t = torch.from_numpy(img_norm).unsqueeze(0)  # (1, 4, Xc, Yc, Zc)
    img_res = F.interpolate(img_t, size=target_shape, mode="trilinear", align_corners=False)
    img_np = img_res.squeeze(0).numpy().astype(np.float16)

    result: Dict[str, np.ndarray] = {
        "image": img_np,
        "bbox": bbox,
        "orig_shape": orig_shape,
        "zooms": np.array(zooms, dtype=np.float32),
    }

    if lbl_data is not None:
        lbl_crop = lbl_data[x0:x1, y0:y1, z0:z1]
        lbl_t = torch.from_numpy(lbl_crop.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        lbl_res = F.interpolate(lbl_t, size=target_shape, mode="nearest")
        result["label"] = lbl_res.squeeze(0).squeeze(0).numpy().astype(np.uint8)

    return result


def compute_eda_summary(splits_df: pd.DataFrame) -> Dict:
    """Compute detailed clinical volume statistics overall and per split."""
    summary: Dict = {
        "n_total": int(len(splits_df)),
        "target_shape": list(config.TARGET_SHAPE),
        "splits": {},
        "overall": {},
    }
    cols = ["wt_vol_cm3", "tc_vol_cm3", "et_vol_cm3", "ed_vol_cm3", "ncr_vol_cm3"]
    for scope_name, sub in [("overall", splits_df)] + [
        (sp, splits_df[splits_df["split"] == sp]) for sp in ["train", "val", "test"]
    ]:
        block = {"n_patients": int(len(sub)), "n_has_et": int(sub["has_et"].sum())}
        for c in cols:
            vals = sub[c].values
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            block[c] = {
                "mean": round(float(vals.mean()), 3),
                "std": round(float(vals.std(ddof=1)), 3),
                "median": round(float(q50), 3),
                "iqr": round(float(q75 - q25), 3),
                "q25": round(float(q25), 3),
                "q75": round(float(q75), 3),
                "min": round(float(vals.min()), 3),
                "max": round(float(vals.max()), 3),
            }
        if scope_name == "overall":
            summary["overall"] = block
        else:
            summary["splits"][scope_name] = block
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", type=int, nargs=3, default=list(config.TARGET_SHAPE))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    target_shape = tuple(args.shape)

    config.PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_csv(config.MANIFEST_PATH)
    splits_df = make_stratified_splits(manifest_df)
    splits_df.to_csv(config.SPLITS_PATH, index=False)
    print(f"Saved stratified splits -> {config.SPLITS_PATH}")
    print(splits_df.groupby("split")[["wt_vol_cm3", "tc_vol_cm3", "et_vol_cm3", "has_et"]].agg(["count", "mean", "median"]))

    t0 = time.time()
    total_bytes = 0
    meta_path = config.PREPROCESSED_DIR / "preprocessed_meta.json"
    meta: Dict[str, Dict] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    for idx, row in splits_df.iterrows():
        pid = str(row["patient_id"])
        img_npy = config.PREPROCESSED_DIR / f"{pid}_img.npy"
        lbl_npy = config.PREPROCESSED_DIR / f"{pid}_lbl.npy"
        if img_npy.exists() and lbl_npy.exists() and pid in meta and not args.overwrite:
            try:
                arr = np.load(img_npy, mmap_mode="r")
                if tuple(arr.shape[1:]) == target_shape:
                    total_bytes += img_npy.stat().st_size + lbl_npy.stat().st_size
                    continue
            except Exception:
                pass

        img_nii = nib.load(str(config.ROOT_DIR / row["image_path"]))
        lbl_nii = nib.load(str(config.ROOT_DIR / row["label_path"]))
        img_data = np.asarray(img_nii.dataobj, dtype=np.float32)
        lbl_data = np.asarray(lbl_nii.dataobj, dtype=np.uint8)
        zooms = tuple(float(z) for z in lbl_nii.header.get_zooms()[:3])

        res = preprocess_volume(img_data, zooms=zooms, target_shape=target_shape, lbl_data=lbl_data)
        if not np.isfinite(res["image"]).all():
            raise ValueError(f"Non-finite values detected in preprocessed {pid}")

        np.save(img_npy, res["image"])
        np.save(lbl_npy, res["label"])
        meta[pid] = {
            "bbox": res["bbox"].tolist(),
            "orig_shape": res["orig_shape"].tolist(),
            "zooms": res["zooms"].tolist(),
        }
        total_bytes += img_npy.stat().st_size + lbl_npy.stat().st_size

        if (idx + 1) % 25 == 0 or (idx + 1) == len(splits_df):
            print(f"  Preprocessed {idx + 1}/{len(splits_df)} ({time.time() - t0:.1f}s) | Disk: {total_bytes / (1024**2):.1f} MB")

    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    eda = compute_eda_summary(splits_df)
    eda["target_shape"] = list(target_shape)
    eda["preprocessed_total_mb"] = round(total_bytes / (1024**2), 2)
    eda_path = config.METRICS_DIR / "dataset_eda_summary.json"
    eda_path.write_text(json.dumps(eda, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved EDA summary -> {eda_path}")


if __name__ == "__main__":
    main()
