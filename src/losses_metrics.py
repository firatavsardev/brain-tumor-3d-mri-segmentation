"""Composite multi-region loss functions, hierarchical label conversion, 3D post-processing,
and physical-space evaluation metrics (Dice, IoU, Sensitivity, Specificity, Precision, HD95).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage


class RegionDiceFocalLoss(nn.Module):
    """0.60 * Soft Dice Loss + 0.25 * BCEWithLogits + 0.15 * Binary Focal Loss over [WT, TC, ET]."""

    def __init__(self, gamma: float = 2.0, smooth: float = 1.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()

        # Soft Dice per sample and region channel
        probs = torch.sigmoid(logits_f)
        dims = (2, 3, 4)
        inter = (probs * targets_f).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets_f.sum(dim=dims)
        dice_score = (2.0 * inter + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice_score.mean()

        # Binary Cross-Entropy + Focal Loss with logits
        bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        bce_loss = bce.mean()
        p_t = torch.exp(-bce)
        focal_loss = (((1.0 - p_t) ** self.gamma) * bce).mean()

        return 0.60 * dice_loss + 0.25 * bce_loss + 0.15 * focal_loss


def compute_batch_region_dice(logits: torch.Tensor, targets: torch.Tensor, thresh: float = 0.5) -> np.ndarray:
    """Quick batch region Dice [WT, TC, ET] for validation logging."""
    with torch.no_grad():
        preds = (torch.sigmoid(logits.float()) >= thresh).float()
        targs = (targets.float() >= 0.5).float()
        dims = (2, 3, 4)
        inter = (preds * targs).sum(dim=dims)
        denom = preds.sum(dim=dims) + targs.sum(dim=dims)
        # Empty-empty gives 1.0
        dice = torch.where(denom > 0, (2.0 * inter) / (denom + 1e-8), torch.ones_like(denom))
        return dice.mean(dim=0).cpu().numpy()


def regions_to_disjoint_labels(
    probs: np.ndarray,
    thresholds: Tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> np.ndarray:
    """Convert 3-channel probability map [WT, TC, ET] into hierarchically consistent
    disjoint 4-class mask {0: Bg, 1: Edema, 2: NCR/NET, 3: ET} enforcing ET <= TC <= WT.
    """
    wt = probs[0] >= thresholds[0]
    tc = (probs[1] >= thresholds[1]) & wt
    et = (probs[2] >= thresholds[2]) & tc
    out = np.zeros(wt.shape, dtype=np.uint8)
    out[wt] = 1
    out[tc] = 2
    out[et] = 3
    return out


def postprocess_3d_mask(
    lbl: np.ndarray,
    zooms: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_wt_mm3: float = 200.0,
    min_et_mm3: float = 20.0,
) -> np.ndarray:
    """Remove isolated tiny false-positive 3D connected components while keeping main tumor."""
    out = lbl.copy()
    voxel_mm3 = float(zooms[0] * zooms[1] * zooms[2])

    wt_mask = out > 0
    if wt_mask.any():
        comp, n_comp = ndimage.label(wt_mask)
        if n_comp > 1:
            counts = np.bincount(comp.ravel())[1:]
            vols_mm3 = counts * voxel_mm3
            max_vol = float(vols_mm3.max())
            # Keep components >= min_wt_mm3 and >= 2% of largest (always keep largest if >= 20mm3)
            keep_ids = {
                cid + 1
                for cid, v in enumerate(vols_mm3)
                if v >= min_wt_mm3 and v >= 0.02 * max_vol
            }
            if not keep_ids and max_vol >= 20.0:
                keep_ids.add(int(np.argmax(vols_mm3)) + 1)
            keep_mask = np.isin(comp, list(keep_ids))
            out[~keep_mask] = 0

    et_mask = out == 3
    if et_mask.any():
        comp_et, n_et = ndimage.label(et_mask)
        counts_et = np.bincount(comp_et.ravel())[1:]
        vols_et = counts_et * voxel_mm3
        drop_ids = [cid + 1 for cid, v in enumerate(vols_et) if v < min_et_mm3]
        if drop_ids:
            out[np.isin(comp_et, drop_ids)] = 2

    return out


def compute_hd95_mm(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """Compute symmetric 95th percentile Hausdorff Distance (mm) via 3D EDT surface distances."""
    pred_b = pred_mask.astype(bool)
    gt_b = gt_mask.astype(bool)
    p_any = bool(pred_b.any())
    g_any = bool(gt_b.any())

    if not p_any and not g_any:
        return 0.0
    if p_any != g_any:
        return float("nan")

    # Crop tightly around union bounding box for fast exact distance transform
    union = pred_b | gt_b
    coords = np.argwhere(union)
    mins = np.maximum(0, coords.min(axis=0) - 2)
    maxs = np.minimum(union.shape, coords.max(axis=0) + 3)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(mins, maxs))

    p_sub = pred_b[sl]
    g_sub = gt_b[sl]
    struct = ndimage.generate_binary_structure(3, 1)
    p_surf = p_sub ^ ndimage.binary_erosion(p_sub, structure=struct, border_value=0)
    g_surf = g_sub ^ ndimage.binary_erosion(g_sub, structure=struct, border_value=0)

    if not p_surf.any():
        p_surf = p_sub
    if not g_surf.any():
        g_surf = g_sub

    dt_g = ndimage.distance_transform_edt(~g_surf, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~p_surf, sampling=spacing)

    d_p2g = dt_g[p_surf]
    d_g2p = dt_p[g_surf]
    all_dists = np.concatenate([d_p2g, d_g2p])
    return float(np.percentile(all_dists, 95))


def _region_masks(lbl: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "WT": lbl > 0,
        "TC": (lbl == 2) | (lbl == 3),
        "ET": lbl == 3,
    }


def compute_segmentation_metrics(
    pred_lbl: np.ndarray,
    gt_lbl: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Dict[str, float]:
    """Compute comprehensive clinical segmentation metrics for WT, TC, ET in native space."""
    pred_regs = _region_masks(pred_lbl)
    gt_regs = _region_masks(gt_lbl)
    out: Dict[str, float] = {}

    dices, ious, hd95s = [], [], []
    for reg in ("WT", "TC", "ET"):
        p = pred_regs[reg]
        g = gt_regs[reg]
        tp = float(np.logical_and(p, g).sum())
        fp = float(np.logical_and(p, ~g).sum())
        fn = float(np.logical_and(~p, g).sum())
        tn = float(np.logical_and(~p, ~g).sum())

        if tp == 0 and fp == 0 and fn == 0:
            dice = 1.0
            iou = 1.0
            sens = 1.0
            prec = 1.0
        else:
            dice = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
            iou = tp / (tp + fp + fn + 1e-8)
            sens = tp / (tp + fn + 1e-8) if (tp + fn) > 0 else 0.0
            prec = tp / (tp + fp + 1e-8) if (tp + fp) > 0 else 0.0

        spec = tn / (tn + fp + 1e-8)
        hd95 = compute_hd95_mm(p, g, spacing=spacing)

        prefix = reg.lower()
        out[f"{prefix}_dice"] = float(dice)
        out[f"{prefix}_iou"] = float(iou)
        out[f"{prefix}_sensitivity"] = float(sens)
        out[f"{prefix}_specificity"] = float(spec)
        out[f"{prefix}_precision"] = float(prec)
        out[f"{prefix}_hd95_mm"] = float(hd95)

        dices.append(dice)
        ious.append(iou)
        if not np.isnan(hd95):
            hd95s.append(hd95)

    out["mean_dice"] = float(np.mean(dices))
    out["mean_iou"] = float(np.mean(ious))
    out["mean_hd95_mm"] = float(np.mean(hd95s)) if hd95s else float("nan")
    return out
