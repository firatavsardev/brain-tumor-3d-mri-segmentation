"""3D Physical Tumor Size, Morphometry, RANO 2.0 Axial Measurements, Marching Cubes Surface Area,
and Clinical Volumetric Agreement Statistics (ICC(2,1), Bland-Altman, Pearson r, R2).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import stats
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from skimage import measure


def _max_2d_feret_and_perpendicular(mask_2d: np.ndarray, dy: float, dx: float) -> Tuple[float, float]:
    """Compute longest in-plane diameter D1 (mm) and longest perpendicular diameter D2 (mm)
    on a 2D axial tumor slice (RANO 2.0 bidimensional measurement).
    """
    pts_idx = np.argwhere(mask_2d)
    if len(pts_idx) < 2:
        if len(pts_idx) == 1:
            return float(max(dx, dy)), float(min(dx, dy))
        return 0.0, 0.0

    # Physical 2D coordinates in mm
    pts = np.column_stack([pts_idx[:, 0] * dx, pts_idx[:, 1] * dy]).astype(np.float64)

    if len(pts) >= 4:
        try:
            hull = ConvexHull(pts)
            hull_pts = pts[hull.vertices]
        except Exception:
            hull_pts = pts
    else:
        hull_pts = pts

    # Pairwise distances among hull vertices
    n_h = len(hull_pts)
    if n_h < 2:
        return 0.0, 0.0
    diff = hull_pts[:, None, :] - hull_pts[None, :, :]
    dist_mat = np.hypot(diff[..., 0], diff[..., 1])
    i_max, j_max = np.unravel_index(np.argmax(dist_mat), dist_mat.shape)
    d1 = float(dist_mat[i_max, j_max])
    if d1 < 1e-6:
        return 0.0, 0.0

    # Unit vector along D1 and perpendicular unit vector
    u = (hull_pts[j_max] - hull_pts[i_max]) / d1
    v_perp = np.array([-u[1], u[0]], dtype=np.float64)

    # Project all lesion points onto perpendicular axis and take max span along orthogonal slices
    proj_u = pts @ u
    proj_v = pts @ v_perp
    # Bin along u at 1mm resolution to measure maximum orthogonal chord
    u_min = float(proj_u.min())
    bins = np.floor(proj_u - u_min).astype(np.int32)
    d2 = 0.0
    for b in np.unique(bins):
        sub_v = proj_v[bins == b]
        if len(sub_v) >= 1:
            span = float(sub_v.max() - sub_v.min())
            if span > d2:
                d2 = span
    # Ensure at least pixel width if single line
    d2 = max(d2, float(min(dx, dy)))
    return d1, d2


def _max_3d_feret_mm(mask_3d: np.ndarray, spacing: Tuple[float, float, float]) -> float:
    """Compute exact maximum 3D Euclidean Feret diameter (mm) using 3D surface/convex hull."""
    coords = np.argwhere(mask_3d)
    if len(coords) < 2:
        return 0.0
    pts = coords.astype(np.float64) * np.asarray(spacing, dtype=np.float64)[None, :]
    if len(pts) > 50:
        try:
            hull = ConvexHull(pts)
            hull_pts = pts[hull.vertices]
            return float(pdist(hull_pts).max())
        except Exception:
            pass
    # Fallback subsample if coplanar or small
    if len(pts) > 1500:
        step = max(1, len(pts) // 1500)
        pts = pts[::step]
    return float(pdist(pts).max())


def _marching_cubes_area_mm2(mask_3d: np.ndarray, spacing: Tuple[float, float, float]) -> float:
    """Compute 3D surface area (mm^2) via Marching Cubes on padded binary volume."""
    if mask_3d.sum() < 4:
        return 0.0
    coords = np.argwhere(mask_3d)
    mins = np.maximum(0, coords.min(axis=0) - 2)
    maxs = np.minimum(mask_3d.shape, coords.max(axis=0) + 3)
    sub = mask_3d[mins[0] : maxs[0], mins[1] : maxs[1], mins[2] : maxs[2]].astype(np.float32)
    padded = np.pad(sub, pad_width=1, mode="constant", constant_values=0.0)
    try:
        verts, faces, _, _ = measure.marching_cubes(padded, level=0.5, spacing=spacing)
        return float(measure.mesh_surface_area(verts, faces))
    except Exception:
        return 0.0


def compute_region_morphometry(
    mask_3d: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    brain_vol_cm3: Optional[float] = None,
    brain_centroid_vox: Optional[Tuple[float, float, float]] = None,
) -> Dict:
    """Compute complete 3D volumetric and morphometric measurements for one binary tumor mask."""
    bmask = mask_3d.astype(bool)
    n_vox = int(bmask.sum())
    dx, dy, dz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    vox_mm3 = dx * dy * dz

    if n_vox == 0:
        return {
            "voxels": 0,
            "vol_mm3": 0.0,
            "vol_cm3": 0.0,
            "tumor_brain_pct": 0.0,
            "bbox_lx_mm": 0.0,
            "bbox_ly_mm": 0.0,
            "bbox_lz_mm": 0.0,
            "feret_max_3d_mm": 0.0,
            "rano_slice_idx": -1,
            "rano_area_mm2": 0.0,
            "rano_d1_mm": 0.0,
            "rano_d2_mm": 0.0,
            "equiv_diameter_mm": 0.0,
            "surface_area_mm2": 0.0,
            "sphericity": 0.0,
            "svr_per_mm": 0.0,
            "centroid_x": 0.0,
            "centroid_y": 0.0,
            "centroid_z": 0.0,
            "localization_tr": "Yok",
        }

    vol_mm3 = float(n_vox * vox_mm3)
    vol_cm3 = vol_mm3 / 1000.0
    tumor_brain_pct = (vol_cm3 / brain_vol_cm3 * 100.0) if (brain_vol_cm3 and brain_vol_cm3 > 0) else 0.0

    coords = np.argwhere(bmask)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    lx_mm = float((maxs[0] - mins[0] + 1) * dx)
    ly_mm = float((maxs[1] - mins[1] + 1) * dy)
    lz_mm = float((maxs[2] - mins[2] + 1) * dz)

    feret_3d = _max_3d_feret_mm(bmask, spacing)
    equiv_d = float(((6.0 * vol_mm3) / math.pi) ** (1.0 / 3.0))

    # Max axial slice RANO 2.0 measurement (axial axis = 2)
    slice_counts = bmask.sum(axis=(0, 1))
    rano_z = int(np.argmax(slice_counts))
    rano_area = float(slice_counts[rano_z] * dx * dy)
    d1_mm, d2_mm = _max_2d_feret_and_perpendicular(bmask[:, :, rano_z], dy=dy, dx=dx)

    surf_area = _marching_cubes_area_mm2(bmask, spacing)
    if surf_area > 1e-6:
        sphericity = float(min(1.0, (math.pi ** (1.0 / 3.0) * (6.0 * vol_mm3) ** (2.0 / 3.0)) / surf_area))
        svr = float(surf_area / vol_mm3)
    else:
        sphericity = 0.0
        svr = 0.0

    c_vox = coords.mean(axis=0)
    loc_tr = "Merkez"
    if brain_centroid_vox is not None:
        # In BraTS RAS/LPS canonical axial arrays: axis0=Left/Right, axis1=Post/Ant, axis2=Inf/Sup
        lr = "Sol Hemisfer" if c_vox[0] > brain_centroid_vox[0] else "Sağ Hemisfer"
        ap = "Anterior" if c_vox[1] > brain_centroid_vox[1] else "Posterior"
        si = "Süperior" if c_vox[2] > brain_centroid_vox[2] else "İnferior"
        loc_tr = f"{lr} / {ap} / {si}"

    return {
        "voxels": n_vox,
        "vol_mm3": round(vol_mm3, 2),
        "vol_cm3": round(vol_cm3, 4),
        "tumor_brain_pct": round(tumor_brain_pct, 3),
        "bbox_lx_mm": round(lx_mm, 2),
        "bbox_ly_mm": round(ly_mm, 2),
        "bbox_lz_mm": round(lz_mm, 2),
        "feret_max_3d_mm": round(feret_3d, 2),
        "rano_slice_idx": rano_z,
        "rano_area_mm2": round(rano_area, 2),
        "rano_d1_mm": round(d1_mm, 2),
        "rano_d2_mm": round(d2_mm, 2),
        "equiv_diameter_mm": round(equiv_d, 2),
        "surface_area_mm2": round(surf_area, 2),
        "sphericity": round(sphericity, 4),
        "svr_per_mm": round(svr, 4),
        "centroid_x": round(float(c_vox[0]), 2),
        "centroid_y": round(float(c_vox[1]), 2),
        "centroid_z": round(float(c_vox[2]), 2),
        "localization_tr": loc_tr,
    }


def analyze_full_tumor_case(
    lbl_3d: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    brain_mask: Optional[np.ndarray] = None,
) -> Dict[str, Dict]:
    """Compute morphometry across WT, TC, ET, Edema, NCR_NET for one native-space label volume."""
    dx, dy, dz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    vox_cm3 = (dx * dy * dz) / 1000.0
    brain_vol_cm3 = None
    brain_centroid = None
    if brain_mask is not None and brain_mask.any():
        brain_vol_cm3 = float(brain_mask.sum() * vox_cm3)
        bc = np.argwhere(brain_mask).mean(axis=0)
        brain_centroid = (float(bc[0]), float(bc[1]), float(bc[2]))

    regions = {
        "WT": lbl_3d > 0,
        "TC": (lbl_3d == 2) | (lbl_3d == 3),
        "ET": lbl_3d == 3,
        "Edema": lbl_3d == 1,
        "NCR_NET": lbl_3d == 2,
    }
    res: Dict[str, Dict] = {"brain_vol_cm3": round(brain_vol_cm3, 2) if brain_vol_cm3 else 0.0}
    for name, mask in regions.items():
        res[name] = compute_region_morphometry(
            mask,
            spacing=spacing,
            brain_vol_cm3=brain_vol_cm3,
            brain_centroid_vox=brain_centroid,
        )
    return res


def compute_icc_2_1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Two-way random-effects, single-measure, absolute-agreement ICC(2,1) (Shrout & Fleiss)."""
    n = len(y_true)
    if n < 3:
        return float("nan")
    Y = np.column_stack([y_true, y_pred]).astype(np.float64)
    k = 2
    grand_mean = Y.mean()
    row_means = Y.mean(axis=1)
    col_means = Y.mean(axis=0)

    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_total = np.sum((Y - grand_mean) ** 2)
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)

    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))

    denom = ms_r + (k - 1) * ms_e + (k * (ms_c - ms_e)) / n
    if abs(denom) < 1e-12:
        return 1.0
    return float((ms_r - ms_e) / denom)


def compute_volumetric_agreement(gt_vols: np.ndarray, pred_vols: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, MAPE, Bland-Altman Bias/LoA, Pearson r, R^2, and ICC(2,1)."""
    gt = np.asarray(gt_vols, dtype=np.float64)
    pr = np.asarray(pred_vols, dtype=np.float64)
    diff = pr - gt
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    nonzero = gt > 0.1
    mape = float(np.mean(np.abs(diff[nonzero]) / gt[nonzero]) * 100.0) if nonzero.any() else 0.0

    bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    loa_low = bias - 1.96 * sd_diff
    loa_high = bias + 1.96 * sd_diff

    if np.std(gt) > 1e-9 and np.std(pr) > 1e-9:
        r, p_val = stats.pearsonr(gt, pr)
        ss_res = np.sum((gt - pr) ** 2)
        ss_tot = np.sum((gt - np.mean(gt)) ** 2)
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    else:
        r, p_val, r2 = 0.0, 1.0, 0.0

    icc = compute_icc_2_1(gt, pr)
    return {
        "n": int(len(gt)),
        "gt_mean_cm3": round(float(gt.mean()), 3),
        "pred_mean_cm3": round(float(pr.mean()), 3),
        "mae_cm3": round(mae, 3),
        "rmse_cm3": round(rmse, 3),
        "mape_pct": round(mape, 2),
        "bias_cm3": round(bias, 3),
        "sd_diff_cm3": round(sd_diff, 3),
        "loa_low_cm3": round(loa_low, 3),
        "loa_high_cm3": round(loa_high, 3),
        "pearson_r": round(float(r), 4),
        "pearson_p": float(p_val),
        "r2": round(r2, 4),
        "icc_2_1": round(icc, 4),
    }
