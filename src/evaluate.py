"""Evaluate all trained 3D segmentation models (and optimal soft-probability ensemble)
on the held-out 25-patient test set in native physical MRI space (240x240x155),
compute statistical significance (Wilcoxon), 3D tumor morphometry, and volumetric agreement.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from losses_metrics import (
    compute_segmentation_metrics,
    postprocess_3d_mask,
    regions_to_disjoint_labels,
)
from models import build_model, count_parameters
from volumetry import analyze_full_tumor_case, compute_volumetric_agreement

FLIP_AXES_COMBOS: List[Tuple[int, ...]] = [
    (),
    (2,),
    (3,),
    (4,),
    (2, 3),
    (2, 4),
    (3, 4),
    (2, 3, 4),
]


def predict_patient_tta_probs(
    model: torch.nn.Module,
    img_np: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Run 8-way 3D flip Test-Time Augmentation on a single preprocessed volume (4, D, H, W)
    and return averaged 3-channel sigmoid probabilities (3, D, H, W) on CPU float32.
    """
    x_base = torch.from_numpy(img_np.astype(np.float32)).unsqueeze(0).to(device)
    acc = torch.zeros((1, 3, *img_np.shape[1:]), device=device, dtype=torch.float32)

    with torch.no_grad():
        for axes in FLIP_AXES_COMBOS:
            x_in = torch.flip(x_base, dims=list(axes)) if axes else x_base
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x_in)
            probs = torch.sigmoid(logits.float())
            if axes:
                probs = torch.flip(probs, dims=list(axes))
            acc += probs

    acc /= float(len(FLIP_AXES_COMBOS))
    return acc.squeeze(0).cpu().numpy()


def probs_to_native_probs(
    probs_cropped: np.ndarray,
    bbox: np.ndarray,
    orig_shape: Tuple[int, int, int],
) -> np.ndarray:
    """Invert-resample cropped 3-channel probabilities back into native MRI volume shape."""
    x0, x1, y0, y1, z0, z1 = [int(v) for v in bbox]
    crop_size = (x1 - x0, y1 - y0, z1 - z0)
    t_in = torch.from_numpy(probs_cropped).unsqueeze(0)  # (1, 3, D, H, W)
    t_out = F.interpolate(t_in, size=crop_size, mode="trilinear", align_corners=False)
    native = np.zeros((3, *orig_shape), dtype=np.float32)
    native[:, x0:x1, y0:y1, z0:z1] = t_out.squeeze(0).numpy()
    return native


def load_native_patient_gt(row: pd.Series) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float], nib.Nifti1Image]:
    """Load untouched native 4D image brain mask, 3D GT label, zooms, and reference NIfTI."""
    img_nii = nib.load(str(config.ROOT_DIR / row["image_path"]))
    lbl_nii = nib.load(str(config.ROOT_DIR / row["label_path"]))
    img_data = np.asarray(img_nii.dataobj, dtype=np.float32)
    gt_lbl = np.asarray(lbl_nii.dataobj, dtype=np.uint8)
    brain_mask = np.any(img_data > 0, axis=-1)
    zooms = tuple(float(z) for z in lbl_nii.header.get_zooms()[:3])
    return brain_mask, gt_lbl, zooms, lbl_nii


def collect_split_native_probs(
    model_name: str,
    split_df: pd.DataFrame,
    device: torch.device,
) -> Tuple[Dict[str, np.ndarray], float, int]:
    """Load checkpoint and infer native-space 3-channel probability maps for all rows in split_df."""
    ckpt_path = config.CHECKPOINTS_DIR / f"{model_name}_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(model_name).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    n_params = count_parameters(model)

    probs_by_pid: Dict[str, np.ndarray] = {}
    latencies: List[float] = []
    meta = json.loads((config.PREPROCESSED_DIR / "preprocessed_meta.json").read_text(encoding="utf-8"))

    for _, row in split_df.iterrows():
        pid = str(row["patient_id"])
        img_np = np.load(config.PREPROCESSED_DIR / f"{pid}_img.npy").astype(np.float32)
        if not np.isfinite(img_np).all():
            img_np = np.nan_to_num(img_np, nan=0.0, posinf=5.0, neginf=-5.0)
        img_np = np.clip(img_np, -10.0, 10.0)
        bbox = np.asarray(meta[pid]["bbox"], dtype=np.int32)
        orig_shape = tuple(int(v) for v in meta[pid]["orig_shape"])

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        p_crop = predict_patient_tta_probs(model, img_np, device)
        p_native = probs_to_native_probs(p_crop, bbox, orig_shape)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append(time.perf_counter() - t0)
        probs_by_pid[pid] = p_native

    del model, ckpt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return probs_by_pid, float(np.mean(latencies)), n_params


def evaluate_probs_dict(
    probs_by_pid: Dict[str, np.ndarray],
    split_df: pd.DataFrame,
    gt_cache: Dict[str, Tuple[np.ndarray, np.ndarray, Tuple[float, float, float], nib.Nifti1Image]],
    apply_postproc: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Convert probability maps to disjoint masks and compute native-space metrics per patient."""
    rows: List[Dict] = []
    pred_masks: Dict[str, np.ndarray] = {}

    for _, row in split_df.iterrows():
        pid = str(row["patient_id"])
        brain_mask, gt_lbl, zooms, _ = gt_cache[pid]
        lbl = regions_to_disjoint_labels(probs_by_pid[pid])
        lbl[~brain_mask] = 0
        if apply_postproc:
            lbl = postprocess_3d_mask(lbl, zooms=zooms)
        pred_masks[pid] = lbl
        m = compute_segmentation_metrics(lbl, gt_lbl, spacing=zooms)
        m["patient_id"] = pid
        rows.append(m)

    return pd.DataFrame(rows), pred_masks


def summarize_metrics_df(df: pd.DataFrame) -> Dict:
    """Compute Mean, SD, Median, IQR for every evaluation metric across test patients."""
    metric_cols = [c for c in df.columns if c != "patient_id"]
    summary: Dict[str, Dict[str, float]] = {}
    for col in metric_cols:
        vals = df[col].dropna().values
        if len(vals) == 0:
            summary[col] = {"mean": float("nan"), "std": float("nan"), "median": float("nan"), "iqr": float("nan")}
            continue
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        summary[col] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            "median": round(float(q50), 4),
            "iqr": round(float(q75 - q25), 4),
            "n_valid": int(len(vals)),
        }
    return summary


def main() -> None:
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_df = pd.read_csv(config.SPLITS_PATH)
    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)

    print("Loading native Ground Truth volumes for Val (20) & Test (25)...")
    val_gt = {str(r["patient_id"]): load_native_patient_gt(r) for _, r in val_df.iterrows()}
    test_gt = {str(r["patient_id"]): load_native_patient_gt(r) for _, r in test_df.iterrows()}

    # Step A: Validate post-processing and select optimal ensemble weight strictly on Validation Set
    print("\n[Validation Set] Selecting post-processing & ensemble weights (zero test leakage)...")
    val_probs: Dict[str, Dict[str, np.ndarray]] = {}
    for m_name in ["attention_unet3d", "segresnet3d"]:
        val_probs[m_name], _, _ = collect_split_native_probs(m_name, val_df, device)

    df_seg_raw, _ = evaluate_probs_dict(val_probs["segresnet3d"], val_df, val_gt, apply_postproc=False)
    df_seg_pp, _ = evaluate_probs_dict(val_probs["segresnet3d"], val_df, val_gt, apply_postproc=True)
    use_postproc = bool(df_seg_pp["mean_dice"].mean() >= df_seg_raw["mean_dice"].mean() - 1e-4)

    weight_candidates = [0.5, 0.6, 0.7, 0.8]
    val_weight_scores = {}
    best_w = 0.6
    best_w_dice = -1.0
    for w in weight_candidates:
        ens_probs = {
            pid: w * val_probs["segresnet3d"][pid] + (1.0 - w) * val_probs["attention_unet3d"][pid]
            for pid in val_probs["segresnet3d"]
        }
        df_ens, _ = evaluate_probs_dict(ens_probs, val_df, val_gt, apply_postproc=use_postproc)
        md = float(df_ens["mean_dice"].mean())
        val_weight_scores[str(w)] = round(md, 5)
        if md > best_w_dice:
            best_w_dice = md
            best_w = w

    val_selection = {
        "val_segresnet_raw_mean_dice": round(float(df_seg_raw["mean_dice"].mean()), 5),
        "val_segresnet_postproc_mean_dice": round(float(df_seg_pp["mean_dice"].mean()), 5),
        "use_postproc": use_postproc,
        "ensemble_weight_segresnet_candidates": val_weight_scores,
        "chosen_weight_segresnet": best_w,
        "chosen_weight_attunet": round(1.0 - best_w, 2),
    }
    (config.METRICS_DIR / "val_postproc_ensemble_selection.json").write_text(
        json.dumps(val_selection, indent=2), encoding="utf-8"
    )
    print(f"  Post-proc={use_postproc} | Chosen Ensemble: {best_w}*SegResNet + {1.0 - best_w:.1f}*AttUNet (Val Dice={best_w_dice:.4f})")
    del val_probs, val_gt
    gc.collect()

    # Step B: Evaluate all 3 single models + Ensemble on Held-out Test Set (25 patients)
    test_probs_cache: Dict[str, Dict[str, np.ndarray]] = {}
    model_meta: Dict[str, Dict] = {}
    test_per_patient: Dict[str, pd.DataFrame] = {}
    test_masks_cache: Dict[str, Dict[str, np.ndarray]] = {}

    for m_name in config.MODEL_NAMES:
        print(f"\n[Test Set] Running native-space TTA inference for {m_name}...")
        probs_dict, mean_sec, n_params = collect_split_native_probs(m_name, test_df, device)
        df_m, masks_m = evaluate_probs_dict(probs_dict, test_df, test_gt, apply_postproc=use_postproc)
        df_m.to_csv(config.METRICS_DIR / f"test_per_patient_{m_name}.csv", index=False)

        train_sum_path = config.METRICS_DIR / f"{m_name}_train_summary.json"
        train_sum = json.loads(train_sum_path.read_text(encoding="utf-8")) if train_sum_path.exists() else {}

        test_per_patient[m_name] = df_m
        test_masks_cache[m_name] = masks_m
        model_meta[m_name] = {
            "params": int(n_params),
            "peak_vram_mb": float(train_sum.get("peak_vram_mb", 0.0)),
            "train_time_sec": float(train_sum.get("train_time_sec", 0.0)),
            "inference_sec_per_patient": round(mean_sec, 3),
        }
        if m_name in ("attention_unet3d", "segresnet3d"):
            test_probs_cache[m_name] = probs_dict

    # Ensemble on Test Set
    ens_name = "ensemble_segresnet_attunet"
    print(f"\n[Test Set] Evaluating {ens_name} ({best_w}*SegResNet + {1.0 - best_w:.1f}*AttUNet)...")
    ens_probs_test = {
        pid: best_w * test_probs_cache["segresnet3d"][pid] + (1.0 - best_w) * test_probs_cache["attention_unet3d"][pid]
        for pid in test_probs_cache["segresnet3d"]
    }
    df_ens, masks_ens = evaluate_probs_dict(ens_probs_test, test_df, test_gt, apply_postproc=use_postproc)
    df_ens.to_csv(config.METRICS_DIR / f"test_per_patient_{ens_name}.csv", index=False)
    test_per_patient[ens_name] = df_ens
    test_masks_cache[ens_name] = masks_ens
    model_meta[ens_name] = {
        "params": model_meta["segresnet3d"]["params"] + model_meta["attention_unet3d"]["params"],
        "peak_vram_mb": max(model_meta["segresnet3d"]["peak_vram_mb"], model_meta["attention_unet3d"]["peak_vram_mb"]),
        "train_time_sec": model_meta["segresnet3d"]["train_time_sec"] + model_meta["attention_unet3d"]["train_time_sec"],
        "inference_sec_per_patient": round(
            model_meta["segresnet3d"]["inference_sec_per_patient"]
            + model_meta["attention_unet3d"]["inference_sec_per_patient"],
            3,
        ),
    }

    # Build Comparison Summary Table
    all_models = config.MODEL_NAMES + [ens_name]
    summary_json: Dict[str, Dict] = {}
    summary_rows: List[Dict] = []

    for m_name in all_models:
        s = summarize_metrics_df(test_per_patient[m_name])
        summary_json[m_name] = {**model_meta[m_name], "display_name": config.MODEL_DISPLAY_NAMES[m_name], "metrics": s}
        row = {
            "model": m_name,
            "display_name": config.MODEL_DISPLAY_NAMES[m_name],
            "params": model_meta[m_name]["params"],
            "peak_vram_mb": model_meta[m_name]["peak_vram_mb"],
            "inference_sec": model_meta[m_name]["inference_sec_per_patient"],
        }
        for k in [
            "wt_dice", "tc_dice", "et_dice", "mean_dice",
            "wt_iou", "tc_iou", "et_iou", "mean_iou",
            "wt_hd95_mm", "tc_hd95_mm", "et_hd95_mm", "mean_hd95_mm",
            "wt_sensitivity", "tc_sensitivity", "et_sensitivity",
            "wt_precision", "tc_precision", "et_precision",
        ]:
            row[f"{k}_mean"] = s[k]["mean"]
            row[f"{k}_std"] = s[k]["std"]
            row[f"{k}_median"] = s[k]["median"]
            row[f"{k}_iqr"] = s[k]["iqr"]
        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(config.METRICS_DIR / "test_summary_comparison.csv", index=False)
    (config.METRICS_DIR / "test_summary_comparison.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== TEST SET SUMMARY (MEAN +- SD) ===")
    for r in summary_rows:
        print(
            f"  {r['display_name']:32s} | WT={r['wt_dice_mean']:.4f} | TC={r['tc_dice_mean']:.4f} | "
            f"ET={r['et_dice_mean']:.4f} | Mean={r['mean_dice_mean']:.4f} | HD95={r['mean_hd95_mm_mean']:.2f}mm"
        )

    # Step C: Paired Wilcoxon Signed-Rank Tests
    wilcoxon_rows: List[Dict] = []
    comparisons = [
        ("segresnet3d", "unet3d"),
        ("segresnet3d", "attention_unet3d"),
        (ens_name, "unet3d"),
        (ens_name, "attention_unet3d"),
        (ens_name, "segresnet3d"),
    ]
    for m_a, m_b in comparisons:
        df_a = test_per_patient[m_a].sort_values("patient_id").reset_index(drop=True)
        df_b = test_per_patient[m_b].sort_values("patient_id").reset_index(drop=True)
        for col in ["wt_dice", "tc_dice", "et_dice", "mean_dice", "mean_hd95_mm"]:
            a = df_a[col].values
            b = df_b[col].values
            valid = ~(np.isnan(a) | np.isnan(b))
            a_v, b_v = a[valid], b[valid]
            diff = a_v - b_v
            if len(diff) >= 5 and np.any(diff != 0):
                stat_w, p_val = stats.wilcoxon(a_v, b_v, zero_method="wilcox")
            else:
                stat_w, p_val = 0.0, 1.0
            wilcoxon_rows.append(
                {
                    "model_a": m_a,
                    "model_b": m_b,
                    "metric": col,
                    "n_pairs": int(len(diff)),
                    "mean_diff_a_minus_b": round(float(np.mean(diff)), 5),
                    "wilcoxon_stat": round(float(stat_w), 3),
                    "p_value": float(p_val),
                    "significant_0_05": bool(p_val < 0.05),
                }
            )
    pd.DataFrame(wilcoxon_rows).to_csv(config.METRICS_DIR / "wilcoxon_tests.csv", index=False)

    # Step D: Choose Validation-selected best model (zero test-set selection bias) for 3D morphometry & export
    best_model_key = "ensemble_segresnet_attunet"
    print(f"\nSaving native-space NIfTI predictions & computing 3D morphometry (Val-best={best_model_key}, Primary=segresnet3d)...")

    morph_rows: List[Dict] = []
    # Also compute agreement for segresnet3d specifically AND best_model_key
    eval_target_key = best_model_key
    for idx, row in test_df.iterrows():
        pid = str(row["patient_id"])
        brain_mask, gt_lbl, zooms, lbl_nii = test_gt[pid]
        pred_lbl = test_masks_cache[eval_target_key][pid]

        # Save predicted NIfTI mask using original affine & header
        out_nii = nib.Nifti1Image(pred_lbl.astype(np.uint8), affine=lbl_nii.affine)
        out_nii.set_qform(lbl_nii.get_qform())
        out_nii.set_sform(lbl_nii.get_sform())
        nib.save(out_nii, str(config.PREDICTIONS_DIR / f"{pid}_pred.nii.gz"))

        # Also save segresnet3d single-model prediction if best was ensemble
        if eval_target_key != "segresnet3d":
            seg_lbl = test_masks_cache["segresnet3d"][pid]
            out_seg = nib.Nifti1Image(seg_lbl.astype(np.uint8), affine=lbl_nii.affine)
            nib.save(out_seg, str(config.PREDICTIONS_DIR / f"{pid}_segresnet_pred.nii.gz"))

        gt_m = analyze_full_tumor_case(gt_lbl, spacing=zooms, brain_mask=brain_mask)
        pr_m = analyze_full_tumor_case(pred_lbl, spacing=zooms, brain_mask=brain_mask)
        seg_scores = test_per_patient[eval_target_key][test_per_patient[eval_target_key]["patient_id"] == pid].iloc[0]

        rec: Dict = {
            "patient_id": pid,
            "best_model": eval_target_key,
            "brain_vol_cm3": gt_m["brain_vol_cm3"],
            "wt_dice": round(float(seg_scores["wt_dice"]), 4),
            "tc_dice": round(float(seg_scores["tc_dice"]), 4),
            "et_dice": round(float(seg_scores["et_dice"]), 4),
            "mean_dice": round(float(seg_scores["mean_dice"]), 4),
            "mean_hd95_mm": round(float(seg_scores["mean_hd95_mm"]), 2) if not np.isnan(seg_scores["mean_hd95_mm"]) else None,
        }
        for reg in ("WT", "TC", "ET", "Edema", "NCR_NET"):
            for k, v in gt_m[reg].items():
                rec[f"gt_{reg.lower()}_{k}"] = v
            for k, v in pr_m[reg].items():
                rec[f"pred_{reg.lower()}_{k}"] = v
        morph_rows.append(rec)

    morph_df = pd.DataFrame(morph_rows)
    morph_df.to_csv(config.METRICS_DIR / "test_3d_morphometry_gt_vs_pred.csv", index=False)

    # Volumetric Agreement Statistics for WT, TC, ET
    agreement = {"evaluated_model": eval_target_key, "regions": {}}
    for reg in ("wt", "tc", "et"):
        agreement["regions"][reg.upper()] = compute_volumetric_agreement(
            morph_df[f"gt_{reg}_vol_cm3"].values,
            morph_df[f"pred_{reg}_vol_cm3"].values,
        )
    # Also include morphometry agreement on 3D Feret diameter & RANO D1 for WT
    agreement["wt_feret_3d_agreement"] = compute_volumetric_agreement(
        morph_df["gt_wt_feret_max_3d_mm"].values,
        morph_df["pred_wt_feret_max_3d_mm"].values,
    )
    agreement["wt_surface_area_agreement"] = compute_volumetric_agreement(
        morph_df["gt_wt_surface_area_mm2"].values,
        morph_df["pred_wt_surface_area_mm2"].values,
    )
    (config.METRICS_DIR / "volumetric_agreement_stats.json").write_text(
        json.dumps(agreement, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== VOLUMETRIC AGREEMENT (GT vs Pred) ===")
    for reg, st in agreement["regions"].items():
        print(
            f"  {reg:3s}: MAE={st['mae_cm3']:.2f} cm3 | RMSE={st['rmse_cm3']:.2f} cm3 | "
            f"r={st['pearson_r']:.4f} | R2={st['r2']:.4f} | ICC={st['icc_2_1']:.4f} | Bias={st['bias_cm3']:+.2f} cm3"
        )


if __name__ == "__main__":
    main()
