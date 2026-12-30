"""Generate publication-grade 300 DPI figures (fig01-fig07), smoothed 3D STL meshes,
and standalone interactive Plotly 3D HTML viewers for clinical tumor analysis.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import nibabel as nib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import ndimage
from skimage import measure
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from evaluate import (
    collect_split_native_probs,
    load_native_patient_gt,
)
from losses_metrics import postprocess_3d_mask, regions_to_disjoint_labels

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

# Color palette (Colorblind-aware clinical scheme)
COLOR_EDEMA = "#2ECC71"   # Emerald
COLOR_NCR = "#F39C12"     # Amber
COLOR_ET = "#E74C3C"      # Crimson
OVERLAY_CMAP = ListedColormap(["none", COLOR_EDEMA, COLOR_NCR, COLOR_ET])

MODEL_COLORS = {
    "unet3d": "#5D6D7E",
    "attention_unet3d": "#2E86C1",
    "segresnet3d": "#C0392B",
    "ensemble_segresnet_attunet": "#16A085",
}


def _norm_slice_display(arr2d: np.ndarray) -> np.ndarray:
    fg = arr2d[arr2d > 0]
    if fg.size == 0:
        return np.zeros_like(arr2d, dtype=np.float32)
    p1, p99 = np.percentile(fg, [1, 99])
    if p99 <= p1:
        return np.zeros_like(arr2d, dtype=np.float32)
    out = np.clip((arr2d - p1) / (p99 - p1), 0.0, 1.0)
    out[arr2d <= 0] = 0.0
    return out


def _overlay_mask(ax, bg_2d: np.ndarray, lbl_2d: np.ndarray, title: str = "", alpha: float = 0.55) -> None:
    ax.imshow(np.rot90(_norm_slice_display(bg_2d)), cmap="gray")
    if lbl_2d is not None and np.any(lbl_2d > 0):
        masked = np.ma.masked_where(np.rot90(lbl_2d) == 0, np.rot90(lbl_2d))
        ax.imshow(masked, cmap=OVERLAY_CMAP, vmin=0, vmax=3, alpha=alpha, interpolation="nearest")
    ax.set_title(title, fontsize=9.5, pad=4)
    ax.axis("off")


def _extract_mesh(
    mask_3d: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    step_size: int = 1,
    smooth_sigma: float = 0.8,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Run smoothed Marching Cubes and return (verts_mm, faces)."""
    if mask_3d.sum() < 12:
        return None
    vol = mask_3d.astype(np.float32)
    if smooth_sigma > 0:
        vol = ndimage.gaussian_filter(vol, sigma=smooth_sigma)
    padded = np.pad(vol, pad_width=1, mode="constant", constant_values=0.0)
    try:
        verts, faces, _, _ = measure.marching_cubes(padded, level=0.45, spacing=spacing, step_size=step_size)
        # Compensate for 1-voxel padding offset
        verts = verts - np.asarray(spacing, dtype=np.float32)[None, :]
        return verts, faces
    except Exception:
        return None


def make_fig01_dataset_eda(splits_df: pd.DataFrame, morph_df: pd.DataFrame) -> None:
    """Figure 1: 4-modality MRI visualization + Tumor Volume distributions across splits."""
    sample_pid = str(morph_df.sort_values("gt_wt_vol_cm3", ascending=False).iloc[len(morph_df) // 3]["patient_id"])
    row = splits_df[splits_df["patient_id"] == sample_pid].iloc[0]
    img_data = np.asarray(nib.load(str(config.ROOT_DIR / row["image_path"])).dataobj, dtype=np.float32)
    gt_lbl = np.asarray(nib.load(str(config.ROOT_DIR / row["label_path"])).dataobj, dtype=np.uint8)
    z_best = int(np.argmax((gt_lbl > 0).sum(axis=(0, 1))))

    fig = plt.figure(figsize=(14.5, 8.2))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.18)

    mod_titles = ["FLAIR (Ödem Duyarlı)", "T1w (Anatomik)", "T1ce (Kontrastlı)", "T2w (Sıvı/Ödem)"]
    for m_idx in range(4):
        ax = fig.add_subplot(gs[0, m_idx])
        ax.imshow(np.rot90(_norm_slice_display(img_data[:, :, z_best, m_idx])), cmap="gray")
        ax.set_title(mod_titles[m_idx], fontsize=10, fontweight="bold")
        ax.axis("off")

    ax_gt = fig.add_subplot(gs[0, 4])
    _overlay_mask(ax_gt, img_data[:, :, z_best, 0], gt_lbl[:, :, z_best], title=f"Uzman Etiketi ({sample_pid})\nDilim z={z_best}")
    ax_gt.set_title(f"Uzman Etiketi ({sample_pid}, z={z_best})", fontsize=10, fontweight="bold")

    legend_patches = [
        mpatches.Patch(color=COLOR_EDEMA, label="Peritümöral Ödem (ED)"),
        mpatches.Patch(color=COLOR_NCR, label="Nekrotik Çekirdek (NCR/NET)"),
        mpatches.Patch(color=COLOR_ET, label="Kontrast Tutan Tümör (ET)"),
    ]
    fig.legend(handles=legend_patches, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=True)

    # Bottom row: Volume distributions across Train / Val / Test splits (clean 3-col subgridspec)
    gs_bot = gs[1, :].subgridspec(1, 3, wspace=0.28)
    split_order = ["train", "val", "test"]
    split_labels = ["Eğitim\n(n=105)", "Doğrulama\n(n=20)", "Test\n(n=25)"]
    reg_specs = [
        ("wt_vol_cm3", "Tüm Tümör (WT) Hacmi (cm³)", "#2E86C1"),
        ("tc_vol_cm3", "Tümör Çekirdeği (TC) Hacmi (cm³)", "#E67E22"),
        ("et_vol_cm3", "Kontrast Tutan (ET) Hacmi (cm³)", "#C0392B"),
    ]
    for idx_r, (col, title_r, col_hex) in enumerate(reg_specs):
        ax_b = fig.add_subplot(gs_bot[0, idx_r])
        data_groups = [splits_df[splits_df["split"] == sp][col].values for sp in split_order]
        bp = ax_b.boxplot(
            data_groups,
            tick_labels=split_labels,
            patch_artist=True,
            widths=0.48,
            medianprops={"color": "black", "linewidth": 1.6},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(col_hex)
            patch.set_alpha(0.35)
        rng = np.random.default_rng(42 + idx_r)
        for j, vals in enumerate(data_groups):
            xs = rng.normal(j + 1, 0.06, size=len(vals))
            ax_b.scatter(xs, vals, color=col_hex, s=16, alpha=0.65, edgecolors="none")
        ax_b.set_title(title_r, fontsize=10, fontweight="bold")
        ax_b.set_ylabel("Fiziksel Hacim (cm³)")
        ax_b.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Çok Parametreli 3B Beyin MRG Sekansları ve Tabakalı Veri Kümesi Hacim Dağılımı (n = 150)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    out = config.FIGURES_DIR / "fig01_dataset_eda.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def make_fig02_pipeline_architecture() -> None:
    """Figure 2: End-to-end 3D MRI Deep Learning & Volumetric Morphometry Architecture Diagram."""
    fig, ax = plt.subplots(figsize=(15.0, 5.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")

    boxes = [
        (
            2,
            10,
            17,
            20,
            "#EAF2F8",
            "#2471A3",
            "1. Çok Parametreli MRG\nVeri Girişi",
            "• 4 Sekans: FLAIR, T1w,\n  T1ce, T2w\n• Doğal Boyut:\n  240×240×155×4\n• İzotropik: 1.0 mm³\n• NIfTI (.nii.gz)",
        ),
        (
            22,
            10,
            17,
            20,
            "#E8F8F5",
            "#117864",
            "2. Ön İşleme ve\n3B Veri Artırma",
            "• Ön Plan Beyin Kırpma\n  (CropForeground)\n• Beyin Maskeli [0.5-99.5%]\n  Z-Skoru Normalizasyonu\n• 128×128×128 Örnekleme\n• 3B Çevirme / Gamma / Gürültü",
        ),
        (
            42,
            10,
            18,
            20,
            "#FDEDEC",
            "#C0392B",
            "3. 3B Derin Öğrenme\n(Önerilen SegResNet)",
            "• Asimetrik Kalıntı\n  Kodlayıcı (1, 2, 2, 4)\n• GroupNorm (G=8)\n• Karşılaştırma:\n  3B U-Net & Att. U-Net\n• Kayıp: Dice + BCE + Focal",
        ),
        (
            63,
            10,
            17,
            20,
            "#FEF9E7",
            "#B7950B",
            "4. 3B TTA, Ters\nÖrnekleme ve Son İşlem",
            "• 8-Yönlü 3B Flip TTA\n• Trilineer Ters Örnekleme\n  (240×240×155)\n• Hiyerarşik Bölge\n  (ET ⊆ TC ⊆ WT)\n• Bağlı Bileşen Temizliği",
        ),
        (
            83,
            10,
            15.5,
            20,
            "#F4ECF7",
            "#7D3C98",
            "5. 3B Morfometri ve\nKlinik Görselleştirme",
            "• Hacim (cm³ / mm³)\n• 3B Kutu (Lx×Ly×Lz)\n• 3B Feret & RANO 2.0\n• Marching Cubes STL\n• Küresellik & Etkileşimli\n  3B HTML / Streamlit",
        ),
    ]

    for x, y, w, h, bg, edge, title, body in boxes:
        patch = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=bg,
            edgecolor=edge,
            linewidth=2.0,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color=edge)
        ax.plot([x + 0.8, x + w - 0.8], [y + h - 5.4, y + h - 5.4], color=edge, linewidth=0.9, alpha=0.5)
        ax.text(x + 1.0, y + h - 6.3, body, ha="left", va="top", fontsize=8.4, color="#1C2833", linespacing=1.45)

    arrow_xs = [(19.7, 21.4), (39.7, 41.4), (60.7, 62.4), (80.7, 82.4)]
    for x0, x1 in arrow_xs:
        ax.annotate(
            "",
            xy=(x1, 20),
            xytext=(x0, 20),
            arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.7", lw=2.2, color="#2C3E50"),
        )

    # Bottom bar highlighting GPU hardware & native-space clinical validation
    foot = mpatches.FancyBboxPatch(
        (2, 2.2),
        96.5,
        5.0,
        boxstyle="round,pad=0.3,rounding_size=0.8",
        facecolor="#F2F4F4",
        edgecolor="#7F8C8D",
        linewidth=1.2,
    )
    ax.add_patch(foot)
    ax.text(
        50.25,
        4.7,
        "Donanım & Eğitim Protokolü: NVIDIA RTX 3050 (4 GB VRAM) | FP16 Karma Hassasiyet (AMP) | Gradyan Biriktirme (x2) | "
        "AdamW + Kosinüs Öğrenme Oranı | Doğal Uzayda Klinik Doğrulama (ICC, Bland-Altman, Wilcoxon)",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#2C3E50",
    )

    ax.set_title(
        "Önerilen Uçtan Uca 3B Beyin Tümörü MRG Bölütleme, Hacimsel Morfometri ve 3B Görselleştirme Mimarisi",
        fontsize=12.5,
        fontweight="bold",
        pad=8,
    )
    out = config.FIGURES_DIR / "fig02_pipeline_architecture.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def make_fig03_training_curves() -> None:
    """Figure 3: Training/Validation Loss and Validation Dice convergence across all 3 models."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    histories = {}
    for m_name in config.MODEL_NAMES:
        p = config.METRICS_DIR / f"{m_name}_history.csv"
        if p.exists():
            histories[m_name] = pd.read_csv(p)

    # Panel 1: Training & Val Loss
    ax = axes[0]
    for m_name, df in histories.items():
        col = MODEL_COLORS[m_name]
        lbl = config.MODEL_DISPLAY_NAMES[m_name]
        ax.plot(df["epoch"], df["train_loss"], color=col, linestyle="--", alpha=0.55, linewidth=1.4)
        ax.plot(df["epoch"], df["val_loss"], color=col, linestyle="-", linewidth=2.0, label=f"{lbl} (Doğr.)")
    ax.set_title("Eğitim (-- ) ve Doğrulama (—) Kayıp Eğrileri", fontweight="bold")
    ax.set_xlabel("Dönem (Epoch)")
    ax.set_ylabel("Bileşik Kayıp (Dice + BCE + Focal)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel 2: Validation Mean Dice across models
    ax = axes[1]
    for m_name, df in histories.items():
        col = MODEL_COLORS[m_name]
        lbl = config.MODEL_DISPLAY_NAMES[m_name]
        best_val = df["val_mean_dice"].max()
        ax.plot(df["epoch"], df["val_mean_dice"], color=col, linewidth=2.1, label=f"{lbl} (Maks={best_val:.3f})")
    ax.set_title("Doğrulama Ortalama Dice Skoru Yakınsaması", fontweight="bold")
    ax.set_xlabel("Dönem (Epoch)")
    ax.set_ylabel("Ortalama Dice Skoru (WT, TC, ET)")
    ax.set_ylim(0.25, 0.95)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.2)

    # Panel 3: SegResNet3D per-region Val Dice breakdown
    ax = axes[2]
    if "segresnet3d" in histories:
        df_s = histories["segresnet3d"]
        ax.plot(df_s["epoch"], df_s["val_wt_dice"], color=COLOR_EDEMA, linewidth=2.2, label="Tüm Tümör (WT)")
        ax.plot(df_s["epoch"], df_s["val_tc_dice"], color=COLOR_NCR, linewidth=2.2, label="Tümör Çekirdeği (TC)")
        ax.plot(df_s["epoch"], df_s["val_et_dice"], color=COLOR_ET, linewidth=2.2, label="Kontrast Tutan (ET)")
        ax.plot(df_s["epoch"], df_s["val_mean_dice"], color="#2C3E50", linestyle=":", linewidth=1.8, label="Ortalama")
    ax.set_title("3B SegResNet Bölge Bazlı Doğrulama Dice", fontweight="bold")
    ax.set_xlabel("Dönem (Epoch)")
    ax.set_ylabel("Doğrulama Dice Skoru")
    ax.set_ylim(0.25, 0.96)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Derin Öğrenme Modellerinin Eğitim Dinamikleri ve Yakınsama Analizi", fontsize=12.5, fontweight="bold", y=1.02)
    out = config.FIGURES_DIR / "fig03_training_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def make_fig04_model_comparison(summary_df: pd.DataFrame) -> None:
    """Figure 4: Grouped Bar Chart + Per-patient Dice & HD95 Boxplots across all 4 systems."""
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2))
    models = summary_df["model"].tolist()
    labels_short = ["3B U-Net", "3B Att. U-Net", "3B SegResNet", "Topluluk"]

    # Panel 1: Grouped Bar Chart (WT, TC, ET, Mean Dice)
    ax = axes[0]
    metrics_bar = ["wt_dice", "tc_dice", "et_dice", "mean_dice"]
    metric_names = ["WT", "TC", "ET", "Ortalama"]
    x = np.arange(len(metric_names))
    w = 0.19
    for i, m_name in enumerate(models):
        row = summary_df[summary_df["model"] == m_name].iloc[0]
        means = [row[f"{mk}_mean"] for mk in metrics_bar]
        stds = [row[f"{mk}_std"] for mk in metrics_bar]
        bars = ax.bar(
            x + (i - 1.5) * w,
            means,
            width=w,
            yerr=stds,
            capsize=2.5,
            color=MODEL_COLORS[m_name],
            label=labels_short[i],
            alpha=0.9,
            error_kw={"elinewidth": 1.0, "alpha": 0.7},
        )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontweight="bold")
    ax.set_ylim(0.35, 1.06)
    ax.set_ylabel("Dice Benzerlik Katsayısı (DSC)")
    ax.set_title("Bölge Bazlı Test Kümesi Dice Karşılaştırması", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True)

    # Load per-patient DataFrames
    per_pat = {m: pd.read_csv(config.METRICS_DIR / f"test_per_patient_{m}.csv") for m in models}

    # Panel 2: Per-patient Mean Dice Boxplot
    ax = axes[1]
    dice_groups = [per_pat[m]["mean_dice"].values for m in models]
    bp1 = ax.boxplot(
        dice_groups,
        tick_labels=labels_short,
        patch_artist=True,
        widths=0.5,
        medianprops={"color": "black", "linewidth": 1.6},
    )
    rng = np.random.default_rng(42)
    for j, (patch, m) in enumerate(zip(bp1["boxes"], models)):
        patch.set_facecolor(MODEL_COLORS[m])
        patch.set_alpha(0.45)
        vals = dice_groups[j]
        ax.scatter(rng.normal(j + 1, 0.05, len(vals)), vals, color=MODEL_COLORS[m], s=20, alpha=0.75)
    ax.set_ylabel("Hasta Başına Ortalama Dice")
    ax.set_title("Test Hastaları (n=25) Dice Dağılımı", fontweight="bold")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Per-patient Mean HD95 Boxplot
    ax = axes[2]
    hd_groups = [per_pat[m]["mean_hd95_mm"].dropna().values for m in models]
    bp2 = ax.boxplot(
        hd_groups,
        tick_labels=labels_short,
        patch_artist=True,
        widths=0.5,
        medianprops={"color": "black", "linewidth": 1.6},
    )
    for j, (patch, m) in enumerate(zip(bp2["boxes"], models)):
        patch.set_facecolor(MODEL_COLORS[m])
        patch.set_alpha(0.45)
        vals = hd_groups[j]
        ax.scatter(rng.normal(j + 1, 0.05, len(vals)), vals, color=MODEL_COLORS[m], s=20, alpha=0.75)
    ax.set_ylabel("95. Yüzdelik Hausdorff Mesafesi HD95 (mm)")
    ax.set_title("Sınır Doğruluğu: HD95 (Düşük = Daha İyi)", fontweight="bold")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Doğal 3B MRG Uzayında Modellerin Nicel Test Başarımı Karşılaştırması (n = 25)", fontsize=12.5, fontweight="bold", y=1.02)
    out = config.FIGURES_DIR / "fig04_model_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def make_fig05_volumetric_agreement(morph_df: pd.DataFrame, agreement: Dict) -> None:
    """Figure 5: 2x3 Regression Scatter + Bland-Altman Clinical Agreement for WT, TC, ET."""
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    reg_specs = [
        ("wt", "Tüm Tümör (WT)", "#2E86C1"),
        ("tc", "Tümör Çekirdeği (TC)", "#E67E22"),
        ("et", "Kontrast Tutan Tümör (ET)", "#C0392B"),
    ]

    for col_idx, (reg, title_reg, c_hex) in enumerate(reg_specs):
        gt = morph_df[f"gt_{reg}_vol_cm3"].values
        pr = morph_df[f"pred_{reg}_vol_cm3"].values
        st = agreement["regions"][reg.upper()]

        # Top row: Scatter + Identity + Regression line
        ax_s = axes[0, col_idx]
        max_v = max(float(gt.max()), float(pr.max())) * 1.08 + 1.0
        ax_s.plot([0, max_v], [0, max_v], "k--", linewidth=1.2, alpha=0.7, label="İdeal Doğru (y = x)")
        slope, intercept = np.polyfit(gt, pr, 1)
        xs = np.linspace(0, max_v, 100)
        ax_s.plot(xs, slope * xs + intercept, color=c_hex, linewidth=1.8, alpha=0.85, label="Doğrusal Uyum")
        ax_s.scatter(gt, pr, color=c_hex, s=38, alpha=0.85, edgecolors="white", linewidth=0.6)

        stats_txt = (
            f"r = {st['pearson_r']:.3f} | R² = {st['r2']:.3f}\n"
            f"ICC(2,1) = {st['icc_2_1']:.3f}\n"
            f"MAE = {st['mae_cm3']:.2f} cm³"
        )
        ax_s.text(
            0.04,
            0.95,
            stats_txt,
            transform=ax_s.transAxes,
            va="top",
            ha="left",
            fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=c_hex, alpha=0.9),
        )
        ax_s.set_title(f"{title_reg}: Hacim Korelasyonu", fontweight="bold")
        ax_s.set_xlabel("Uzman Referans Hacmi (cm³)")
        ax_s.set_ylabel("Model Tahmin Hacmi (cm³)")
        ax_s.set_xlim(-1, max_v)
        ax_s.set_ylim(-1, max_v)
        ax_s.grid(True, linestyle="--", alpha=0.35)
        ax_s.legend(loc="lower right", fontsize=8.2)

        # Bottom row: Bland-Altman
        ax_b = axes[1, col_idx]
        mean_v = 0.5 * (gt + pr)
        diff_v = pr - gt
        bias = st["bias_cm3"]
        loa_lo = st["loa_low_cm3"]
        loa_hi = st["loa_high_cm3"]

        ax_b.scatter(mean_v, diff_v, color=c_hex, s=38, alpha=0.85, edgecolors="white", linewidth=0.6)
        ax_b.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
        ax_b.axhline(bias, color="#1B4F72", linestyle="-", linewidth=1.7, label=f"Sapma = {bias:+.2f} cm³")
        ax_b.axhline(loa_hi, color="#922B21", linestyle="--", linewidth=1.4, label=f"+1.96 SD = {loa_hi:+.2f}")
        ax_b.axhline(loa_lo, color="#922B21", linestyle="--", linewidth=1.4, label=f"-1.96 SD = {loa_lo:+.2f}")
        y_min = min(float(diff_v.min()), loa_lo) - 0.12 * max(1.0, abs(loa_hi - loa_lo))
        y_max = max(float(diff_v.max()), loa_hi) + 0.30 * max(1.0, abs(loa_hi - loa_lo))
        ax_b.set_ylim(y_min, y_max)
        ax_b.set_title(f"{title_reg}: Bland-Altman Uyum Analizi", fontweight="bold")
        ax_b.set_xlabel("Ortalama Hacim [(Uzman + Model) / 2] (cm³)")
        ax_b.set_ylabel("Fark (Model - Uzman) (cm³)")
        ax_b.grid(True, linestyle="--", alpha=0.35)
        ax_b.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "3B Hacimsel Ölçüm Doğruluğu ve Bland-Altman Klinik Uyum Doğrulaması (Test Kümesi, n = 25)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = config.FIGURES_DIR / "fig05_volumetric_agreement.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def select_representative_patients(morph_df: pd.DataFrame) -> List[Tuple[str, str]]:
    """Select 3 distinct test patients: High-Dice Large Glioma, Median Case, Challenging Small/Irregular."""
    df_sorted = morph_df.sort_values("mean_dice", ascending=False).reset_index(drop=True)
    # 1. Best high-volume case from top 5 Dice
    top_candidates = df_sorted.head(6).sort_values("gt_wt_vol_cm3", ascending=False)
    p_best = str(top_candidates.iloc[0]["patient_id"])
    # 2. Median Dice case
    p_med = str(df_sorted.iloc[len(df_sorted) // 2]["patient_id"])
    # 3. Challenging case (lowest Dice or smallest non-picked tumor)
    rem = df_sorted[~df_sorted["patient_id"].isin([p_best, p_med])]
    p_chal = str(rem.iloc[-1]["patient_id"])
    return [
        (p_best, "Yüksek Başarımlı Büyük Gliom"),
        (p_med, "Ortanca (Medyan) Başarımlı Olgu"),
        (p_chal, "Zorlu / Düzensiz Morfolojili Olgu"),
    ]


def make_fig06_qualitative_multiplanar(
    splits_df: pd.DataFrame,
    morph_df: pd.DataFrame,
    masks_by_model: Dict[str, Dict[str, np.ndarray]],
    gt_cache: Dict[str, Tuple],
    rep_cases: List[Tuple[str, str]],
) -> None:
    """Figure 6: 3 representative test cases x 6 panels (Axial/Coronal/Sagittal GT + 3 model overlays)."""
    fig, axes = plt.subplots(3, 6, figsize=(18.2, 11.4))
    per_pat = {m: pd.read_csv(config.METRICS_DIR / f"test_per_patient_{m}.csv") for m in config.MODEL_NAMES}

    for row_i, (pid, role_lbl) in enumerate(rep_cases):
        s_row = splits_df[splits_df["patient_id"] == pid].iloc[0]
        img_data = np.asarray(nib.load(str(config.ROOT_DIR / s_row["image_path"])).dataobj, dtype=np.float32)
        _, gt_lbl, _, _ = gt_cache[pid]
        m_row = morph_df[morph_df["patient_id"] == pid].iloc[0]

        coords = np.argwhere(gt_lbl > 0)
        cx, cy, cz = [int(v) for v in coords.mean(axis=0)]

        flair = img_data[..., 0]
        t1ce = img_data[..., 2]

        _overlay_mask(
            axes[row_i, 0],
            flair[:, :, cz],
            gt_lbl[:, :, cz],
            title=f"{pid} ({role_lbl})\nAksiyal GT (WT={m_row['gt_wt_vol_cm3']:.1f} cm³)",
        )
        _overlay_mask(
            axes[row_i, 1],
            t1ce[:, cy, :],
            gt_lbl[:, cy, :],
            title=f"Koronal GT (y={cy})\n(TC={m_row['gt_tc_vol_cm3']:.1f} cm³)",
        )
        _overlay_mask(
            axes[row_i, 2],
            t1ce[cx, :, :],
            gt_lbl[cx, :, :],
            title=f"Sagital GT (x={cx})\n(ET={m_row['gt_et_vol_cm3']:.1f} cm³)",
        )

        model_cols = [
            ("unet3d", "3B U-Net"),
            ("attention_unet3d", "3B Att. U-Net"),
            ("segresnet3d", "3B SegResNet"),
        ]
        for c_off, (m_key, m_lbl) in enumerate(model_cols):
            pred_lbl = masks_by_model[m_key][pid]
            sc = per_pat[m_key][per_pat[m_key]["patient_id"] == pid].iloc[0]
            vol_cm3 = float((pred_lbl > 0).sum()) / 1000.0
            _overlay_mask(
                axes[row_i, 3 + c_off],
                flair[:, :, cz],
                pred_lbl[:, :, cz],
                title=f"{m_lbl}\nDice={sc['mean_dice']:.3f} | WT={vol_cm3:.1f} cm³",
            )

    legend_patches = [
        mpatches.Patch(color=COLOR_EDEMA, label="Peritümöral Ödem (ED)"),
        mpatches.Patch(color=COLOR_NCR, label="Nekrotik Çekirdek (NCR/NET)"),
        mpatches.Patch(color=COLOR_ET, label="Kontrast Tutan Tümör (ET)"),
    ]
    fig.legend(handles=legend_patches, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=True)
    fig.suptitle(
        "Çok Düzlemli (Aksiyal, Koronal, Sagital) Nitel Bölütleme ve Modeller Arası Görsel Karşılaştırma",
        fontsize=12.5,
        fontweight="bold",
        y=0.988,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03, hspace=0.40, wspace=0.08)
    out = config.FIGURES_DIR / "fig06_qualitative_multiplanar.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def _add_poly_mesh(ax, verts: np.ndarray, faces: np.ndarray, color: str, alpha: float, max_faces: int = 25000) -> None:
    if len(faces) > max_faces:
        idx = np.linspace(0, len(faces) - 1, max_faces, dtype=int)
        faces_sub = faces[idx]
    else:
        faces_sub = faces
    tris = verts[faces_sub]
    poly = Poly3DCollection(tris, facecolors=color, edgecolors=color, linewidths=0.05, alpha=alpha, shade=True)
    ax.add_collection3d(poly)


def _draw_bbox_3d(ax, mins_mm: np.ndarray, maxs_mm: np.ndarray) -> None:
    x0, y0, z0 = mins_mm
    x1, y1, z1 = maxs_mm
    edges = [
        ((x0, y0, z0), (x1, y0, z0)), ((x0, y1, z0), (x1, y1, z0)),
        ((x0, y0, z1), (x1, y0, z1)), ((x0, y1, z1), (x1, y1, z1)),
        ((x0, y0, z0), (x0, y1, z0)), ((x1, y0, z0), (x1, y1, z0)),
        ((x0, y0, z1), (x0, y1, z1)), ((x1, y0, z1), (x1, y1, z1)),
        ((x0, y0, z0), (x0, y0, z1)), ((x1, y0, z0), (x1, y0, z1)),
        ((x0, y1, z0), (x0, y1, z1)), ((x1, y1, z0), (x1, y1, z1)),
    ]
    for p1, p2 in edges:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color="#1B2631", linestyle="--", linewidth=0.9, alpha=0.8)


def make_fig07_3d_tumor_reconstruction(
    morph_df: pd.DataFrame,
    gt_cache: Dict[str, Tuple],
    rep_cases: List[Tuple[str, str]],
) -> None:
    """Figure 7: 3D Volumetric Tumor & Brain Marching Cubes Reconstruction + Morphometry Card."""
    fig = plt.figure(figsize=(16.0, 13.5))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.2, 1.2, 0.95], hspace=0.26, wspace=0.14)

    for row_i, (pid, role_lbl) in enumerate(rep_cases):
        brain_mask, _, zooms, _ = gt_cache[pid]
        pred_lbl = np.asarray(nib.load(str(config.PREDICTIONS_DIR / f"{pid}_pred.nii.gz")).dataobj, dtype=np.uint8)
        m_row = morph_df[morph_df["patient_id"] == pid].iloc[0]

        # Left 3D Panel: Translucent Brain Shell + Tumor Inside
        ax_b = fig.add_subplot(gs[row_i, 0], projection="3d")
        brain_mesh = _extract_mesh(brain_mask, spacing=zooms, step_size=4, smooth_sigma=1.2)
        if brain_mesh is not None:
            vb, fb = brain_mesh
            _add_poly_mesh(ax_b, vb, fb, color="#BDC3C7", alpha=0.14, max_faces=25000)
            ax_b.set_xlim(vb[:, 0].min(), vb[:, 0].max())
            ax_b.set_ylim(vb[:, 1].min(), vb[:, 1].max())
            ax_b.set_zlim(vb[:, 2].min(), vb[:, 2].max())

        for cls_id, col_hex, alf in [(1, COLOR_EDEMA, 0.35), (2, COLOR_NCR, 0.72), (3, COLOR_ET, 0.95)]:
            mesh = _extract_mesh(pred_lbl == cls_id, spacing=zooms, step_size=2, smooth_sigma=0.7)
            if mesh is not None:
                _add_poly_mesh(ax_b, mesh[0], mesh[1], color=col_hex, alpha=alf, max_faces=25000)

        ax_b.view_init(elev=22, azim=42)
        ax_b.set_xlabel("X (mm)", fontsize=8, labelpad=6)
        ax_b.set_ylabel("Y (mm)", fontsize=8, labelpad=6)
        ax_b.set_zlabel("Z (mm)", fontsize=8, labelpad=4)
        ax_b.tick_params(labelsize=7.5)
        ax_b.set_title(f"{pid} — Beyin İçi 3B Lokalizasyon", fontsize=10, fontweight="bold")

        # Middle 3D Panel: Zoomed Tumor Close-Up + 3D Bounding Box
        ax_t = fig.add_subplot(gs[row_i, 1], projection="3d")
        wt_coords = np.argwhere(pred_lbl > 0)
        if len(wt_coords) > 0:
            mins_mm = wt_coords.min(axis=0) * np.asarray(zooms)
            maxs_mm = (wt_coords.max(axis=0) + 1) * np.asarray(zooms)
            _draw_bbox_3d(ax_t, mins_mm, maxs_mm)
            for cls_id, col_hex, alf in [(1, COLOR_EDEMA, 0.28), (2, COLOR_NCR, 0.70), (3, COLOR_ET, 0.95)]:
                mesh = _extract_mesh(pred_lbl == cls_id, spacing=zooms, step_size=2, smooth_sigma=0.7)
                if mesh is not None:
                    _add_poly_mesh(ax_t, mesh[0], mesh[1], color=col_hex, alpha=alf, max_faces=25000)
            pad = 8.0
            ax_t.set_xlim(mins_mm[0] - pad, maxs_mm[0] + pad)
            ax_t.set_ylim(mins_mm[1] - pad, maxs_mm[1] + pad)
            ax_t.set_zlim(mins_mm[2] - pad, maxs_mm[2] + pad)

        ax_t.view_init(elev=24, azim=135)
        ax_t.set_xlabel("Mediolateral Lx (mm)", fontsize=8, labelpad=6)
        ax_t.set_ylabel("Anteroposterior Ly (mm)", fontsize=8, labelpad=6)
        ax_t.set_zlabel("Kraniokaudal Lz (mm)", fontsize=8, labelpad=4)
        ax_t.tick_params(labelsize=7.5)
        ax_t.set_title(f"{pid} — 3B Alt Bölgeler ve Sınırlayıcı Kutu", fontsize=10, fontweight="bold")

        # Right Panel: Clinical 3D Morphometry Summary Card
        ax_txt = fig.add_subplot(gs[row_i, 2])
        ax_txt.axis("off")
        card_text = (
            f"HASTA: {pid}\n"
            f"({role_lbl})\n"
            f"{'─' * 34}\n"
            f"Dice Skorları (Test):\n"
            f"  • WT={m_row['wt_dice']:.3f} | TC={m_row['tc_dice']:.3f} | ET={m_row['et_dice']:.3f}\n"
            f"Fiziksel Hacim (Tahmin / Uzman):\n"
            f"  • WT: {m_row['pred_wt_vol_cm3']:.2f} / {m_row['gt_wt_vol_cm3']:.2f} cm³\n"
            f"  • TC: {m_row['pred_tc_vol_cm3']:.2f} / {m_row['gt_tc_vol_cm3']:.2f} cm³\n"
            f"  • ET: {m_row['pred_et_vol_cm3']:.2f} / {m_row['gt_et_vol_cm3']:.2f} cm³\n"
            f"3B Fiziksel Boyut & Morfometri (WT):\n"
            f"  • 3B Kutu (Lx×Ly×Lz): {m_row['pred_wt_bbox_lx_mm']:.1f} × "
            f"{m_row['pred_wt_bbox_ly_mm']:.1f} × {m_row['pred_wt_bbox_lz_mm']:.1f} mm\n"
            f"  • Maks. 3B Feret Çapı: {m_row['pred_wt_feret_max_3d_mm']:.1f} mm\n"
            f"  • RANO 2B Aksiyal: {m_row['pred_wt_rano_d1_mm']:.1f} × {m_row['pred_wt_rano_d2_mm']:.1f} mm\n"
            f"  • Eşdeğer Küre Çapı: {m_row['pred_wt_equiv_diameter_mm']:.1f} mm\n"
            f"  • Yüzey Alanı: {m_row['pred_wt_surface_area_mm2']:.0f} mm²\n"
            f"  • Küresellik (Ψ): {m_row['pred_wt_sphericity']:.3f}\n"
            f"  • Beyin Hacim Oranı: %{m_row['pred_wt_tumor_brain_pct']:.2f}\n"
            f"  • Konum: {m_row['pred_wt_localization_tr']}"
        )
        ax_txt.text(
            0.03,
            0.96,
            card_text,
            va="top",
            ha="left",
            fontsize=8.6,
            family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#F8F9F9", edgecolor="#2C3E50", linewidth=1.2),
        )

    legend_patches = [
        mpatches.Patch(color="#AEB6BF", alpha=0.4, label="Beyin Korteks Yüzeyi"),
        mpatches.Patch(color=COLOR_EDEMA, alpha=0.6, label="Peritümöral Ödem (ED)"),
        mpatches.Patch(color=COLOR_NCR, alpha=0.8, label="Nekrotik Çekirdek (NCR/NET)"),
        mpatches.Patch(color=COLOR_ET, label="Kontrast Tutan Tümör (ET)"),
    ]
    fig.legend(handles=legend_patches, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=4, frameon=True)
    fig.suptitle(
        "Marching Cubes ile 3B Hacimsel Tümör Yeniden Yapılandırma ve Fiziksel Boyut Analizi",
        fontsize=13.0,
        fontweight="bold",
        y=0.995,
    )
    out = config.FIGURES_DIR / "fig07_3d_tumor_reconstruction.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name}")


def build_plotly_3d_figure(
    pred_lbl: np.ndarray,
    brain_mask: np.ndarray,
    zooms: Tuple[float, float, float],
    pid: str,
    morph_summary: Optional[Dict] = None,
) -> go.Figure:
    """Create interactive Plotly 3D Mesh3d figure with brain shell, tumor subregions, and 3D bbox."""
    traces = []

    brain_mesh = _extract_mesh(brain_mask, spacing=zooms, step_size=3, smooth_sigma=1.2)
    if brain_mesh is not None:
        vb, fb = brain_mesh
        traces.append(
            go.Mesh3d(
                x=vb[:, 0], y=vb[:, 1], z=vb[:, 2],
                i=fb[:, 0], j=fb[:, 1], k=fb[:, 2],
                color="#BFC9CA",
                opacity=0.10,
                name="Beyin Yüzeyi (Şeffaf)",
                showlegend=True,
                hoverinfo="skip",
            )
        )

    subregions = [
        (1, "Peritümöral Ödem (ED)", COLOR_EDEMA, 0.30, 1),
        (2, "Nekrotik Çekirdek (NCR/NET)", COLOR_NCR, 0.65, 1),
        (3, "Kontrast Tutan Tümör (ET)", COLOR_ET, 0.92, 1),
    ]
    for cls_id, label_tr, col_hex, op, step in subregions:
        mesh = _extract_mesh(pred_lbl == cls_id, spacing=zooms, step_size=step, smooth_sigma=0.7)
        if mesh is not None:
            v, f = mesh
            traces.append(
                go.Mesh3d(
                    x=v[:, 0], y=v[:, 1], z=v[:, 2],
                    i=f[:, 0], j=f[:, 1], k=f[:, 2],
                    color=col_hex,
                    opacity=op,
                    name=label_tr,
                    showlegend=True,
                    flatshading=False,
                    lighting=dict(ambient=0.55, diffuse=0.8, specular=0.35),
                )
            )

    # 3D Bounding Box Wireframe around Whole Tumor
    wt_coords = np.argwhere(pred_lbl > 0)
    if len(wt_coords) > 0:
        mins_mm = wt_coords.min(axis=0) * np.asarray(zooms)
        maxs_mm = (wt_coords.max(axis=0) + 1) * np.asarray(zooms)
        x0, y0, z0 = mins_mm
        x1, y1, z1 = maxs_mm
        bx = [x0, x1, x1, x0, x0, None, x0, x1, x1, x0, x0, None, x0, x0, None, x1, x1, None, x1, x1, None, x0, x0]
        by = [y0, y0, y1, y1, y0, None, y0, y0, y1, y1, y0, None, y0, y0, None, y0, y0, None, y1, y1, None, y1, y1]
        bz = [z0, z0, z0, z0, z0, None, z1, z1, z1, z1, z1, None, z0, z1, None, z0, z1, None, z0, z1, None, z0, z1]
        traces.append(
            go.Scatter3d(
                x=bx, y=by, z=bz,
                mode="lines",
                line=dict(color="#1C2833", width=3, dash="dash"),
                name=f"3B Sınırlayıcı Kutu ({x1-x0:.1f}×{y1-y0:.1f}×{z1-z0:.1f} mm)",
                showlegend=True,
            )
        )

    title_str = f"3B Tümör Yeniden Yapılandırma — {pid}"
    annotations = []
    if morph_summary is not None:
        wt_m = morph_summary
        annot_txt = (
            f"<b>{pid} Klinik 3B Ölçümler</b><br>"
            f"WT Hacmi: {wt_m['pred_wt_vol_cm3']:.2f} cm³ (Gerçek: {wt_m['gt_wt_vol_cm3']:.2f} cm³)<br>"
            f"TC Hacmi: {wt_m['pred_tc_vol_cm3']:.2f} cm³ | ET Hacmi: {wt_m['pred_et_vol_cm3']:.2f} cm³<br>"
            f"3B Boyut: {wt_m['pred_wt_bbox_lx_mm']:.1f} × {wt_m['pred_wt_bbox_ly_mm']:.1f} × {wt_m['pred_wt_bbox_lz_mm']:.1f} mm<br>"
            f"Maks. 3B Çap: {wt_m['pred_wt_feret_max_3d_mm']:.1f} mm | RANO: {wt_m['pred_wt_rano_d1_mm']:.1f}×{wt_m['pred_wt_rano_d2_mm']:.1f} mm<br>"
            f"Yüzey Alanı: {wt_m['pred_wt_surface_area_mm2']:.0f} mm² | Küresellik: {wt_m['pred_wt_sphericity']:.3f}"
        )
        annotations.append(
            dict(
                text=annot_txt,
                x=0.01, y=0.98, xref="paper", yref="paper",
                showarrow=False, align="left",
                bgcolor="rgba(255,255,255,0.88)", bordercolor="#2C3E50", borderwidth=1,
                font=dict(size=11, color="#1C2833"),
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=title_str, x=0.5, font=dict(size=16)),
        scene=dict(
            xaxis_title="X / Mediolateral (mm)",
            yaxis_title="Y / Anteroposterior (mm)",
            zaxis_title="Z / Kraniokaudal (mm)",
            aspectmode="data",
            bgcolor="#F8F9FA",
        ),
        legend=dict(x=0.72, y=0.96, bgcolor="rgba(255,255,255,0.85)", bordercolor="#BDC3C7", borderwidth=1),
        annotations=annotations,
        margin=dict(l=0, r=0, t=48, b=0),
        height=720,
    )
    return fig


def export_interactive_html_and_stl(
    morph_df: pd.DataFrame,
    gt_cache: Dict[str, Tuple],
    rep_cases: List[Tuple[str, str]],
) -> None:
    """Export 8 standalone interactive Plotly 3D HTML viewers + index.html, and STL meshes for 5 patients."""
    config.INTERACTIVE_3D_DIR.mkdir(parents=True, exist_ok=True)
    config.MESHES_STL_DIR.mkdir(parents=True, exist_ok=True)

    df_s = morph_df.sort_values("gt_wt_vol_cm3", ascending=False).reset_index(drop=True)
    extra_pids = [
        str(df_s.iloc[0]["patient_id"]),                                                     # Largest WT
        str(df_s.iloc[-1]["patient_id"]),                                                    # Smallest WT
        str(morph_df.sort_values("gt_et_vol_cm3", ascending=False).iloc[0]["patient_id"]),   # Largest ET
        str(morph_df.sort_values("gt_wt_sphericity", ascending=True).iloc[0]["patient_id"]), # Lowest sphericity
        str(morph_df.sort_values("gt_wt_sphericity", ascending=False).iloc[0]["patient_id"]),# Highest sphericity
        str(df_s.iloc[len(df_s) // 4]["patient_id"]),
        str(df_s.iloc[len(df_s) // 2]["patient_id"]),
        str(df_s.iloc[(3 * len(df_s)) // 4]["patient_id"]),
        str(df_s.iloc[2]["patient_id"]),
        str(df_s.iloc[-2]["patient_id"]),
    ]
    selected_pids: List[str] = [p for p, _ in rep_cases]
    for p in extra_pids:
        if p not in selected_pids:
            selected_pids.append(p)
        if len(selected_pids) >= 8:
            break

    html_links = []
    for idx, pid in enumerate(selected_pids):
        brain_mask, _, zooms, _ = gt_cache[pid]
        pred_lbl = np.asarray(nib.load(str(config.PREDICTIONS_DIR / f"{pid}_pred.nii.gz")).dataobj, dtype=np.uint8)
        m_row = morph_df[morph_df["patient_id"] == pid].iloc[0].to_dict()

        fig3d = build_plotly_3d_figure(pred_lbl, brain_mask, zooms, pid, morph_summary=m_row)
        html_path = config.INTERACTIVE_3D_DIR / f"{pid}_3d_viewer.html"
        fig3d.write_html(str(html_path), include_plotlyjs=True, full_html=True)
        html_links.append((pid, html_path.name, m_row))

        # Export STL meshes for first 5 patients
        if idx < 5:
            stl_regions = [
                ("brain", brain_mask, 3, 1.2),
                ("wt", pred_lbl > 0, 1, 0.7),
                ("edema", pred_lbl == 1, 1, 0.7),
                ("ncr_net", pred_lbl == 2, 1, 0.7),
                ("et", pred_lbl == 3, 1, 0.7),
            ]
            for rname, rmask, step, sig in stl_regions:
                mesh_res = _extract_mesh(rmask, spacing=zooms, step_size=step, smooth_sigma=sig)
                if mesh_res is not None:
                    v, f = mesh_res
                    tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
                    tm.export(str(config.MESHES_STL_DIR / f"{pid}_{rname}.stl"))

    # Create clean index.html portal
    rows_html = "\n".join(
        f"<tr><td><b>{pid}</b></td>"
        f"<td>{m['pred_wt_vol_cm3']:.2f} cm³</td>"
        f"<td>{m['pred_tc_vol_cm3']:.2f} cm³</td>"
        f"<td>{m['pred_et_vol_cm3']:.2f} cm³</td>"
        f"<td>{m['pred_wt_bbox_lx_mm']:.1f} × {m['pred_wt_bbox_ly_mm']:.1f} × {m['pred_wt_bbox_lz_mm']:.1f} mm</td>"
        f"<td>{m['pred_wt_feret_max_3d_mm']:.1f} mm</td>"
        f"<td>{m['mean_dice']:.3f}</td>"
        f"<td><a href='{fname}' target='_blank'>3B İnteraktif Görüntüle</a></td></tr>"
        for pid, fname, m in html_links
    )
    index_html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>3B Beyin Tümörü İnteraktif Görselleştirme Portali</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 32px; background: #f5f7fa; color: #1c2833; }}
  h1 {{ color: #1b4f72; }}
  table {{ border-collapse: collapse; width: 100%; background: white; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  th, td {{ border: 1px solid #d5dbdb; padding: 10px 12px; text-align: left; }}
  th {{ background: #1b4f72; color: white; }}
  tr:nth-child(even) {{ background: #f8f9f9; }}
  a {{ color: #c0392b; font-weight: bold; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
  <h1>3B Beyin Tümörü MRG Bölütleme ve Hacimsel Morfometri — Etkileşimli 3B Portali</h1>
  <p>Batman Üniversitesi Lisansüstü Eğitim Enstitüsü — Derin Öğrenme ve Sinir Ağları Final Projesi</p>
  <table>
    <thead>
      <tr>
        <th>Hasta ID</th><th>WT Hacmi</th><th>TC Hacmi</th><th>ET Hacmi</th>
        <th>3B Kutu (Lx×Ly×Lz)</th><th>Maks. 3B Feret Çapı</th><th>Ortalama Dice</th><th>3B Görüntüleyici</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
</body>
</html>"""
    (config.INTERACTIVE_3D_DIR / "index.html").write_text(index_html, encoding="utf-8")
    print(f"Exported {len(html_links)} interactive 3D HTML viewers + index.html and 5-patient STL meshes.")


def main() -> None:
    import torch

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    splits_df = pd.read_csv(config.SPLITS_PATH)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    summary_df = pd.read_csv(config.METRICS_DIR / "test_summary_comparison.csv")
    morph_df = pd.read_csv(config.METRICS_DIR / "test_3d_morphometry_gt_vs_pred.csv")
    agreement = json.loads((config.METRICS_DIR / "volumetric_agreement_stats.json").read_text(encoding="utf-8"))
    val_sel = json.loads((config.METRICS_DIR / "val_postproc_ensemble_selection.json").read_text(encoding="utf-8"))
    use_pp = bool(val_sel.get("use_postproc", True))

    print("Generating Figures 1-5...")
    make_fig01_dataset_eda(splits_df, morph_df)
    make_fig02_pipeline_architecture()
    make_fig03_training_curves()
    make_fig04_model_comparison(summary_df)
    make_fig05_volumetric_agreement(morph_df, agreement)

    rep_cases = select_representative_patients(morph_df)
    rep_pids = [p for p, _ in rep_cases]
    print(f"Representative test cases for qualitative & 3D figures: {rep_cases}")

    # Load GT for test cases
    gt_cache = {str(r["patient_id"]): load_native_patient_gt(r) for _, r in test_df.iterrows()}

    # Compute native masks for the 3 representative cases across all 3 models for Fig 6
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rep_test_df = test_df[test_df["patient_id"].isin(rep_pids)].reset_index(drop=True)
    masks_by_model: Dict[str, Dict[str, np.ndarray]] = {}
    for m_name in config.MODEL_NAMES:
        probs_d, _, _ = collect_split_native_probs(m_name, rep_test_df, device)
        masks_by_model[m_name] = {}
        for pid in rep_pids:
            brain_mask, _, zooms, _ = gt_cache[pid]
            lbl = regions_to_disjoint_labels(probs_d[pid])
            lbl[~brain_mask] = 0
            if use_pp:
                lbl = postprocess_3d_mask(lbl, zooms=zooms)
            masks_by_model[m_name][pid] = lbl

    print("Generating Figures 6-7, STL meshes, and Interactive 3D HTML Viewers...")
    make_fig06_qualitative_multiplanar(splits_df, morph_df, masks_by_model, gt_cache, rep_cases)
    make_fig07_3d_tumor_reconstruction(morph_df, gt_cache, rep_cases)
    export_interactive_html_and_stl(morph_df, gt_cache, rep_cases)
    print("Visualization suite complete!")


if __name__ == "__main__":
    main()
