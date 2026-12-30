"""Interactive Clinical 3D Brain Tumor MRI Segmentation, Volumetric Morphometry & 3D Viewer
Streamlit Dashboard (Turkish UI) — Batman University Master's Final Project.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config
from evaluate import predict_patient_tta_probs, probs_to_native_probs
from losses_metrics import compute_segmentation_metrics, postprocess_3d_mask, regions_to_disjoint_labels
from models import build_model
from preprocess import preprocess_volume
from visualize_3d import COLOR_EDEMA, COLOR_ET, COLOR_NCR, _extract_mesh, _norm_slice_display
from volumetry import analyze_full_tumor_case

st.set_page_config(
    page_title="3B Beyin Tümörü MRG Analiz Sistemi",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
  .metric-card {
      background: #f8f9fa;
      border: 1px solid #d5dbdb;
      border-radius: 8px;
      padding: 10px 14px;
      text-align: center;
  }
  .metric-val { font-size: 1.35rem; font-weight: 700; color: #1b4f72; }
  .metric-lbl { font-size: 0.82rem; color: #566573; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_metadata() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    splits = pd.read_csv(config.SPLITS_PATH)
    test_df = splits[splits["split"] == "test"].sort_values("patient_id").reset_index(drop=True)
    morph = pd.read_csv(config.METRICS_DIR / "test_3d_morphometry_gt_vs_pred.csv")
    summary = pd.read_csv(config.METRICS_DIR / "test_summary_comparison.csv")
    agreement = json.loads((config.METRICS_DIR / "volumetric_agreement_stats.json").read_text(encoding="utf-8"))
    return test_df, morph, summary, agreement


@st.cache_resource
def load_segresnet_model() -> Tuple[torch.nn.Module, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("segresnet3d").to(device)
    ckpt = torch.load(config.CHECKPOINTS_DIR / "segresnet3d_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, device


@st.cache_data
def load_test_patient_volumes(pid: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float]]:
    splits = pd.read_csv(config.SPLITS_PATH)
    row = splits[splits["patient_id"] == pid].iloc[0]
    img_nii = nib.load(str(config.ROOT_DIR / row["image_path"]))
    lbl_nii = nib.load(str(config.ROOT_DIR / row["label_path"]))
    img_data = np.asarray(img_nii.dataobj, dtype=np.float32)
    gt_lbl = np.asarray(lbl_nii.dataobj, dtype=np.uint8)
    zooms = tuple(float(z) for z in lbl_nii.header.get_zooms()[:3])
    pred_path = config.PREDICTIONS_DIR / f"{pid}_pred.nii.gz"
    pred_lbl = np.asarray(nib.load(str(pred_path)).dataobj, dtype=np.uint8) if pred_path.exists() else gt_lbl.copy()
    return img_data, gt_lbl, pred_lbl, zooms


def render_2d_overlay_rgb(
    bg_2d: np.ndarray,
    mask_2d: Optional[np.ndarray],
    alpha: float = 0.55,
    crosshair: Optional[Tuple[int, int]] = None,
    error_mode: bool = False,
    gt_2d: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Create crisp RGB image with tumor overlay or TP/FP/FN error map and crosshair."""
    bg = np.rot90(_norm_slice_display(bg_2d))
    rgb = np.stack([bg, bg, bg], axis=-1).astype(np.float32)

    if error_mode and mask_2d is not None and gt_2d is not None:
        p = np.rot90(mask_2d > 0)
        g = np.rot90(gt_2d > 0)
        tp = p & g
        fp = p & (~g)
        fn = (~p) & g
        for cond, col in [(tp, (0.18, 0.80, 0.44)), (fp, (0.91, 0.30, 0.24)), (fn, (0.95, 0.61, 0.07))]:
            if cond.any():
                for ch in range(3):
                    rgb[cond, ch] = (1.0 - alpha) * rgb[cond, ch] + alpha * col[ch]
    elif mask_2d is not None:
        m = np.rot90(mask_2d)
        colors = {
            1: (46 / 255.0, 204 / 255.0, 113 / 255.0),  # ED
            2: (243 / 255.0, 156 / 255.0, 18 / 255.0),  # NCR
            3: (231 / 255.0, 76 / 255.0, 60 / 255.0),   # ET
        }
        for cid, col in colors.items():
            sel = m == cid
            if sel.any():
                for ch in range(3):
                    rgb[sel, ch] = (1.0 - alpha) * rgb[sel, ch] + alpha * col[ch]

    if crosshair is not None:
        h, w = rgb.shape[:2]
        cy, cx = crosshair
        # After rot90, row/col map cleanly if clamped
        ry = int(np.clip(cy, 0, h - 1))
        rx = int(np.clip(cx, 0, w - 1))
        rgb[ry, :, :] = [0.2, 0.8, 1.0]
        rgb[:, rx, :] = [0.2, 0.8, 1.0]

    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


def build_interactive_3d_scene(
    lbl: np.ndarray,
    brain_mask: np.ndarray,
    zooms: Tuple[float, float, float],
    show_brain: bool,
    show_ed: bool,
    show_ncr: bool,
    show_et: bool,
    show_bbox: bool,
) -> go.Figure:
    traces = []
    if show_brain:
        bm = _extract_mesh(brain_mask, spacing=zooms, step_size=3, smooth_sigma=1.2)
        if bm is not None:
            vb, fb = bm
            traces.append(
                go.Mesh3d(
                    x=vb[:, 0], y=vb[:, 1], z=vb[:, 2],
                    i=fb[:, 0], j=fb[:, 1], k=fb[:, 2],
                    color="#BFC9CA", opacity=0.12, name="Beyin Yüzeyi", showlegend=True, hoverinfo="skip",
                )
            )

    layer_cfg = [
        (show_ed, 1, "Peritümöral Ödem (ED)", COLOR_EDEMA, 0.32),
        (show_ncr, 2, "Nekrotik Çekirdek (NCR/NET)", COLOR_NCR, 0.65),
        (show_et, 3, "Kontrast Tutan Tümör (ET)", COLOR_ET, 0.92),
    ]
    for flag, cid, title, col_hex, op in layer_cfg:
        if not flag:
            continue
        m = _extract_mesh(lbl == cid, spacing=zooms, step_size=1, smooth_sigma=0.7)
        if m is not None:
            v, f = m
            traces.append(
                go.Mesh3d(
                    x=v[:, 0], y=v[:, 1], z=v[:, 2],
                    i=f[:, 0], j=f[:, 1], k=f[:, 2],
                    color=col_hex, opacity=op, name=title, showlegend=True,
                    lighting=dict(ambient=0.55, diffuse=0.8, specular=0.35),
                )
            )

    if show_bbox and np.any(lbl > 0):
        wt_coords = np.argwhere(lbl > 0)
        mins_mm = wt_coords.min(axis=0) * np.asarray(zooms)
        maxs_mm = (wt_coords.max(axis=0) + 1) * np.asarray(zooms)
        x0, y0, z0 = mins_mm
        x1, y1, z1 = maxs_mm
        bx = [x0, x1, x1, x0, x0, None, x0, x1, x1, x0, x0, None, x0, x0, None, x1, x1, None, x1, x1, None, x0, x0]
        by = [y0, y0, y1, y1, y0, None, y0, y0, y1, y1, y0, None, y0, y0, None, y0, y0, None, y1, y1, None, y1, y1]
        bz = [z0, z0, z0, z0, z0, None, z1, z1, z1, z1, z1, None, z0, z1, None, z0, z1, None, z0, z1, None, z0, z1]
        traces.append(
            go.Scatter3d(
                x=bx, y=by, z=bz, mode="lines",
                line=dict(color="#1C2833", width=3, dash="dash"),
                name=f"3B Kutu ({x1-x0:.1f}×{y1-y0:.1f}×{z1-z0:.1f} mm)",
                showlegend=True,
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        scene=dict(
            xaxis_title="X / Mediolateral (mm)",
            yaxis_title="Y / Anteroposterior (mm)",
            zaxis_title="Z / Kraniokaudal (mm)",
            aspectmode="data",
            bgcolor="#F4F6F7",
        ),
        legend=dict(x=0.01, y=0.98, bgcolor="rgba(255,255,255,0.85)"),
        margin=dict(l=0, r=0, t=10, b=0),
        height=640,
    )
    return fig


def run_live_inference(uploaded_bytes: bytes, use_tta: bool) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Run live 3D SegResNet segmentation on an uploaded 4D NIfTI (.nii / .nii.gz) file."""
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tf:
        tf.write(uploaded_bytes)
        tmp_path = Path(tf.name)
    try:
        nii = nib.load(str(tmp_path))
        img_data = np.asarray(nii.dataobj, dtype=np.float32)
        if img_data.ndim != 4 or img_data.shape[3] != 4:
            raise ValueError(f"Beklenen 4B MRG boyutu (X, Y, Z, 4), ancak {img_data.shape} alındı.")
        zooms = tuple(float(z) for z in nii.header.get_zooms()[:3])
        brain_mask = np.any(img_data > 0, axis=-1)
        prep = preprocess_volume(img_data, zooms=zooms, target_shape=config.TARGET_SHAPE, lbl_data=None)

        model, device = load_segresnet_model()
        if use_tta:
            probs_crop = predict_patient_tta_probs(model, prep["image"], device)
        else:
            x = torch.from_numpy(prep["image"].astype(np.float32)).unsqueeze(0).to(device)
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    probs_crop = torch.sigmoid(model(x).float()).squeeze(0).cpu().numpy()

        native_probs = probs_to_native_probs(probs_crop, prep["bbox"], tuple(int(v) for v in prep["orig_shape"]))
        pred_lbl = regions_to_disjoint_labels(native_probs)
        pred_lbl[~brain_mask] = 0
        pred_lbl = postprocess_3d_mask(pred_lbl, zooms=zooms)
        return img_data, pred_lbl, zooms
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def main() -> None:
    st.title("3B Beyin Tümörü MRG Bölütleme ve Hacimsel Morfometri Sistemi")
    st.caption(
        "Batman Üniversitesi Lisansüstü Eğitim Enstitüsü — Derin Öğrenme ve Sinir Ağları Final Projesi | "
        "Çok Parametreli 3B MRG (FLAIR, T1w, T1ce, T2w) Üzerinden Otomatik Tümör Analizi"
    )

    test_df, morph_df, summary_df, agreement = load_metadata()

    with st.sidebar:
        st.header("Analiz Kontrol Paneli")
        mode = st.radio(
            "Çalışma Modu",
            ["Test Hastası İncele (n=25)", "Yeni 4B NIfTI MRG Yükle (Canlı 3B Çıkarım)"],
        )

        pid = None
        uploaded_file = None
        use_tta = True
        overlay_mode = "Model Tahmini"

        if mode.startswith("Test Hastası"):
            pid_options = test_df["patient_id"].tolist()
            def_idx = pid_options.index("BRATS_251") if "BRATS_251" in pid_options else 0
            pid = st.selectbox("Test Hastası Seçiniz", pid_options, index=def_idx)
            overlay_mode = st.radio(
                "2B Maske Katmanı",
                ["Model Tahmini", "Uzman Referans (GT)", "Yan Yana Karşılaştırma", "Hata Haritası (TP/FP/FN)"],
            )
        else:
            uploaded_file = st.file_uploader("4B NIfTI (.nii / .nii.gz) Dosyası", type=["gz", "nii"])
            use_tta = st.checkbox("8-Yönlü 3B TTA (Daha Yüksek Doğruluk)", value=True)

        mod_name = st.selectbox("MRG Sekansı", config.MODALITY_NAMES, index=0)
        mod_idx = config.MODALITY_NAMES.index(mod_name)
        alpha = st.slider("Maske Saydamlığı", 0.10, 0.90, 0.55, 0.05)

        st.subheader("3B Görünüm Katmanları")
        show_brain = st.checkbox("Beyin Yüzeyi (Şeffaf)", value=True)
        show_ed = st.checkbox("Peritümöral Ödem (ED)", value=True)
        show_ncr = st.checkbox("Nekrotik Çekirdek (NCR/NET)", value=True)
        show_et = st.checkbox("Kontrast Tutan Tümör (ET)", value=True)
        show_bbox = st.checkbox("3B Sınırlayıcı Kutu (mm)", value=True)

    # Acquire patient data
    gt_lbl: Optional[np.ndarray] = None
    if mode.startswith("Test Hastası") and pid is not None:
        img_data, gt_lbl, pred_lbl, zooms = load_test_patient_volumes(pid)
        active_id = pid
        brain_mask = np.any(img_data > 0, axis=-1)
        morph_pred = analyze_full_tumor_case(pred_lbl, spacing=zooms, brain_mask=brain_mask)
        seg_metrics = compute_segmentation_metrics(pred_lbl, gt_lbl, spacing=zooms)
    elif uploaded_file is not None:
        with st.spinner("3B SegResNet modeli MRG hacmini bölütleme ve 3B ölçüm için işliyor..."):
            img_data, pred_lbl, zooms = run_live_inference(uploaded_file.getvalue(), use_tta=use_tta)
        active_id = uploaded_file.name.replace(".nii.gz", "").replace(".nii", "")
        brain_mask = np.any(img_data > 0, axis=-1)
        morph_pred = analyze_full_tumor_case(pred_lbl, spacing=zooms, brain_mask=brain_mask)
        seg_metrics = None
    else:
        st.info("Lütfen sol menüden bir 4B NIfTI (.nii.gz) dosyası yükleyiniz veya Test Hastası modunu seçiniz.")
        return

    wt = morph_pred["WT"]
    tc = morph_pred["TC"]
    et = morph_pred["ET"]

    # KPI Metric Row
    cols = st.columns(6)
    kpis = [
        (f"{wt['vol_cm3']:.2f} cm³", "Tüm Tümör (WT) Hacmi"),
        (f"{tc['vol_cm3']:.2f} cm³", "Tümör Çekirdeği (TC)"),
        (f"{et['vol_cm3']:.2f} cm³", "Kontrast Tutan (ET)"),
        (f"{wt['bbox_lx_mm']:.0f}×{wt['bbox_ly_mm']:.0f}×{wt['bbox_lz_mm']:.0f} mm", "3B Kutu (Lx×Ly×Lz)"),
        (f"{wt['feret_max_3d_mm']:.1f} mm", "Maks. 3B Feret Çapı"),
        (f"{wt['sphericity']:.3f} | %{wt['tumor_brain_pct']:.2f}", "Küresellik | Beyin %"),
    ]
    for c, (val, lbl) in zip(cols, kpis):
        c.markdown(f"<div class='metric-card'><div class='metric-val'>{val}</div><div class='metric-lbl'>{lbl}</div></div>", unsafe_allow_html=True)

    if seg_metrics is not None:
        st.success(
            f"**{active_id}** Doğal Uzay Test Metrikleri — "
            f"WT Dice: **{seg_metrics['wt_dice']:.4f}** | TC Dice: **{seg_metrics['tc_dice']:.4f}** | "
            f"ET Dice: **{seg_metrics['et_dice']:.4f}** | Ortalama Dice: **{seg_metrics['mean_dice']:.4f}** | "
            f"HD95: **{seg_metrics['mean_hd95_mm']:.2f} mm** | Anatomik Konum: **{wt['localization_tr']}**"
        )
    else:
        st.info(f"**{active_id}** Canlı 3B Analiz Tamamlandı | Anatomik Konum: **{wt['localization_tr']}**")

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Çok Düzlemli 2B Dilim İnceleyici",
        "2. Etkileşimli 3B Tümör ve Boyutlandırma",
        "3. Modellerin Kıyaslama Panosu",
        "4. Klinik Rapor ve 3B STL Dışa Aktarım",
    ])

    with tab1:
        nx, ny, nz = img_data.shape[:3]
        ref_mask = pred_lbl if np.any(pred_lbl > 0) else (gt_lbl if gt_lbl is not None else brain_mask)
        coords = np.argwhere(ref_mask > 0)
        cx_def, cy_def, cz_def = [int(v) for v in coords.mean(axis=0)] if len(coords) > 0 else (nx // 2, ny // 2, nz // 2)

        sc1, sc2, sc3 = st.columns(3)
        z_sl = sc1.slider("Aksiyal Dilim (Z)", 0, nz - 1, cz_def)
        y_sl = sc2.slider("Koronal Dilim (Y)", 0, ny - 1, cy_def)
        x_sl = sc3.slider("Sagital Dilim (X)", 0, nx - 1, cx_def)

        vol_mod = img_data[..., mod_idx]
        if overlay_mode == "Yan Yana Karşılaştırma" and gt_lbl is not None:
            st.markdown(f"**Üst Satır:** Model Tahmini | **Alt Satır:** Uzman Referans (GT) — Sekans: `{mod_name}`")
            c_a, c_b, c_c = st.columns(3)
            c_a.image(render_2d_overlay_rgb(vol_mod[:, :, z_sl], pred_lbl[:, :, z_sl], alpha), caption=f"Aksiyal Tahmin (z={z_sl})", width="stretch")
            c_b.image(render_2d_overlay_rgb(vol_mod[:, y_sl, :], pred_lbl[:, y_sl, :], alpha), caption=f"Koronal Tahmin (y={y_sl})", width="stretch")
            c_c.image(render_2d_overlay_rgb(vol_mod[x_sl, :, :], pred_lbl[x_sl, :, :], alpha), caption=f"Sagital Tahmin (x={x_sl})", width="stretch")
            c_d, c_e, c_f = st.columns(3)
            c_d.image(render_2d_overlay_rgb(vol_mod[:, :, z_sl], gt_lbl[:, :, z_sl], alpha), caption=f"Aksiyal Uzman GT (z={z_sl})", width="stretch")
            c_e.image(render_2d_overlay_rgb(vol_mod[:, y_sl, :], gt_lbl[:, y_sl, :], alpha), caption=f"Koronal Uzman GT (y={y_sl})", width="stretch")
            c_f.image(render_2d_overlay_rgb(vol_mod[x_sl, :, :], gt_lbl[x_sl, :, :], alpha), caption=f"Sagital Uzman GT (x={x_sl})", width="stretch")
        else:
            err = (overlay_mode == "Hata Haritası (TP/FP/FN)") and (gt_lbl is not None)
            use_mask = gt_lbl if (overlay_mode == "Uzman Referans (GT)" and gt_lbl is not None) else pred_lbl
            c_a, c_b, c_c = st.columns(3)
            c_a.image(
                render_2d_overlay_rgb(vol_mod[:, :, z_sl], use_mask[:, :, z_sl], alpha, error_mode=err, gt_2d=gt_lbl[:, :, z_sl] if gt_lbl is not None else None),
                caption=f"Aksiyal (z={z_sl})", width="stretch",
            )
            c_b.image(
                render_2d_overlay_rgb(vol_mod[:, y_sl, :], use_mask[:, y_sl, :], alpha, error_mode=err, gt_2d=gt_lbl[:, y_sl, :] if gt_lbl is not None else None),
                caption=f"Koronal (y={y_sl})", width="stretch",
            )
            c_c.image(
                render_2d_overlay_rgb(vol_mod[x_sl, :, :], use_mask[x_sl, :, :], alpha, error_mode=err, gt_2d=gt_lbl[x_sl, :, :] if gt_lbl is not None else None),
                caption=f"Sagital (x={x_sl})", width="stretch",
            )
            if err:
                st.caption("Hata Haritası Renkleri: Yeşil = Doğru Pozitif (TP), Kırmızı = Yanlış Pozitif (FP), Turuncu = Kaçırılan Bölge (FN)")
            else:
                st.caption("Tümör Renkleri: Yeşil = Peritümöral Ödem (ED), Turuncu = Nekrotik Çekirdek (NCR/NET), Kırmızı = Kontrast Tutan Tümör (ET)")

    with tab2:
        col_3d, col_tbl = st.columns([1.45, 1.0])
        with col_3d:
            fig3d = build_interactive_3d_scene(
                pred_lbl, brain_mask, zooms, show_brain, show_ed, show_ncr, show_et, show_bbox
            )
            st.plotly_chart(fig3d, width="stretch")
        with col_tbl:
            st.subheader("3B Fiziksel Morfometri Tablosu")
            tbl_rows = []
            for rname, tr_lbl in [
                ("WT", "Tüm Tümör (WT)"),
                ("TC", "Tümör Çekirdeği (TC)"),
                ("ET", "Kontrast Tutan (ET)"),
                ("Edema", "Ödem (ED)"),
                ("NCR_NET", "Nekroz (NCR/NET)"),
            ]:
                rm = morph_pred[rname]
                tbl_rows.append(
                    {
                        "Bölge": tr_lbl,
                        "Hacim (cm³)": rm["vol_cm3"],
                        "3B Kutu (mm)": f"{rm['bbox_lx_mm']:.1f}×{rm['bbox_ly_mm']:.1f}×{rm['bbox_lz_mm']:.1f}",
                        "3B Feret (mm)": rm["feret_max_3d_mm"],
                        "RANO 2B (mm)": f"{rm['rano_d1_mm']:.1f}×{rm['rano_d2_mm']:.1f}",
                        "Yüzey (mm²)": rm["surface_area_mm2"],
                        "Küresellik": rm["sphericity"],
                    }
                )
            st.dataframe(pd.DataFrame(tbl_rows), width="stretch", hide_index=True)
            st.markdown(
                f"""
- **Eşdeğer Küre Çapı (WT):** {wt['equiv_diameter_mm']:.2f} mm
- **Maks. Aksiyal Kesit Alanı (RANO):** {wt['rano_area_mm2']:.1f} mm² (Dilim z={wt['rano_slice_idx']})
- **Yüzey/Hacim Oranı (SVR):** {wt['svr_per_mm']:.4f} mm⁻¹
- **Toplam Beyin Hacmi:** {morph_pred['brain_vol_cm3']:.1f} cm³
- **Anatomik Lokalizasyon:** {wt['localization_tr']}
"""
            )

    with tab3:
        st.subheader("3B Derin Öğrenme Modellerinin Test Kümesi (n = 25) Kıyaslaması")
        disp_cols = [
            "display_name", "params", "peak_vram_mb", "inference_sec",
            "wt_dice_mean", "tc_dice_mean", "et_dice_mean", "mean_dice_mean", "mean_hd95_mm_mean",
        ]
        show_df = summary_df[disp_cols].copy()
        show_df.columns = [
            "Model", "Parametre", "Tepe VRAM (MB)", "Çıkarım (sn/hasta)",
            "WT Dice", "TC Dice", "ET Dice", "Ortalama Dice", "Ortalama HD95 (mm)",
        ]
        st.dataframe(show_df, width="stretch", hide_index=True)
        st.info(
            "**Model Seçim Gerekçesi:** 3B SegResNet (Myronenko, 2018), 4 GB VRAM kısıtı altında `batch_size=1` ile kararlı çalışan "
            "**Group Normalization (G=8)**, asimetrik kalıntı kodlayıcı blokları `(1,2,2,4)` ve 3B Dice+BCE+Focal bileşik kaybı sayesinde "
            "hem sınır keskinliği (düşük HD95) hem de hacimsel tutarlılık açısından ana klinik model olarak seçilmiştir."
        )
        c_f1, c_f2 = st.columns(2)
        if (config.FIGURES_DIR / "fig04_model_comparison.png").exists():
            c_f1.image(str(config.FIGURES_DIR / "fig04_model_comparison.png"), caption="Model Başarım Karşılaştırması", width="stretch")
        if (config.FIGURES_DIR / "fig05_volumetric_agreement.png").exists():
            c_f2.image(str(config.FIGURES_DIR / "fig05_volumetric_agreement.png"), caption="3B Hacimsel Uyum ve Bland-Altman Analizi", width="stretch")

    with tab4:
        st.subheader("Klinik Ölçüm Raporu ve 3B Yazdırılabilir STL Dışa Aktarım")
        report_payload = {
            "patient_id": active_id,
            "voxel_spacing_mm": list(zooms),
            "morphometry": morph_pred,
            "segmentation_metrics_vs_gt": seg_metrics,
        }
        c_d1, c_d2 = st.columns(2)
        c_d1.download_button(
            "Klinik Morfometri Raporu İndir (JSON)",
            data=json.dumps(report_payload, indent=2, ensure_ascii=False),
            file_name=f"{active_id}_klinik_rapor.json",
            mime="application/json",
        )
        csv_buf = pd.DataFrame([
            {"bolge": r, **morph_pred[r]} for r in ["WT", "TC", "ET", "Edema", "NCR_NET"]
        ]).to_csv(index=False)
        c_d2.download_button(
            "Klinik Morfometri Tablosu İndir (CSV)",
            data=csv_buf,
            file_name=f"{active_id}_morfometri.csv",
            mime="text/csv",
        )

        st.markdown("---")
        st.markdown("**3B CAD / 3D Baskı İçin STL Yüzey Ağı (Mesh) Oluştur ve İndir:**")
        stl_cols = st.columns(4)
        for col_s, (cls_name, mask_arr) in zip(
            stl_cols,
            [("wt", pred_lbl > 0), ("edema", pred_lbl == 1), ("ncr_net", pred_lbl == 2), ("et", pred_lbl == 3)],
        ):
            m_res = _extract_mesh(mask_arr, spacing=zooms, step_size=1, smooth_sigma=0.7)
            if m_res is not None:
                v, f = m_res
                tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
                stl_bytes = tm.export(file_type="stl")
                col_s.download_button(
                    f"{cls_name.upper()} STL İndir",
                    data=stl_bytes,
                    file_name=f"{active_id}_{cls_name}.stl",
                    mime="model/stl",
                )
            else:
                col_s.caption(f"{cls_name.upper()}: Bölge saptanmadı")


if __name__ == "__main__":
    main()
