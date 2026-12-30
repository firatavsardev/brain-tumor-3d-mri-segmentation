"""NeuroVol 3D — Modern Clinical Web Platform Backend (Starlette ASGI + Uvicorn).

Serves the custom clinical web UI (web/), offline Plotly.min.js, live 2D multi-planar
MRI slices, interactive 3D Marching Cubes WebGL meshes, binary STL & clinical report
exports, scientific benchmark JSON, thesis PDF/DOCX, and real-time GPU 3D SegResNet
inference on uploaded 4D NIfTI volumes.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import io
import json
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import plotly
import torch
import trimesh
from PIL import Image
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
sys.path.insert(0, str(ROOT_DIR / "src"))

import config  # noqa: E402
from evaluate import predict_patient_tta_probs, probs_to_native_probs  # noqa: E402
from losses_metrics import (  # noqa: E402
    compute_segmentation_metrics,
    postprocess_3d_mask,
    regions_to_disjoint_labels,
)
from models import build_model  # noqa: E402
from preprocess import preprocess_volume  # noqa: E402
from visualize_3d import COLOR_EDEMA, COLOR_ET, COLOR_NCR, _extract_mesh, _norm_slice_display  # noqa: E402
from volumetry import analyze_full_tumor_case  # noqa: E402

PLOTLY_JS_PATH = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"

# Thread-safe lazy singletons & bounded LRU caches
_MODEL_LOCK = threading.Lock()
_SEGRESNET_BUNDLE: Optional[Tuple[torch.nn.Module, torch.device]] = None

_CACHE_LOCK = threading.Lock()
_PATIENT_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_LIVE_PATIENTS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_MESH_CACHE: "OrderedDict[Tuple[str, str], Dict[str, Any]]" = OrderedDict()

MAX_TEST_CACHE = 4
MAX_LIVE_CACHE = 4
MAX_MESH_CACHE = 8

_SPLITS_DF: Optional[pd.DataFrame] = None
_MORPH_DF: Optional[pd.DataFrame] = None


def _get_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    global _SPLITS_DF, _MORPH_DF
    if _SPLITS_DF is None:
        _SPLITS_DF = pd.read_csv(config.SPLITS_PATH)
    if _MORPH_DF is None:
        _MORPH_DF = pd.read_csv(config.METRICS_DIR / "test_3d_morphometry_gt_vs_pred.csv")
    return _SPLITS_DF, _MORPH_DF


def _get_segresnet_model() -> Tuple[torch.nn.Module, torch.device]:
    global _SEGRESNET_BUNDLE
    with _MODEL_LOCK:
        if _SEGRESNET_BUNDLE is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = build_model("segresnet3d").to(device)
            ckpt = torch.load(
                config.CHECKPOINTS_DIR / "segresnet3d_best.pt",
                map_location=device,
                weights_only=False,
            )
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            _SEGRESNET_BUNDLE = (model, device)
        return _SEGRESNET_BUNDLE


def _clean_record(d: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, float) and np.isnan(v):
            out[k] = None
        elif isinstance(v, (np.floating,)):
            out[k] = None if np.isnan(v) else float(v)
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.bool_,)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def _get_patient_bundle(pid: str) -> Dict[str, Any]:
    with _CACHE_LOCK:
        if pid in _LIVE_PATIENTS:
            _LIVE_PATIENTS.move_to_end(pid)
            return _LIVE_PATIENTS[pid]
        if pid in _PATIENT_CACHE:
            _PATIENT_CACHE.move_to_end(pid)
            return _PATIENT_CACHE[pid]

    splits_df, _ = _get_tables()
    match = splits_df[(splits_df["patient_id"] == pid) & (splits_df["split"] == "test")]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Hasta bulunamadı: {pid}")

    row = match.iloc[0]
    img_nii = nib.load(str(config.ROOT_DIR / row["image_path"]))
    lbl_nii = nib.load(str(config.ROOT_DIR / row["label_path"]))
    img_data = np.asarray(img_nii.dataobj, dtype=np.float32)
    gt_lbl = np.asarray(lbl_nii.dataobj, dtype=np.uint8)
    zooms = tuple(float(z) for z in lbl_nii.header.get_zooms()[:3])
    pred_path = config.PREDICTIONS_DIR / f"{pid}_pred.nii.gz"
    pred_lbl = (
        np.asarray(nib.load(str(pred_path)).dataobj, dtype=np.uint8)
        if pred_path.exists()
        else gt_lbl.copy()
    )
    brain_mask = np.any(img_data > 0, axis=-1)
    morph_pred = analyze_full_tumor_case(pred_lbl, spacing=zooms, brain_mask=brain_mask)
    seg_metrics = compute_segmentation_metrics(pred_lbl, gt_lbl, spacing=zooms)

    coords = np.argwhere(pred_lbl > 0)
    if len(coords) == 0:
        coords = np.argwhere(gt_lbl > 0)
    if len(coords) == 0:
        coords = np.argwhere(brain_mask)
    center = (
        [int(round(v)) for v in coords.mean(axis=0)]
        if len(coords) > 0
        else [s // 2 for s in img_data.shape[:3]]
    )

    bundle = {
        "patient_id": pid,
        "is_live": False,
        "img": img_data,
        "gt": gt_lbl,
        "pred": pred_lbl,
        "brain_mask": brain_mask,
        "zooms": zooms,
        "center": center,
        "morphometry": morph_pred,
        "seg_metrics": seg_metrics,
        "has_gt": True,
    }
    with _CACHE_LOCK:
        _PATIENT_CACHE[pid] = bundle
        while len(_PATIENT_CACHE) > MAX_TEST_CACHE:
            _PATIENT_CACHE.popitem(last=False)
    return bundle


def _patient_summary_payload(bundle: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "patient_id": bundle["patient_id"],
        "is_live": bundle["is_live"],
        "shape": list(bundle["img"].shape[:3]),
        "zooms": list(bundle["zooms"]),
        "center": list(bundle["center"]),
        "morphometry": bundle["morphometry"],
        "seg_metrics": bundle["seg_metrics"],
        "has_gt": bundle["has_gt"],
    }


def _render_slice_png(
    bundle: Dict[str, Any],
    plane: str,
    index: int,
    modality: int,
    overlay: str,
    alpha: float,
    show_crosshair: bool,
    cx: int,
    cy: int,
    cz: int,
) -> bytes:
    img = bundle["img"]
    pred = bundle["pred"]
    gt = bundle["gt"]
    nx, ny, nz = img.shape[:3]
    mod_idx = max(0, min(3, int(modality)))
    alpha_f = max(0.0, min(1.0, float(alpha)))

    if plane == "axial":
        idx = max(0, min(nz - 1, int(index)))
        bg_2d = img[:, :, idx, mod_idx]
        p_2d = pred[:, :, idx]
        g_2d = gt[:, :, idx] if gt is not None else None
        cross_yx = (ny - 1 - cy, cx)
    elif plane == "coronal":
        idx = max(0, min(ny - 1, int(index)))
        bg_2d = img[:, idx, :, mod_idx]
        p_2d = pred[:, idx, :]
        g_2d = gt[:, idx, :] if gt is not None else None
        cross_yx = (nz - 1 - cz, cx)
    elif plane == "sagittal":
        idx = max(0, min(nx - 1, int(index)))
        bg_2d = img[idx, :, :, mod_idx]
        p_2d = pred[idx, :, :]
        g_2d = gt[idx, :, :] if gt is not None else None
        cross_yx = (nz - 1 - cz, cy)
    else:
        raise HTTPException(status_code=400, detail=f"Geçersiz düzlem: {plane}")

    bg = np.rot90(_norm_slice_display(bg_2d))
    rgb = np.stack([bg, bg, bg], axis=-1).astype(np.float32)

    if overlay == "error" and g_2d is not None:
        p = np.rot90(p_2d > 0)
        g = np.rot90(g_2d > 0)
        for cond, col in [
            (p & g, (0.06, 0.73, 0.51)),      # TP Emerald
            (p & (~g), (0.96, 0.25, 0.37)),   # FP Rose
            ((~p) & g, (0.96, 0.62, 0.04)),   # FN Amber
        ]:
            if cond.any():
                for ch in range(3):
                    rgb[cond, ch] = (1.0 - alpha_f) * rgb[cond, ch] + alpha_f * col[ch]
    elif overlay in ("pred", "gt"):
        use_2d = g_2d if (overlay == "gt" and g_2d is not None) else p_2d
        m = np.rot90(use_2d)
        colors = {
            1: (16 / 255.0, 185 / 255.0, 129 / 255.0),  # ED
            2: (245 / 255.0, 158 / 255.0, 11 / 255.0),  # NCR
            3: (244 / 255.0, 63 / 255.0, 94 / 255.0),   # ET
        }
        for cid, col in colors.items():
            sel = m == cid
            if sel.any():
                for ch in range(3):
                    rgb[sel, ch] = (1.0 - alpha_f) * rgb[sel, ch] + alpha_f * col[ch]

    if show_crosshair:
        h, w = rgb.shape[:2]
        ry = int(np.clip(cross_yx[0], 0, h - 1))
        rx = int(np.clip(cross_yx[1], 0, w - 1))
        ch_col = np.array([0.22, 0.74, 0.97], dtype=np.float32)  # Sky 400
        rgb[ry, :, :] = 0.55 * rgb[ry, :, :] + 0.45 * ch_col
        rgb[:, rx, :] = 0.55 * rgb[:, rx, :] + 0.45 * ch_col

    arr_u8 = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    return buf.getvalue()


def _extract_mesh_payload(bundle: Dict[str, Any], source: str) -> Dict[str, Any]:
    pid = bundle["patient_id"]
    src_key = "gt" if (source == "gt" and bundle["gt"] is not None) else "pred"
    cache_key = (pid, src_key)
    with _CACHE_LOCK:
        if cache_key in _MESH_CACHE:
            _MESH_CACHE.move_to_end(cache_key)
            return _MESH_CACHE[cache_key]

    lbl = bundle["gt"] if src_key == "gt" else bundle["pred"]
    zooms = bundle["zooms"]
    brain_mask = bundle["brain_mask"]

    def _pack_mesh(mask: np.ndarray, step: int, sigma: float, max_faces: int = 28000) -> Optional[Dict[str, Any]]:
        res = _extract_mesh(mask, spacing=zooms, step_size=step, smooth_sigma=sigma)
        if res is None:
            return None
        v, f = res
        if len(f) > max_faces and step == 1:
            res2 = _extract_mesh(mask, spacing=zooms, step_size=2, smooth_sigma=sigma)
            if res2 is not None:
                v, f = res2
        v_r = np.round(v, 1)
        return {
            "x": v_r[:, 0].tolist(),
            "y": v_r[:, 1].tolist(),
            "z": v_r[:, 2].tolist(),
            "i": f[:, 0].astype(int).tolist(),
            "j": f[:, 1].astype(int).tolist(),
            "k": f[:, 2].astype(int).tolist(),
            "n_verts": int(len(v_r)),
            "n_faces": int(len(f)),
        }

    layers = {
        "brain": _pack_mesh(brain_mask, step=3, sigma=1.2, max_faces=35000),
        "ed": _pack_mesh(lbl == 1, step=1, sigma=0.7),
        "ncr": _pack_mesh(lbl == 2, step=1, sigma=0.7),
        "et": _pack_mesh(lbl == 3, step=1, sigma=0.7),
    }

    bbox_mm = None
    if np.any(lbl > 0):
        wt_coords = np.argwhere(lbl > 0)
        mins_mm = (wt_coords.min(axis=0) * np.asarray(zooms)).tolist()
        maxs_mm = ((wt_coords.max(axis=0) + 1) * np.asarray(zooms)).tolist()
        bbox_mm = [round(x, 1) for x in (mins_mm + maxs_mm)]

    payload = {
        "patient_id": pid,
        "source": src_key,
        "colors": {"ed": "#10B981", "ncr": "#F59E0B", "et": "#F43F5E"},
        "layers": layers,
        "bbox_mm": bbox_mm,
    }
    with _CACHE_LOCK:
        _MESH_CACHE[cache_key] = payload
        while len(_MESH_CACHE) > MAX_MESH_CACHE:
            _MESH_CACHE.popitem(last=False)
    return payload


def _run_live_inference_sync(raw_bytes: bytes, orig_filename: str, use_tta: bool) -> Dict[str, Any]:
    t0 = time.perf_counter()
    suffix = ".nii.gz" if orig_filename.lower().endswith(".gz") else ".nii"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(raw_bytes)
        tmp_path = Path(tf.name)
    try:
        nii = nib.load(str(tmp_path))
        img_data = np.asarray(nii.dataobj, dtype=np.float32)
        if img_data.ndim != 4 or img_data.shape[3] != 4:
            raise ValueError(
                f"Beklenen 4B MRG boyutu (X, Y, Z, 4) [FLAIR, T1w, T1ce, T2w]; alınan: {tuple(img_data.shape)}"
            )
        zooms = tuple(float(z) for z in nii.header.get_zooms()[:3])
        brain_mask = np.any(img_data > 0, axis=-1)
        prep = preprocess_volume(img_data, zooms=zooms, target_shape=config.TARGET_SHAPE, lbl_data=None)

        model, device = _get_segresnet_model()
        with _MODEL_LOCK:
            if use_tta:
                probs_crop = predict_patient_tta_probs(model, prep["image"], device)
            else:
                x = torch.from_numpy(prep["image"].astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        probs_crop = torch.sigmoid(model(x).float()).squeeze(0).cpu().numpy()

        native_probs = probs_to_native_probs(
            probs_crop, prep["bbox"], tuple(int(v) for v in prep["orig_shape"])
        )
        pred_lbl = regions_to_disjoint_labels(native_probs)
        pred_lbl[~brain_mask] = 0
        pred_lbl = postprocess_3d_mask(pred_lbl, zooms=zooms)
        morph_pred = analyze_full_tumor_case(pred_lbl, spacing=zooms, brain_mask=brain_mask)

        coords = np.argwhere(pred_lbl > 0)
        if len(coords) == 0:
            coords = np.argwhere(brain_mask)
        center = (
            [int(round(v)) for v in coords.mean(axis=0)]
            if len(coords) > 0
            else [s // 2 for s in img_data.shape[:3]]
        )

        clean_stem = orig_filename.replace(".nii.gz", "").replace(".nii", "")
        pid = f"LIVE_{clean_stem}_{uuid.uuid4().hex[:4].upper()}"
        bundle = {
            "patient_id": pid,
            "is_live": True,
            "img": img_data,
            "gt": None,
            "pred": pred_lbl,
            "brain_mask": brain_mask,
            "zooms": zooms,
            "center": center,
            "morphometry": morph_pred,
            "seg_metrics": None,
            "has_gt": False,
        }
        with _CACHE_LOCK:
            _LIVE_PATIENTS[pid] = bundle
            while len(_LIVE_PATIENTS) > MAX_LIVE_CACHE:
                _LIVE_PATIENTS.popitem(last=False)

        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "patient_id": pid,
            "inference_sec": elapsed,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "patient": _patient_summary_payload(bundle),
        }
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


# =============================================================================
# Route Handlers
# =============================================================================

async def route_index(request: Request):
    return FileResponse(str(WEB_DIR / "index.html"), media_type="text/html")


async def route_plotly_js(request: Request):
    if not PLOTLY_JS_PATH.exists():
        raise HTTPException(status_code=404, detail="plotly.min.js bulunamadı")
    return FileResponse(str(PLOTLY_JS_PATH), media_type="application/javascript")


def _safe_file(base_dir: Path, filename: str) -> Path:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name:
        raise HTTPException(status_code=400, detail="Geçersiz dosya adı")
    target = (base_dir / safe_name).resolve()
    if not str(target).startswith(str(base_dir.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Dosya bulunamadı")
    return target


async def route_figure(request: Request):
    target = _safe_file(config.FIGURES_DIR, request.path_params["filename"])
    return FileResponse(str(target), media_type="image/png")


async def route_thesis_file(request: Request):
    filename = request.path_params["filename"]
    target = _safe_file(config.THESIS_DIR, filename)
    if filename.lower().endswith(".pdf"):
        return FileResponse(
            str(target),
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="{target.name}"'},
        )
    return FileResponse(str(target), filename=target.name)


async def route_interactive_3d(request: Request):
    target = _safe_file(config.INTERACTIVE_3D_DIR, request.path_params["filename"])
    return FileResponse(str(target), media_type="text/html")


async def route_api_overview(request: Request):
    eda = json.loads((config.METRICS_DIR / "dataset_eda_summary.json").read_text(encoding="utf-8"))
    vram = json.loads((config.METRICS_DIR / "vram_benchmark.json").read_text(encoding="utf-8"))
    val_sel = json.loads((config.METRICS_DIR / "val_postproc_ensemble_selection.json").read_text(encoding="utf-8"))
    agreement = json.loads((config.METRICS_DIR / "volumetric_agreement_stats.json").read_text(encoding="utf-8"))
    summary_df = pd.read_csv(config.METRICS_DIR / "test_summary_comparison.csv")
    wilcoxon_df = pd.read_csv(config.METRICS_DIR / "wilcoxon_tests.csv")

    train_histories: Dict[str, Any] = {}
    for m in config.MODEL_NAMES:
        h_df = pd.read_csv(config.METRICS_DIR / f"{m}_history.csv")
        s_json = json.loads((config.METRICS_DIR / f"{m}_train_summary.json").read_text(encoding="utf-8"))
        train_histories[m] = {
            "summary": s_json,
            "epochs": h_df["epoch"].astype(int).tolist(),
            "train_loss": h_df["train_loss"].round(4).tolist(),
            "val_loss": h_df["val_loss"].round(4).tolist(),
            "val_mean_dice": h_df["val_mean_dice"].round(4).tolist(),
            "val_wt_dice": h_df["val_wt_dice"].round(4).tolist(),
            "val_tc_dice": h_df["val_tc_dice"].round(4).tolist(),
            "val_et_dice": h_df["val_et_dice"].round(4).tolist(),
        }

    figure_meta = [
        ("fig01_dataset_eda.png", "Şekil 3.1 — Veri Kümesi EDA", "4 MRG sekansı (FLAIR, T1w, T1ce, T2w) ve tabakalı hacim dağılımları."),
        ("fig02_pipeline_architecture.png", "Şekil 3.2 — Sistem Mimarisi", "Ön işlemeden 3B SegResNet, TTA ve STL üretimine uçtan uca akış."),
        ("fig03_training_curves.png", "Şekil 4.1 — Eğitim Yakınsaması", "Kayıp eğrileri, doğrulama Dice gelişimi ve SegResNet bölge yakınsaması."),
        ("fig04_model_comparison.png", "Şekil 4.2 — Test Kıyaslaması", "WT, TC, ET ve HD95 bakımından dört modelin doğal uzay karşılaştırması."),
        ("fig05_volumetric_agreement.png", "Şekil 4.3 — Hacimsel Klinik Uyum", "Doğrusal regresyon (ICC ≥ 0.91) ve Bland-Altman uyum grafikleri."),
        ("fig06_qualitative_multiplanar.png", "Şekil 4.4 — Çok Düzlemli Kesitler", "Temsili hastalarda aksiyal, koronal ve sagital nitel bölütleme çıktıları."),
        ("fig07_3d_tumor_reconstruction.png", "Şekil 4.5 — 3B Tümör Rekonstrüksiyonu", "Marching Cubes 3B beyin içi yerelleştirme, 3B kutu ve morfometri kartı."),
        ("fig08_streamlit_dashboard.png", "Şekil 4.6 — Streamlit 2B Görünüm", "Streamlit klinik prototipinin 2B çok düzlemli kesit görünümü."),
        ("fig08b_streamlit_3d_tab.png", "Şekil 4.7 — Streamlit 3B Görünüm", "Streamlit arayüzünde 3B Plotly sahne ve morfometri tablosu."),
    ]
    figures = [
        {"filename": fn, "title": ttl, "desc": desc, "url": f"/files/figures/{fn}"}
        for fn, ttl, desc in figure_meta
        if (config.FIGURES_DIR / fn).exists()
    ]

    viewers_3d = [
        {"patient_id": p.name.replace("_3d_viewer.html", ""), "filename": p.name, "url": f"/files/interactive_3d/{p.name}"}
        for p in sorted(config.INTERACTIVE_3D_DIR.glob("*_3d_viewer.html"))
    ]

    pdf_name = "Derin_Ogrenme_3D_Beyin_Tumoru_MRI_Segmentasyon_ve_Hacimsel_Analiz_Tezi.pdf"
    docx_name = "Derin_Ogrenme_3D_Beyin_Tumoru_MRI_Segmentasyon_ve_Hacimsel_Analiz_Tezi.docx"
    thesis_files = {
        "pdf": {
            "filename": pdf_name,
            "url": f"/files/thesis/{pdf_name}",
            "size_mb": round((config.THESIS_DIR / pdf_name).stat().st_size / (1024 * 1024), 2)
            if (config.THESIS_DIR / pdf_name).exists() else 0,
        },
        "docx": {
            "filename": docx_name,
            "url": f"/files/thesis/{docx_name}",
            "size_mb": round((config.THESIS_DIR / docx_name).stat().st_size / (1024 * 1024), 2)
            if (config.THESIS_DIR / docx_name).exists() else 0,
        },
    }

    gpu_available = torch.cuda.is_available()
    return JSONResponse({
        "system": {
            "cuda_available": gpu_available,
            "gpu_name": torch.cuda.get_device_name(0) if gpu_available else "CPU Modu",
            "total_vram_mb": vram.get("total_vram_mb", 4096),
        },
        "eda": eda,
        "vram": vram,
        "val_selection": val_sel,
        "agreement": agreement,
        "summary": [_clean_record(r) for r in summary_df.to_dict(orient="records")],
        "wilcoxon": [_clean_record(r) for r in wilcoxon_df.to_dict(orient="records")],
        "train_histories": train_histories,
        "figures": figures,
        "viewers_3d": viewers_3d,
        "thesis_files": thesis_files,
    })


async def route_api_patients(request: Request):
    _, morph_df = _get_tables()
    patients: List[Dict[str, Any]] = []

    with _CACHE_LOCK:
        for pid, bundle in reversed(list(_LIVE_PATIENTS.items())):
            wt = bundle["morphometry"]["WT"]
            tc = bundle["morphometry"]["TC"]
            et = bundle["morphometry"]["ET"]
            patients.append({
                "patient_id": pid,
                "is_live": True,
                "pred_wt_vol_cm3": round(wt["vol_cm3"], 2),
                "gt_wt_vol_cm3": None,
                "pred_tc_vol_cm3": round(tc["vol_cm3"], 2),
                "pred_et_vol_cm3": round(et["vol_cm3"], 2),
                "wt_dice": None,
                "tc_dice": None,
                "et_dice": None,
                "mean_dice": None,
                "mean_hd95_mm": None,
                "feret_max_3d_mm": wt["feret_max_3d_mm"],
                "localization_tr": wt["localization_tr"],
            })

    sorted_df = morph_df.sort_values("pred_wt_vol_cm3", ascending=False)
    for _, r in sorted_df.iterrows():
        patients.append({
            "patient_id": str(r["patient_id"]),
            "is_live": False,
            "pred_wt_vol_cm3": round(float(r["pred_wt_vol_cm3"]), 2),
            "gt_wt_vol_cm3": round(float(r["gt_wt_vol_cm3"]), 2),
            "pred_tc_vol_cm3": round(float(r["pred_tc_vol_cm3"]), 2),
            "pred_et_vol_cm3": round(float(r["pred_et_vol_cm3"]), 2),
            "wt_dice": round(float(r["wt_dice"]), 4),
            "tc_dice": round(float(r["tc_dice"]), 4),
            "et_dice": round(float(r["et_dice"]), 4),
            "mean_dice": round(float(r["mean_dice"]), 4),
            "mean_hd95_mm": round(float(r["mean_hd95_mm"]), 2),
            "feret_max_3d_mm": round(float(r["pred_wt_feret_max_3d_mm"]), 1),
            "localization_tr": str(r["pred_wt_localization_tr"]),
        })
    return JSONResponse({"patients": patients})


async def route_api_patient_detail(request: Request):
    pid = request.path_params["pid"]
    bundle = await asyncio.to_thread(_get_patient_bundle, pid)
    return JSONResponse(_patient_summary_payload(bundle))


async def route_api_patient_slice(request: Request):
    pid = request.path_params["pid"]
    bundle = await asyncio.to_thread(_get_patient_bundle, pid)
    qp = request.query_params
    plane = qp.get("plane", "axial")
    cx_def, cy_def, cz_def = bundle["center"]
    def_idx = {"axial": cz_def, "coronal": cy_def, "sagittal": cx_def}.get(plane, 0)
    index = int(qp.get("index", def_idx))
    modality = int(qp.get("modality", 0))
    overlay = qp.get("overlay", "pred")
    alpha = float(qp.get("alpha", 0.55))
    show_crosshair = qp.get("crosshair", "1") in ("1", "true", "True")
    cx = int(qp.get("cx", cx_def))
    cy = int(qp.get("cy", cy_def))
    cz = int(qp.get("cz", cz_def))

    png_bytes = await asyncio.to_thread(
        _render_slice_png, bundle, plane, index, modality, overlay, alpha, show_crosshair, cx, cy, cz
    )
    return Response(png_bytes, media_type="image/png", headers={"Cache-Control": "no-store"})


async def route_api_patient_mesh3d(request: Request):
    pid = request.path_params["pid"]
    source = request.query_params.get("source", "pred")
    bundle = await asyncio.to_thread(_get_patient_bundle, pid)
    payload = await asyncio.to_thread(_extract_mesh_payload, bundle, source)
    return JSONResponse(payload)


async def route_api_patient_stl(request: Request):
    pid = request.path_params["pid"]
    region = request.query_params.get("region", "wt").lower()
    bundle = await asyncio.to_thread(_get_patient_bundle, pid)
    lbl = bundle["pred"]
    zooms = bundle["zooms"]
    mask_map = {
        "wt": lbl > 0,
        "edema": lbl == 1,
        "ed": lbl == 1,
        "ncr": lbl == 2,
        "ncr_net": lbl == 2,
        "et": lbl == 3,
    }
    if region not in mask_map:
        raise HTTPException(status_code=400, detail=f"Geçersiz bölge: {region}")
    res = await asyncio.to_thread(_extract_mesh, mask_map[region], zooms, 1, 0.7)
    if res is None:
        raise HTTPException(status_code=404, detail=f"{pid} için {region.upper()} 3B ağı bulunamadı")
    verts, faces = res
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    stl_bytes = tm.export(file_type="stl")
    return Response(
        stl_bytes,
        media_type="model/stl",
        headers={"Content-Disposition": f'attachment; filename="{pid}_{region}.stl"'},
    )


async def route_api_patient_report(request: Request):
    pid = request.path_params["pid"]
    fmt = request.query_params.get("format", "json").lower()
    bundle = await asyncio.to_thread(_get_patient_bundle, pid)
    if fmt == "csv":
        rows = [
            {"bolge": r, **bundle["morphometry"][r]}
            for r in ("WT", "TC", "ET", "Edema", "NCR_NET")
        ]
        csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")
        return Response(
            csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{pid}_morfometri.csv"'},
        )
    payload = {
        "patient_id": bundle["patient_id"],
        "voxel_spacing_mm": list(bundle["zooms"]),
        "morphometry": bundle["morphometry"],
        "segmentation_metrics_vs_gt": bundle["seg_metrics"],
    }
    return Response(
        json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{pid}_klinik_rapor.json"'},
    )


async def route_api_predict(request: Request):
    form = await request.form(max_part_size=256 * 1024 * 1024)
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        raise HTTPException(status_code=400, detail="Lütfen geçerli bir 4B NIfTI (.nii / .nii.gz) dosyası yükleyiniz.")
    filename = getattr(upload, "filename", "uploaded.nii.gz") or "uploaded.nii.gz"
    if not (filename.lower().endswith(".nii") or filename.lower().endswith(".nii.gz")):
        raise HTTPException(status_code=400, detail="Yalnızca .nii veya .nii.gz uzantılı MRG hacimleri desteklenmektedir.")
    use_tta = str(form.get("use_tta", "true")).lower() in ("true", "1", "yes", "on")
    raw_bytes = await upload.read()
    try:
        result = await asyncio.to_thread(_run_live_inference_sync, raw_bytes, filename, use_tta)
        return JSONResponse(result)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


app = Starlette(
    debug=False,
    routes=[
        Route("/", route_index),
        Route("/assets/plotly.min.js", route_plotly_js),
        Route("/files/figures/{filename:str}", route_figure),
        Route("/files/thesis/{filename:str}", route_thesis_file),
        Route("/files/interactive_3d/{filename:str}", route_interactive_3d),
        Route("/api/overview", route_api_overview),
        Route("/api/patients", route_api_patients),
        Route("/api/patient/{pid:str}", route_api_patient_detail),
        Route("/api/patient/{pid:str}/slice", route_api_patient_slice),
        Route("/api/patient/{pid:str}/mesh3d", route_api_patient_mesh3d),
        Route("/api/patient/{pid:str}/download/stl", route_api_patient_stl),
        Route("/api/patient/{pid:str}/download/report", route_api_patient_report),
        Route("/api/predict", route_api_predict, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=str(WEB_DIR)), name="static"),
    ],
)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NeuroVol 3D Web Platformu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()
    print(f"NeuroVol 3D Web Platformu baslatiliyor -> http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
