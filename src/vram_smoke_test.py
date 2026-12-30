"""Mandatory CUDA VRAM smoke test across UNet3D, AttentionUNet3D, and SegResNet3D
to guarantee OOM-free FP16 AMP training on RTX 3050 (4 GB VRAM).
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from losses_metrics import RegionDiceFocalLoss
from models import build_model, count_parameters


def benchmark_shape(shape: Tuple[int, int, int]) -> Tuple[bool, Dict]:
    """Run forward + backward + optimizer step for all 3 models at a given 3D spatial shape."""
    results: Dict[str, Dict] = {}
    all_ok = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = RegionDiceFocalLoss()

    for model_name in config.MODEL_NAMES:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        try:
            model = build_model(model_name).to(device)
            n_params = count_parameters(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.BASE_LR, weight_decay=config.WEIGHT_DECAY)
            scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

            x = torch.randn(1, 4, *shape, device=device, dtype=torch.float32)
            y = (torch.rand(1, 3, *shape, device=device) > 0.8).float()

            latencies_ms: List[float] = []
            for step_i in range(4):
                t0 = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if step_i > 0:
                    latencies_ms.append(dt_ms)

            peak_mb = (
                torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
            )
            ok = peak_mb <= 3400.0
            if not ok:
                all_ok = False
            results[model_name] = {
                "status": "OK" if ok else "OVER_BUDGET",
                "params": int(n_params),
                "peak_vram_mb": round(float(peak_mb), 2),
                "mean_step_ms": round(float(sum(latencies_ms) / len(latencies_ms)), 2),
            }
            print(
                f"  [{shape}] {model_name:18s} | params={n_params:,} | "
                f"peak_vram={peak_mb:.1f} MB | step={results[model_name]['mean_step_ms']:.1f} ms | {results[model_name]['status']}"
            )
            del model, optimizer, scaler, x, y, logits, loss
        except RuntimeError as exc:
            all_ok = False
            results[model_name] = {"status": f"ERROR: {str(exc)[:180]}", "peak_vram_mb": -1.0}
            print(f"  [{shape}] {model_name:18s} | FAILED: {exc}")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_ok, results


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for VRAM smoke test, but torch.cuda.is_available() is False!")

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    candidates = [(128, 128, 128), (112, 112, 112), (96, 96, 96)]
    chosen_shape = None
    all_runs = {}

    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024**2:.0f} MB)")
    for shp in candidates:
        print(f"Testing shape {shp}...")
        ok, res = benchmark_shape(shp)
        all_runs[f"{shp[0]}x{shp[1]}x{shp[2]}"] = res
        if ok:
            chosen_shape = shp
            break

    if chosen_shape is None:
        raise RuntimeError("All candidate shapes exceeded 3400 MB VRAM budget!")

    out = {
        "gpu_name": torch.cuda.get_device_name(0),
        "total_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1),
        "chosen_shape": list(chosen_shape),
        "benchmarks": all_runs,
    }
    out_path = config.METRICS_DIR / "vram_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Chosen TARGET_SHAPE = {chosen_shape} -> saved {out_path}")


if __name__ == "__main__":
    main()
