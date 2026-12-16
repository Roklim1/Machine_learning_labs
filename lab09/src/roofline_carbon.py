import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from codecarbon import OfflineEmissionsTracker
from torch.utils.data import DataLoader

from .model import train_epochs


@torch.no_grad()
def run_roofline_experiments(
    matmul_sizes: list,
    add_elements: int = 16_777_216,
    warmup: int = 10,
    iters: int = 40,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    matmul_results = []

    for n in matmul_sizes:
        a = torch.randn(n, n, dtype=torch.float32)
        b = torch.randn(n, n, dtype=torch.float32)
        for _ in range(warmup):
            _ = torch.matmul(a, b)
        times_s = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = torch.matmul(a, b)
            times_s.append(time.perf_counter() - t0)
        p50_s = float(np.percentile(times_s, 50))
        flops = 2.0 * (n ** 3)
        gflops = (flops / p50_s) / 1e9
        bytes_moved = 3.0 * 4.0 * (n ** 2)
        ai = flops / bytes_moved
        matmul_results.append(
            {
                "n": n,
                "p50_ms": round(p50_s * 1000.0, 4),
                "achieved_gflops": round(gflops, 2),
                "arithmetic_intensity_flops_per_byte": round(ai, 2),
            }
        )

    x = torch.randn(add_elements, dtype=torch.float32)
    y = torch.randn(add_elements, dtype=torch.float32)
    for _ in range(warmup):
        _ = x + y
    add_times_s = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = x + y
        add_times_s.append(time.perf_counter() - t0)

    add_p50_s = float(np.percentile(add_times_s, 50))
    bytes_transferred = 3.0 * 4.0 * float(add_elements)
    achieved_bw_gbs = (bytes_transferred / add_p50_s) / 1e9
    add_gflops = (float(add_elements) / add_p50_s) / 1e9
    add_ai = 1.0 / 12.0

    peak_observed_gflops = max(r["achieved_gflops"] for r in matmul_results)

    return {
        "matmul": matmul_results,
        "elementwise_add": {
            "num_elements_N": add_elements,
            "bytes_moved_mb": round(bytes_transferred / (1024.0 ** 2), 1),
            "p50_ms": round(add_p50_s * 1000.0, 4),
            "achieved_bandwidth_gbs": round(achieved_bw_gbs, 2),
            "achieved_gflops": round(add_gflops, 2),
            "arithmetic_intensity_flops_per_byte": round(add_ai, 4),
        },
        "peak_observed_gflops": peak_observed_gflops,
        "peak_observed_bandwidth_gbs": round(achieved_bw_gbs, 2),
        "ridge_point_flops_per_byte": round(peak_observed_gflops / max(achieved_bw_gbs, 1e-6), 2),
    }


def estimate_energy_and_carbon(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    results_dir: Path,
    train_epochs_count: int = 2,
) -> dict:
    train_tracker = OfflineEmissionsTracker(
        country_iso_code="POL",
        output_dir=str(results_dir),
        output_file="emissions_train.csv",
        log_level="error",
        save_to_file=True,
    )
    train_tracker.start()
    t0 = time.perf_counter()
    train_epochs(model, train_loader, epochs=train_epochs_count, lr=2e-3)
    train_duration_s = time.perf_counter() - t0
    train_co2_kg = train_tracker.stop()
    train_energy_kwh = float(getattr(train_tracker._total_energy, "kWh", 0.0))

    infer_tracker = OfflineEmissionsTracker(
        country_iso_code="POL",
        output_dir=str(results_dir),
        output_file="emissions_inference.csv",
        log_level="error",
        save_to_file=True,
    )
    model.eval()
    infer_tracker.start()
    t1 = time.perf_counter()
    total_samples = 0
    with torch.no_grad():
        for x, _ in test_loader:
            _ = model(x)
            total_samples += x.size(0)
    infer_duration_s = time.perf_counter() - t1
    infer_co2_kg = infer_tracker.stop()
    infer_energy_kwh = float(getattr(infer_tracker._total_energy, "kWh", 0.0))

    return {
        "country_iso": "POL",
        "training_run": {
            "epochs": train_epochs_count,
            "duration_s": round(train_duration_s, 2),
            "energy_wh": round(train_energy_kwh * 1000.0, 4),
            "emissions_g_co2eq": round(float(train_co2_kg or 0.0) * 1000.0, 4),
        },
        "inference_run": {
            "num_samples": total_samples,
            "duration_s": round(infer_duration_s, 3),
            "energy_wh": round(infer_energy_kwh * 1000.0, 6),
            "emissions_g_co2eq": round(float(infer_co2_kg or 0.0) * 1000.0, 6),
            "energy_per_1k_samples_mwh": round((infer_energy_kwh * 1e6) / max(total_samples / 1000.0, 1e-6), 4),
        },
    }