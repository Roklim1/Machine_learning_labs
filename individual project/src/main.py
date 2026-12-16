import json
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .compress_export import (
    benchmark_onnx_single,
    benchmark_pytorch_single,
    evaluate_onnx,
    export_to_onnx_and_quantize,
)
from .data_pipeline import F1WindowDataset, build_sliding_windows, generate_clean_f1_dataset
from .models import Student1DCNN, Teacher1DCNN, count_parameters, evaluate_pytorch, train_baseline, train_distilled_student


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(42)
    torch.set_num_threads(os.cpu_count() or 4)

    print("[1/5] Generating & preprocessing clean F1 telemetry dataset (2022-2025)...", flush=True)
    df = generate_clean_f1_dataset(DATA_DIR, seed=42)
    splits, norm_stats = build_sliding_windows(df, window_size=5)

    with open(DATA_DIR / "norm_stats.json", "w", encoding="utf-8") as f:
        json.dump(norm_stats, f, indent=2)

    train_ds = F1WindowDataset(*splits["train"])
    val_ds = F1WindowDataset(*splits["val"])
    test_ds = F1WindowDataset(*splits["test"])

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)

    print("[2/5] Training Baseline Teacher 1D-CNN (2022-2024 seasons)...", flush=True)
    teacher = Teacher1DCNN(in_channels=10)
    train_baseline(teacher, train_loader, val_loader, epochs=12, lr=2e-3, pos_weight_val=4.5)
    baseline_pt_path = RESULTS_DIR / "baseline_teacher.pt"
    torch.save(teacher.state_dict(), baseline_pt_path)
    teacher_metrics = evaluate_pytorch(teacher, test_loader)
    teacher_lat = benchmark_pytorch_single(teacher)
    teacher_size_kb = baseline_pt_path.stat().st_size / 1024.0

    print("[3/5] Training Distilled Student 1D-CNN...", flush=True)
    set_seed(42)
    student = Student1DCNN(in_channels=10)
    train_distilled_student(student, teacher, train_loader, val_loader, epochs=12, lr=3e-3, pos_weight_val=4.5, temp=3.0, alpha=0.5)
    student_pt_path = RESULTS_DIR / "distilled_student.pt"
    torch.save(student.state_dict(), student_pt_path)
    student_metrics = evaluate_pytorch(student, test_loader)
    student_lat = benchmark_pytorch_single(student)
    student_size_kb = student_pt_path.stat().st_size / 1024.0

    print("[4/5] Exporting Student to ONNX & applying INT8 quantization...", flush=True)
    fp32_onnx_path = RESULTS_DIR / "student_fp32.onnx"
    int8_onnx_path = RESULTS_DIR / "student_int8.onnx"
    export_to_onnx_and_quantize(student, fp32_onnx_path, int8_onnx_path)

    fp32_onnx_metrics = evaluate_onnx(fp32_onnx_path, test_loader)
    fp32_onnx_lat = benchmark_onnx_single(fp32_onnx_path)
    fp32_onnx_size_kb = fp32_onnx_path.stat().st_size / 1024.0

    int8_onnx_metrics = evaluate_onnx(int8_onnx_path, test_loader)
    int8_onnx_lat = benchmark_onnx_single(int8_onnx_path)
    int8_onnx_size_kb = int8_onnx_path.stat().st_size / 1024.0

    print("[5/5] Saving metrics.json & summary plots...", flush=True)
    models_summary = [
        {
            "model": "Baseline Teacher (PyTorch FP32)",
            "params": count_parameters(teacher),
            "size_kb": round(teacher_size_kb, 1),
            "latency_p50_ms": teacher_lat["p50_ms"],
            "latency_p99_ms": teacher_lat["p99_ms"],
            **teacher_metrics,
        },
        {
            "model": "Distilled Student (PyTorch FP32)",
            "params": count_parameters(student),
            "size_kb": round(student_size_kb, 1),
            "latency_p50_ms": student_lat["p50_ms"],
            "latency_p99_ms": student_lat["p99_ms"],
            **student_metrics,
        },
        {
            "model": "Student ONNX (FP32)",
            "params": count_parameters(student),
            "size_kb": round(fp32_onnx_size_kb, 1),
            "latency_p50_ms": fp32_onnx_lat["p50_ms"],
            "latency_p99_ms": fp32_onnx_lat["p99_ms"],
            **fp32_onnx_metrics,
        },
        {
            "model": "Student ONNX (INT8 Quantized)",
            "params": count_parameters(student),
            "size_kb": round(int8_onnx_size_kb, 1),
            "latency_p50_ms": int8_onnx_lat["p50_ms"],
            "latency_p99_ms": int8_onnx_lat["p99_ms"],
            **int8_onnx_metrics,
        },
    ]

    output = {
        "project": "Real-Time F1 Tire Degradation & Pit-Stop Predictor",
        "student": {"name": "Aliaksandr Rudzenia", "id": "72786"},
        "dataset": {
            "total_clean_laps": int(len(df)),
            "train_windows_2022_2024": int(len(train_ds)),
            "val_windows_2025": int(len(val_ds)),
            "test_windows_2025": int(len(test_ds)),
            "window_size": 5,
            "num_features": 10,
        },
        "deployment_constraints": {
            "max_latency_ms": 50.0,
            "max_size_kb": 5120.0,
            "target_quantized_size_kb": 1536.0,
            "all_constraints_met": bool(
                int8_onnx_lat["p99_ms"] <= 50.0 and int8_onnx_size_kb <= 1536.0
            ),
        },
        "models": models_summary,
    }

    metrics_path = RESULTS_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    names = ["Teacher\n(FP32)", "Student\n(FP32)", "Student\nONNX", "Student\nINT8"]
    sizes = [m["size_kb"] for m in models_summary]
    lats = [m["latency_p50_ms"] for m in models_summary]
    colors = ["#4C72B0", "#55A868", "#DD8452", "#C44E52"]

    ax1.bar(names, sizes, color=colors, edgecolor="black")
    ax1.set_ylabel("Model Size on Disk (KB)")
    ax1.set_title("Model Footprint Comparison")
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(names, lats, color=colors, edgecolor="black")
    ax2.set_ylabel("Single-Prediction Latency p50 (ms)")
    ax2.set_title("CPU Inference Latency (Target <= 50 ms)")
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "f1_optimization_summary.png", dpi=150)
    plt.close(fig)

    print(f"Done! Saved baseline model and metrics to {metrics_path}", flush=True)


if __name__ == "__main__":
    main()