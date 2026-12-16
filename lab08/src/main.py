import copy
import json
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .export_onnx import export_and_benchmark_onnx
from .models import (
    StudentCNN,
    TeacherCNN,
    count_parameters,
    evaluate,
    get_dataloaders,
    get_model_size_kb,
    measure_latency_ms,
    prune_global_and_finetune,
    train_distilled,
    train_standard,
)
from .quantization import (
    apply_dynamic_quantization,
    apply_static_quantization,
    get_quant_backend,
    run_manual_tensor_quantization,
)


LAB_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_ROOT / "results"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(42)
    torch.set_num_threads(os.cpu_count() or 4)

    backend = get_quant_backend()
    train_ds, train_loader, test_loader = get_dataloaders(LAB_ROOT, batch_size=512)
    summary = {"backend": backend}

    print("[1/5] Training baseline Teacher CNN...", flush=True)
    teacher = TeacherCNN()
    train_standard(teacher, train_loader, epochs=4, lr=2e-3)
    teacher_acc = evaluate(teacher, test_loader)
    teacher_size = get_model_size_kb(teacher)
    teacher_lat = measure_latency_ms(teacher, batch_size=1)
    teacher_params = count_parameters(teacher)

    print("[2/5] Running manual weight tensor quantization (8, 4, 2-bit)...", flush=True)
    manual_res = run_manual_tensor_quantization(teacher.fc1.weight)
    summary["task1_manual_quant"] = {
        "tensor_name": "fc1.weight",
        "tensor_shape": list(teacher.fc1.weight.shape),
        "results": manual_res,
    }

    print(f"[3/5] Applying dynamic & static quantization (backend={backend})...", flush=True)
    dyn_teacher = apply_dynamic_quantization(teacher, backend)
    dyn_acc = evaluate(dyn_teacher, test_loader)
    dyn_size = get_model_size_kb(dyn_teacher)
    dyn_lat = measure_latency_ms(dyn_teacher, batch_size=1)

    stat_teacher = apply_static_quantization(teacher, train_ds, backend, calib_samples=500, seed=42)
    stat_acc = evaluate(stat_teacher, test_loader)
    stat_size = get_model_size_kb(stat_teacher)
    stat_lat = measure_latency_ms(stat_teacher, batch_size=1)

    summary["task2_3_ptq"] = {
        "baseline": {
            "params": teacher_params,
            "acc_pct": round(teacher_acc, 2),
            "size_kb": round(teacher_size, 1),
            "latency_bs1_ms": round(teacher_lat, 3),
        },
        "dynamic_int8": {
            "acc_pct": round(dyn_acc, 2),
            "size_kb": round(dyn_size, 1),
            "latency_bs1_ms": round(dyn_lat, 3),
        },
        "static_int8_calib500": {
            "acc_pct": round(stat_acc, 2),
            "size_kb": round(stat_size, 1),
            "latency_bs1_ms": round(stat_lat, 3),
        },
    }

    print("[4/5] Exporting Teacher to ONNX and benchmarking ONNX Runtime...", flush=True)
    onnx_path = RESULTS_DIR / "teacher_fp32.onnx"
    onnx_res = export_and_benchmark_onnx(teacher, onnx_path)
    onnx_res["pytorch_latency_bs1_ms"] = round(teacher_lat, 3)
    summary["task4_onnx"] = onnx_res

    print("[5/5] Combining Pruning & Distillation with Quantization...", flush=True)
    set_seed(42)
    pruned_teacher = copy.deepcopy(teacher)
    prune_global_and_finetune(pruned_teacher, train_loader, amount=0.75, epochs=2)
    pruned_acc = evaluate(pruned_teacher, test_loader)
    pruned_size = get_model_size_kb(pruned_teacher)
    pruned_lat = measure_latency_ms(pruned_teacher, batch_size=1)

    pruned_stat = apply_static_quantization(pruned_teacher, train_ds, backend, calib_samples=500, seed=42)
    pruned_stat_acc = evaluate(pruned_stat, test_loader)
    pruned_stat_size = get_model_size_kb(pruned_stat)
    pruned_stat_lat = measure_latency_ms(pruned_stat, batch_size=1)

    set_seed(42)
    student = StudentCNN()
    train_distilled(student, teacher, train_loader, epochs=4, lr=2e-3, T=4.0, alpha=0.5)
    dist_acc = evaluate(student, test_loader)
    dist_size = get_model_size_kb(student)
    dist_lat = measure_latency_ms(student, batch_size=1)

    dist_stat = apply_static_quantization(student, train_ds, backend, calib_samples=500, seed=42)
    dist_stat_acc = evaluate(dist_stat, test_loader)
    dist_stat_size = get_model_size_kb(dist_stat)
    dist_stat_lat = measure_latency_ms(dist_stat, batch_size=1)

    variants = [
        {"name": "Baseline (FP32)", "acc_pct": round(teacher_acc, 2), "size_kb": round(teacher_size, 1), "latency_ms": round(teacher_lat, 3)},
        {"name": "Pruned (75%)", "acc_pct": round(pruned_acc, 2), "size_kb": round(pruned_size, 1), "latency_ms": round(pruned_lat, 3)},
        {"name": "Distilled (FP32)", "acc_pct": round(dist_acc, 2), "size_kb": round(dist_size, 1), "latency_ms": round(dist_lat, 3)},
        {"name": "Dynamic Quant", "acc_pct": round(dyn_acc, 2), "size_kb": round(dyn_size, 1), "latency_ms": round(dyn_lat, 3)},
        {"name": "Static Quant", "acc_pct": round(stat_acc, 2), "size_kb": round(stat_size, 1), "latency_ms": round(stat_lat, 3)},
        {"name": "Pruned + Quant", "acc_pct": round(pruned_stat_acc, 2), "size_kb": round(pruned_stat_size, 1), "latency_ms": round(pruned_stat_lat, 3)},
        {"name": "Distilled + Quant", "acc_pct": round(dist_stat_acc, 2), "size_kb": round(dist_stat_size, 1), "latency_ms": round(dist_stat_lat, 3)},
    ]
    summary["task5_combined_table"] = variants

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974", "#64B5CD", "#DD8452"]

    for v, c in zip(variants, colors):
        ax1.scatter(v["latency_ms"], v["acc_pct"], s=110, color=c, label=v["name"], zorder=3)
        ax1.annotate(v["name"], (v["latency_ms"], v["acc_pct"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax1.set_xlabel("CPU Inference Latency, BS=1 (ms)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Accuracy vs. Latency")
    ax1.grid(True, alpha=0.3)

    for v, c in zip(variants, colors):
        ax2.scatter(v["size_kb"], v["acc_pct"], s=110, color=c, label=v["name"], zorder=3)
        ax2.annotate(v["name"], (v["size_kb"], v["acc_pct"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax2.set_xlabel("Model Size on Disk (KB)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("Accuracy vs. Model Size")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "quantization_tradeoffs.png", dpi=150)
    plt.close(fig)

    summary_path = RESULTS_DIR / "lab08_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Done! Summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()