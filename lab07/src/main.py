import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .distillation import run_distillation_study
from .models import (
    OversizedCNN,
    count_parameters,
    estimate_macs_m,
    evaluate,
    get_dataloaders,
    get_dense_size_kb,
    get_sparse_size_kb,
    measure_latency_ms,
    train_standard,
)
from .pruning import run_pruning_experiments


LAB_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_ROOT / "results"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(42)

    train_loader, test_loader = get_dataloaders(LAB_ROOT, batch_size=128)
    summary = {}

    print("[1/4] Training oversized baseline CNN (~1M parameters)...", flush=True)
    teacher = OversizedCNN()
    t0 = time.perf_counter()
    train_standard(teacher, train_loader, epochs=6, lr=1e-3)
    train_time_s = time.perf_counter() - t0

    teacher_acc = evaluate(teacher, test_loader)
    teacher_params, _ = count_parameters(teacher)
    teacher_metrics = {
        "total_params": teacher_params,
        "test_acc_pct": round(teacher_acc, 2),
        "dense_size_kb": round(get_dense_size_kb(teacher), 1),
        "sparse_size_kb": round(get_sparse_size_kb(teacher), 1),
        "latency_bs1_ms": round(measure_latency_ms(teacher, batch_size=1), 3),
        "latency_bs64_ms": round(measure_latency_ms(teacher, batch_size=64), 3),
        "macs_millions": round(estimate_macs_m(teacher), 2),
        "train_time_s": round(train_time_s, 1),
    }
    summary["task1_baseline_teacher"] = teacher_metrics
    print(
        f"   -> Teacher: params={teacher_params:,}, acc={teacher_acc:.2f}%, "
        f"size={teacher_metrics['dense_size_kb']} KB, lat={teacher_metrics['latency_bs1_ms']} ms",
        flush=True,
    )

    print("[2/4] Running magnitude pruning (global, layer-wise, structured)...", flush=True)
    pruning_res = run_pruning_experiments(
        teacher, teacher_metrics, train_loader, test_loader, RESULTS_DIR, set_seed
    )
    summary["task2_3_pruning"] = pruning_res

    print("[3/4] Training Student (~100k params) without & with Teacher distillation...", flush=True)
    kd_res = run_distillation_study(teacher, train_loader, test_loader, set_seed)
    summary["task4_distillation"] = kd_res

    print("[4/4] Generating summary comparison chart and JSON...", flush=True)
    p90 = next(r for r in pruning_res["global_unstructured"] if r["target_sparsity"] == 0.9)
    s50 = next(r for r in pruning_res["structured_l2"] if r["target_sparsity"] == 0.5)

    labels = [
        "Teacher\n(Baseline)",
        "Global Pruned\n(90% Sparse)",
        "Struct. Pruned\n(50% Filters)",
        "Student\n(No KD)",
        "Student\n(Distilled)",
    ]
    accs = [
        teacher_metrics["test_acc_pct"],
        p90["acc_after_ft_pct"],
        s50["acc_after_ft_pct"],
        kd_res["standalone_student_acc_pct"],
        kd_res["distilled_student_acc_pct"],
    ]
    lats = [
        teacher_metrics["latency_bs1_ms"],
        p90["latency_bs1_ms"],
        s50["physically_pruned_latency_bs1_ms"],
        kd_res["student_latency_bs1_ms"],
        kd_res["student_latency_bs1_ms"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    bars1 = ax1.bar(labels, accs, color=["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"], width=0.55)
    ax1.set_ylim(min(accs) - 2.0, max(accs) + 1.5)
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Model Accuracy Comparison")
    ax1.grid(axis="y", alpha=0.3)
    for b, v in zip(bars1, accs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}%", ha="center", fontsize=9)

    bars2 = ax2.bar(labels, lats, color=["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"], width=0.55)
    ax2.set_ylabel("CPU Inference Latency, BS=1 (ms)")
    ax2.set_title("Real Inference Latency Comparison")
    ax2.grid(axis="y", alpha=0.3)
    for b, v in zip(bars2, lats):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f} ms", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    summary_path = RESULTS_DIR / "lab07_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Done! Summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()