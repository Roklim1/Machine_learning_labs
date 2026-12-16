import json
import os
import platform
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch

from .benchmarks import (
    benchmark_batch_scaling,
    benchmark_single_sample_latency,
    benchmark_thread_scaling,
    compare_pytorch_vs_onnx,
)
from .model import FashionCNN, get_dataloaders
from .roofline_carbon import estimate_energy_and_carbon, run_roofline_experiments


LAB_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_ROOT / "results"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(42)

    logical_cores = os.cpu_count() or 4
    physical_cores = psutil.cpu_count(logical=False) or logical_cores
    ram_gb = round(psutil.virtual_memory().total / (1024.0 ** 3), 1)
    max_threads = logical_cores

    protocol = {
        "workload": "Single-sample inference (1x1x28x28) on Fashion-MNIST CNN",
        "metrics": ["latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "throughput_samples_per_sec"],
        "warmup_iters": 10,
        "measurement_repetitions": 100,
        "seed": 42,
        "hardware": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "physical_cores": physical_cores,
            "logical_cores": logical_cores,
            "ram_gb": ram_gb,
        },
        "controlled_conditions": [
            "Laptop plugged into AC power, background apps closed",
            "Fixed random seed = 42 and deterministic input tensor",
            "10 warm-up iterations discarded before 100 timed repetitions",
            "Explicit torch.set_num_threads() control per experiment",
        ],
    }

    summary = {"task1_protocol": protocol}

    print("[1/6] Running CodeCarbon training & inference energy/carbon estimation...", flush=True)
    torch.set_num_threads(max_threads)
    train_loader, test_loader = get_dataloaders(LAB_ROOT, batch_size=512)
    model = FashionCNN()
    carbon_res = estimate_energy_and_carbon(model, train_loader, test_loader, RESULTS_DIR, train_epochs_count=2)
    summary["task6_codecarbon"] = carbon_res

    print("[2/6] Measuring single-sample latency percentiles & cold-start...", flush=True)
    torch.set_num_threads(max_threads)
    single_res = benchmark_single_sample_latency(model, warmup=10, repetitions=100, seed=42)
    raw_warm = single_res.pop("raw_warm_ms")
    raw_cold = single_res.pop("raw_cold_ms")
    summary["task2_single_sample"] = single_res

    print("[3/6] Measuring throughput scaling across batch sizes...", flush=True)
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    batch_res = benchmark_batch_scaling(model, batch_sizes=batch_sizes, warmup=10, repetitions=60, seed=42)
    summary["task3_batch_scaling"] = batch_res

    print("[4/6] Measuring CPU thread scaling...", flush=True)
    thread_candidates = [1, 2, 4, 8, max_threads]
    thread_counts = sorted(set(t for t in thread_candidates if t <= max_threads))
    thread_res = benchmark_thread_scaling(model, thread_counts=thread_counts, batch_size=64, warmup=10, repetitions=60, seed=42)
    summary["task4_thread_scaling"] = thread_res

    print("[5/6] Running roofline microbenchmarks (matmul vs element-wise add)...", flush=True)
    torch.set_num_threads(max_threads)
    roofline_res = run_roofline_experiments(
        matmul_sizes=[128, 256, 512, 1024, 2048],
        add_elements=16_777_216,
        warmup=10,
        iters=40,
        seed=42,
    )
    summary["task5_roofline"] = roofline_res

    print("[6/6] Comparing PyTorch vs ONNX Runtime under identical protocol...", flush=True)
    onnx_path = RESULTS_DIR / "fashion_cnn.onnx"
    rt_comp = compare_pytorch_vs_onnx(
        model,
        onnx_path=onnx_path,
        num_threads=max_threads,
        runs=5,
        warmup=10,
        repetitions=100,
        seed=42,
    )
    summary["task7_runtime_comparison"] = rt_comp

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    ax.hist(raw_warm, bins=20, color="#4C72B0", edgecolor="black", alpha=0.8)
    ax.axvline(single_res["p50_ms"], color="#55A868", linestyle="--", linewidth=1.8, label=f"p50 = {single_res['p50_ms']:.3f} ms")
    ax.axvline(single_res["p95_ms"], color="#DD8452", linestyle="--", linewidth=1.8, label=f"p95 = {single_res['p95_ms']:.3f} ms")
    ax.axvline(single_res["p99_ms"], color="#C44E52", linestyle="--", linewidth=1.8, label=f"p99 = {single_res['p99_ms']:.3f} ms")
    ax.set_title(f"Single-Sample Latency (Cold 1st = {raw_cold[0]:.3f} ms)")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    bs_vals = [r["batch_size"] for r in batch_res]
    tp_vals = [r["throughput_samples_per_sec"] for r in batch_res]
    ax.plot(bs_vals, tp_vals, marker="o", linewidth=2, color="#55A868")
    ax.set_xscale("log", base=2)
    ax.set_xticks(bs_vals)
    ax.set_xticklabels([str(b) for b in bs_vals])
    ax.set_title("Throughput vs. Batch Size")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Throughput (samples/sec)")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    t_vals = [r["threads"] for r in thread_res]
    sp_vals = [r["achieved_speedup"] for r in thread_res]
    id_vals = [r["ideal_speedup"] for r in thread_res]
    ax.plot(t_vals, sp_vals, marker="o", linewidth=2, color="#4C72B0", label="Achieved Speedup")
    ax.plot(t_vals, id_vals, linestyle="--", linewidth=1.8, color="#C44E52", label="Ideal Linear Speedup")
    ax.set_xticks(t_vals)
    ax.set_title("CPU Thread Scaling (Batch Size = 64)")
    ax.set_xlabel("Number of Threads")
    ax.set_ylabel("Speedup (x)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    peak_gflops = roofline_res["peak_observed_gflops"]
    peak_bw = roofline_res["peak_observed_bandwidth_gbs"]
    ai_grid = np.logspace(-2, 3, 200)
    roof = np.minimum(peak_gflops, ai_grid * peak_bw)
    ax.loglog(ai_grid, roof, color="black", linewidth=2, label="Empirical Roofline")
    for r in roofline_res["matmul"]:
        ax.scatter(r["arithmetic_intensity_flops_per_byte"], r["achieved_gflops"], s=70, label=f"MatMul {r['n']}")
    add_info = roofline_res["elementwise_add"]
    ax.scatter(
        add_info["arithmetic_intensity_flops_per_byte"],
        add_info["achieved_gflops"],
        s=90,
        marker="s",
        color="#C44E52",
        label="Element-wise Add",
    )
    ax.set_title("Empirical Roofline Plot")
    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
    ax.set_ylabel("Performance (GFLOP/s)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "lab09_benchmarks.png", dpi=150)
    plt.close(fig)

    summary_path = RESULTS_DIR / "lab09_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Done! Summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()