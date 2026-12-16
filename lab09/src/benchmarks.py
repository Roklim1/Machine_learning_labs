import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn


@torch.no_grad()
def benchmark_single_sample_latency(
    model: nn.Module,
    warmup: int = 10,
    repetitions: int = 100,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    model.eval()
    x = torch.randn(1, 1, 28, 28)

    cold_latencies_ms = []
    for _ in range(warmup):
        t0 = time.perf_counter()
        _ = model(x)
        cold_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    warm_latencies_ms = []
    for _ in range(repetitions):
        t0 = time.perf_counter()
        _ = model(x)
        warm_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(warm_latencies_ms)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean_ms = float(np.mean(arr))
    std_ms = float(np.std(arr))
    throughput_sps = 1000.0 / p50

    return {
        "first_cold_call_ms": round(cold_latencies_ms[0], 4),
        "warmup_mean_ms": round(float(np.mean(cold_latencies_ms)), 4),
        "cold_to_p50_ratio": round(cold_latencies_ms[0] / max(p50, 1e-9), 2),
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "p99_ms": round(p99, 4),
        "mean_ms": round(mean_ms, 4),
        "std_ms": round(std_ms, 4),
        "throughput_samples_per_sec": round(throughput_sps, 1),
        "raw_warm_ms": [round(v, 4) for v in warm_latencies_ms],
        "raw_cold_ms": [round(v, 4) for v in cold_latencies_ms],
    }


@torch.no_grad()
def benchmark_batch_scaling(
    model: nn.Module,
    batch_sizes: list,
    warmup: int = 10,
    repetitions: int = 60,
    seed: int = 42,
) -> list:
    torch.manual_seed(seed)
    model.eval()
    results = []

    for bs in batch_sizes:
        x = torch.randn(bs, 1, 28, 28)
        for _ in range(warmup):
            _ = model(x)
        times_ms = []
        for _ in range(repetitions):
            t0 = time.perf_counter()
            _ = model(x)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        p50_ms = float(np.percentile(times_ms, 50))
        throughput = (bs / p50_ms) * 1000.0
        results.append(
            {
                "batch_size": bs,
                "p50_batch_ms": round(p50_ms, 4),
                "latency_per_sample_ms": round(p50_ms / bs, 4),
                "throughput_samples_per_sec": round(throughput, 1),
            }
        )

    for i in range(1, len(results)):
        prev_tp = results[i - 1]["throughput_samples_per_sec"]
        curr_tp = results[i]["throughput_samples_per_sec"]
        results[i]["gain_vs_prev_pct"] = round(((curr_tp - prev_tp) / prev_tp) * 100.0, 1)
    results[0]["gain_vs_prev_pct"] = 0.0
    return results


@torch.no_grad()
def benchmark_thread_scaling(
    model: nn.Module,
    thread_counts: list,
    batch_size: int = 64,
    warmup: int = 10,
    repetitions: int = 60,
    seed: int = 42,
) -> list:
    torch.manual_seed(seed)
    model.eval()
    x = torch.randn(batch_size, 1, 28, 28)
    results = []
    base_latency = None

    for t in thread_counts:
        torch.set_num_threads(t)
        for _ in range(warmup):
            _ = model(x)
        times_ms = []
        for _ in range(repetitions):
            t0 = time.perf_counter()
            _ = model(x)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        p50_ms = float(np.percentile(times_ms, 50))
        if base_latency is None:
            base_latency = p50_ms
        speedup = base_latency / p50_ms
        results.append(
            {
                "threads": t,
                "p50_batch64_ms": round(p50_ms, 4),
                "achieved_speedup": round(speedup, 2),
                "ideal_speedup": float(t),
                "efficiency_pct": round((speedup / float(t)) * 100.0, 1),
            }
        )
    return results


def compare_pytorch_vs_onnx(
    model: nn.Module,
    onnx_path: Path,
    num_threads: int,
    runs: int = 5,
    warmup: int = 10,
    repetitions: int = 100,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    m = model.cpu().eval()
    dummy = torch.randn(1, 1, 28, 28)

    torch.onnx.export(
        m,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_in = {"input": dummy.numpy()}

    pt_run_p50s = []
    ort_run_p50s = []

    with torch.no_grad():
        for _ in range(runs):
            for _ in range(warmup):
                _ = m(dummy)
            t_pt = []
            for _ in range(repetitions):
                t0 = time.perf_counter()
                _ = m(dummy)
                t_pt.append((time.perf_counter() - t0) * 1000.0)
            pt_run_p50s.append(float(np.percentile(t_pt, 50)))

            for _ in range(warmup):
                _ = session.run(None, ort_in)
            t_ort = []
            for _ in range(repetitions):
                t0 = time.perf_counter()
                _ = session.run(None, ort_in)
                t_ort.append((time.perf_counter() - t0) * 1000.0)
            ort_run_p50s.append(float(np.percentile(t_ort, 50)))

    pt_mean = float(np.mean(pt_run_p50s))
    pt_std = float(np.std(pt_run_p50s))
    ort_mean = float(np.mean(ort_run_p50s))
    ort_std = float(np.std(ort_run_p50s))
    diff_ms = abs(pt_mean - ort_mean)
    combined_noise_ms = pt_std + ort_std

    return {
        "threads_used": num_threads,
        "independent_runs": runs,
        "pytorch_p50_runs_ms": [round(v, 4) for v in pt_run_p50s],
        "onnx_p50_runs_ms": [round(v, 4) for v in ort_run_p50s],
        "pytorch_mean_p50_ms": round(pt_mean, 4),
        "pytorch_run_std_ms": round(pt_std, 4),
        "onnx_mean_p50_ms": round(ort_mean, 4),
        "onnx_run_std_ms": round(ort_std, 4),
        "speedup_ratio": round(pt_mean / max(ort_mean, 1e-9), 2),
        "abs_diff_ms": round(diff_ms, 4),
        "combined_run_std_ms": round(combined_noise_ms, 4),
        "exceeds_run_to_run_variation": bool(diff_ms > 2.0 * max(combined_noise_ms, 1e-6)),
    }