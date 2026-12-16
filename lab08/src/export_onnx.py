import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn


def export_and_benchmark_onnx(
    model: nn.Module,
    onnx_path: Path,
    warmup: int = 20,
    iters: int = 100,
) -> dict:
    m = model.cpu().eval()
    dummy_input = torch.randn(1, 1, 28, 28)

    torch.onnx.export(
        m,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    with torch.no_grad():
        pt_out = m(dummy_input).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = {"input": dummy_input.numpy()}
    ort_out = session.run(None, ort_inputs)[0]

    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    matches_1e4 = bool(max_abs_diff <= 1e-4)

    for _ in range(warmup):
        _ = session.run(None, ort_inputs)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = session.run(None, ort_inputs)
    ort_latency_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    onnx_size_kb = onnx_path.stat().st_size / 1024.0

    return {
        "onnx_file": onnx_path.name,
        "onnx_size_kb": round(onnx_size_kb, 1),
        "max_abs_diff": round(max_abs_diff, 8),
        "within_1e4": matches_1e4,
        "ort_latency_bs1_ms": round(ort_latency_ms, 3),
    }