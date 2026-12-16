import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score, mean_absolute_error, roc_auc_score
from torch.utils.data import DataLoader


def export_to_onnx_and_quantize(
    student: nn.Module,
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
):
    m = student.cpu().eval()
    dummy = torch.randn(1, 10, 5)

    torch.onnx.export(
        m,
        dummy,
        str(fp32_onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["telemetry_window"],
        output_names=["deg_loss_s", "pit_logit"],
        dynamic_axes={
            "telemetry_window": {0: "batch_size"},
            "deg_loss_s": {0: "batch_size"},
            "pit_logit": {0: "batch_size"},
        },
    )

    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        weight_type=QuantType.QUInt8,
    )


def evaluate_onnx(onnx_path: Path, loader: DataLoader, threshold: float = 0.5) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    all_deg_true, all_deg_pred = [], []
    all_pit_true, all_pit_prob = [], []

    for x, y_deg, y_pit in loader:
        deg_p, logit_p = sess.run(None, {"telemetry_window": x.numpy()})
        prob = 1.0 / (1.0 + np.exp(-logit_p))
        all_deg_true.append(y_deg.numpy())
        all_deg_pred.append(deg_p)
        all_pit_true.append(y_pit.numpy())
        all_pit_prob.append(prob)

    y_deg_t = np.concatenate(all_deg_true)
    y_deg_p = np.concatenate(all_deg_pred)
    y_pit_t = np.concatenate(all_pit_true)
    y_pit_p = np.concatenate(all_pit_prob)
    y_pit_bin = (y_pit_p >= threshold).astype(np.int32)

    return {
        "deg_mae_s": round(float(mean_absolute_error(y_deg_t, y_deg_p)), 4),
        "pit_f1": round(float(f1_score(y_pit_t, y_pit_bin, zero_division=0)), 4),
        "pit_roc_auc": round(float(roc_auc_score(y_pit_t, y_pit_p)), 4),
    }


@torch.no_grad()
def benchmark_pytorch_single(model: nn.Module, warmup: int = 20, iters: int = 200) -> dict:
    model.eval()
    x = torch.randn(1, 10, 5)
    for _ in range(warmup):
        _ = model(x)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = model(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


def benchmark_onnx_single(onnx_path: Path, warmup: int = 20, iters: int = 200) -> dict:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    x = {"telemetry_window": np.random.randn(1, 10, 5).astype(np.float32)}
    for _ in range(warmup):
        _ = sess.run(None, x)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = sess.run(None, x)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }