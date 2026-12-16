import copy
import platform

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


def get_quant_backend() -> str:
    arch = platform.machine().lower()
    if "arm" in arch or "aarch64" in arch:
        return "qnnpack"
    return "fbgemm"


def manual_symmetric_quant_dequant(w: torch.Tensor, bits: int, per_channel: bool = False):
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    if per_channel and w.ndim >= 2:
        reduce_dims = tuple(range(1, w.ndim))
        max_val = w.abs().amax(dim=reduce_dims, keepdim=True).clamp(min=1e-8)
    else:
        max_val = w.abs().max().clamp(min=1e-8)
    scale = max_val / float(qmax)
    q = torch.clamp(torch.round(w / scale), qmin, qmax)
    w_hat = q * scale
    mse = torch.mean((w - w_hat) ** 2).item()
    return mse


def run_manual_tensor_quantization(weight_tensor: torch.Tensor) -> dict:
    w = weight_tensor.detach().cpu().float()
    results = {}
    for bits in [8, 4, 2]:
        mse_pt = manual_symmetric_quant_dequant(w, bits=bits, per_channel=False)
        mse_pc = manual_symmetric_quant_dequant(w, bits=bits, per_channel=True)
        results[f"{bits}_bit"] = {
            "per_tensor_mse": round(mse_pt, 8),
            "per_channel_mse": round(mse_pc, 8),
            "mse_reduction_ratio": round(mse_pt / max(mse_pc, 1e-12), 2),
        }
    return results


def apply_dynamic_quantization(model: nn.Module, backend: str) -> nn.Module:
    torch.backends.quantized.engine = backend
    m = copy.deepcopy(model).cpu().eval()
    q_model = torch.ao.quantization.quantize_dynamic(
        m,
        {nn.Linear},
        dtype=torch.qint8,
    )
    return q_model


def apply_static_quantization(
    model: nn.Module,
    train_ds,
    backend: str,
    calib_samples: int = 500,
    seed: int = 42,
) -> nn.Module:
    torch.backends.quantized.engine = backend
    m = copy.deepcopy(model).cpu().eval()
    m.fuse_model()
    m.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    torch.ao.quantization.prepare(m, inplace=True)

    g = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_ds), generator=g)[:calib_samples].tolist()
    calib_loader = DataLoader(Subset(train_ds, indices), batch_size=64, shuffle=False, num_workers=0)

    with torch.no_grad():
        for x, _ in calib_loader:
            _ = m(x)

    torch.ao.quantization.convert(m, inplace=True)
    return m