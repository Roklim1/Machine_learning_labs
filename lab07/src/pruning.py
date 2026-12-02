import copy
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader

from .models import (
    count_parameters,
    estimate_macs_m,
    evaluate,
    get_dense_size_kb,
    get_sparse_size_kb,
    measure_latency_ms,
)


def get_prunable_layers(model: nn.Module):
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def apply_unstructured_pruning(model: nn.Module, amount: float, mode: str = "global"):
    if amount <= 0.0:
        return
    params_to_prune = get_prunable_layers(model)
    if mode == "global":
        prune.global_unstructured(
            params_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=amount,
        )
    elif mode == "layerwise":
        for module, param_name in params_to_prune:
            prune.l1_unstructured(module, name=param_name, amount=amount)


def apply_structured_pruning(model: nn.Module, amount: float):
    if amount <= 0.0:
        return
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            prune.ln_structured(m, name="weight", amount=amount, n=2, dim=0)


def make_pruning_permanent(model: nn.Module):
    for module, param_name in get_prunable_layers(model):
        if prune.is_pruned(module):
            prune.remove(module, param_name)


def build_physically_slimmer_cnn(amount: float) -> nn.Module:
    keep_ratio = 1.0 - amount
    c1 = max(1, int(round(64 * keep_ratio)))
    c2 = max(1, int(round(128 * keep_ratio)))
    c3 = max(1, int(round(256 * keep_ratio)))

    class SlimStructuredCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(c1)
            self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(c2)
            self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm2d(c3)
            self.pool = nn.MaxPool2d(2, 2)
            self.fc1 = nn.Linear(c3 * 3 * 3, 256)
            self.fc2 = nn.Linear(256, 10)

        def forward(self, x):
            x = self.pool(F.relu(self.bn1(self.conv1(x))))
            x = self.pool(F.relu(self.bn2(self.conv2(x))))
            x = self.pool(F.relu(self.bn3(self.conv3(x))))
            x = x.view(x.size(0), -1)
            x = F.relu(self.fc1(x))
            return self.fc2(x)

    return SlimStructuredCNN()


def finetune_pruned(model: nn.Module, train_loader: DataLoader, epochs: int = 3, lr: float = 3e-4):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()


def run_pruning_experiments(
    teacher: nn.Module,
    teacher_metrics: dict,
    train_loader: DataLoader,
    test_loader: DataLoader,
    results_dir: Path,
    set_seed_fn,
) -> dict:
    unstruct_sparsities = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
    struct_sparsities = [0.0, 0.10, 0.25, 0.50]

    global_results = []
    layerwise_results = []

    for sp in unstruct_sparsities:
        if sp == 0.0:
            base_entry = {
                "target_sparsity": 0.0,
                "actual_zero_pct": 0.0,
                "acc_before_ft_pct": teacher_metrics["test_acc_pct"],
                "acc_after_ft_pct": teacher_metrics["test_acc_pct"],
                "dense_size_kb": teacher_metrics["dense_size_kb"],
                "sparse_size_kb": teacher_metrics["sparse_size_kb"],
                "latency_bs1_ms": teacher_metrics["latency_bs1_ms"],
                "nonzero_macs_m": teacher_metrics["macs_millions"],
            }
            global_results.append(dict(base_entry))
            layerwise_results.append(dict(base_entry))
            continue

        print(f"   -> Global unstructured sparsity={sp:.2f}...", flush=True)
        set_seed_fn(42)
        m_glob = copy.deepcopy(teacher)
        apply_unstructured_pruning(m_glob, amount=sp, mode="global")
        acc_before = evaluate(m_glob, test_loader)
        finetune_pruned(m_glob, train_loader, epochs=3, lr=3e-4)
        acc_after = evaluate(m_glob, test_loader)
        make_pruning_permanent(m_glob)

        tot_p, nz_p = count_parameters(m_glob)
        global_results.append(
            {
                "target_sparsity": sp,
                "actual_zero_pct": round((1.0 - nz_p / tot_p) * 100.0, 2),
                "acc_before_ft_pct": round(acc_before, 2),
                "acc_after_ft_pct": round(acc_after, 2),
                "dense_size_kb": round(get_dense_size_kb(m_glob), 1),
                "sparse_size_kb": round(get_sparse_size_kb(m_glob), 1),
                "latency_bs1_ms": round(measure_latency_ms(m_glob, batch_size=1), 3),
                "nonzero_macs_m": round(estimate_macs_m(m_glob), 2),
            }
        )

        print(f"   -> Layer-wise unstructured sparsity={sp:.2f}...", flush=True)
        set_seed_fn(42)
        m_lay = copy.deepcopy(teacher)
        apply_unstructured_pruning(m_lay, amount=sp, mode="layerwise")
        acc_before_l = evaluate(m_lay, test_loader)
        finetune_pruned(m_lay, train_loader, epochs=3, lr=3e-4)
        acc_after_l = evaluate(m_lay, test_loader)
        make_pruning_permanent(m_lay)

        tot_pl, nz_pl = count_parameters(m_lay)
        layerwise_results.append(
            {
                "target_sparsity": sp,
                "actual_zero_pct": round((1.0 - nz_pl / tot_pl) * 100.0, 2),
                "acc_before_ft_pct": round(acc_before_l, 2),
                "acc_after_ft_pct": round(acc_after_l, 2),
                "dense_size_kb": round(get_dense_size_kb(m_lay), 1),
                "sparse_size_kb": round(get_sparse_size_kb(m_lay), 1),
                "latency_bs1_ms": round(measure_latency_ms(m_lay, batch_size=1), 3),
                "nonzero_macs_m": round(estimate_macs_m(m_lay), 2),
            }
        )

    structured_results = []
    for sp in struct_sparsities:
        if sp == 0.0:
            structured_results.append(
                {
                    "target_sparsity": 0.0,
                    "actual_zero_pct": 0.0,
                    "acc_before_ft_pct": teacher_metrics["test_acc_pct"],
                    "acc_after_ft_pct": teacher_metrics["test_acc_pct"],
                    "masked_dense_size_kb": teacher_metrics["dense_size_kb"],
                    "masked_latency_bs1_ms": teacher_metrics["latency_bs1_ms"],
                    "physically_pruned_size_kb": teacher_metrics["dense_size_kb"],
                    "physically_pruned_latency_bs1_ms": teacher_metrics["latency_bs1_ms"],
                    "nonzero_macs_m": teacher_metrics["macs_millions"],
                }
            )
            continue

        print(f"   -> Structured L2 filter pruning sparsity={sp:.2f}...", flush=True)
        set_seed_fn(42)
        m_str = copy.deepcopy(teacher)
        apply_structured_pruning(m_str, amount=sp)
        acc_before_s = evaluate(m_str, test_loader)
        finetune_pruned(m_str, train_loader, epochs=3, lr=3e-4)
        acc_after_s = evaluate(m_str, test_loader)
        make_pruning_permanent(m_str)

        tot_ps, nz_ps = count_parameters(m_str)
        slim_struct = build_physically_slimmer_cnn(amount=sp)

        structured_results.append(
            {
                "target_sparsity": sp,
                "actual_zero_pct": round((1.0 - nz_ps / tot_ps) * 100.0, 2),
                "acc_before_ft_pct": round(acc_before_s, 2),
                "acc_after_ft_pct": round(acc_after_s, 2),
                "masked_dense_size_kb": round(get_dense_size_kb(m_str), 1),
                "masked_latency_bs1_ms": round(measure_latency_ms(m_str, batch_size=1), 3),
                "physically_pruned_size_kb": round(get_dense_size_kb(slim_struct), 1),
                "physically_pruned_latency_bs1_ms": round(measure_latency_ms(slim_struct, batch_size=1), 3),
                "nonzero_macs_m": round(estimate_macs_m(m_str), 2),
            }
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    g_sp = [r["target_sparsity"] * 100 for r in global_results]
    s_sp = [r["target_sparsity"] * 100 for r in structured_results]

    ax1.plot(g_sp, [r["acc_before_ft_pct"] for r in global_results], marker="x", linestyle=":", color="gray", label="Global (Before FT)")
    ax1.plot(g_sp, [r["acc_after_ft_pct"] for r in global_results], marker="o", linewidth=2, label="Global Unstructured (After FT)")
    ax1.plot(g_sp, [r["acc_after_ft_pct"] for r in layerwise_results], marker="s", linestyle="--", linewidth=2, label="Layer-wise Unstructured (After FT)")
    ax1.plot(s_sp, [r["acc_after_ft_pct"] for r in structured_results], marker="^", linewidth=2, color="tab:red", label="Structured L2 Filters (After FT)")
    ax1.set_xlabel("Target Sparsity (%)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Accuracy vs. Sparsity")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(g_sp, [r["dense_size_kb"] for r in global_results], marker="o", linewidth=2, label="Dense state_dict (KB)")
    ax2.plot(g_sp, [r["sparse_size_kb"] for r in global_results], marker="s", linewidth=2, color="tab:green", label="COO Sparse state_dict (KB)")
    ax2.set_xlabel("Global Unstructured Sparsity (%)")
    ax2.set_ylabel("Serialized Model Size (KB)")
    ax2.set_title("On-Disk Size: Dense vs. Sparse Format")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(results_dir / "pruning_accuracy_and_size.png", dpi=150)
    plt.close(fig)

    return {
        "global_unstructured": global_results,
        "layerwise_unstructured": layerwise_results,
        "structured_l2": structured_results,
    }