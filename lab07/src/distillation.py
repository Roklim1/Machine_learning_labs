import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .models import (
    CompactStudentCNN,
    count_parameters,
    estimate_macs_m,
    evaluate,
    get_dense_size_kb,
    measure_latency_ms,
    train_standard,
)


def train_with_distillation(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader,
    epochs: int = 6,
    lr: float = 1e-3,
    T: float = 4.0,
    alpha: float = 0.5,
):
    teacher.eval()
    ce_criterion = nn.CrossEntropyLoss()
    kl_criterion = nn.KLDivLoss(reduction="batchmean")
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for _ in range(epochs):
        student.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            student_logits = student(x)
            with torch.no_grad():
                teacher_logits = teacher(x)

            hard_loss = ce_criterion(student_logits, y)
            soft_loss = kl_criterion(
                F.log_softmax(student_logits / T, dim=1),
                F.softmax(teacher_logits / T, dim=1),
            )
            loss = alpha * hard_loss + (1.0 - alpha) * (T ** 2) * soft_loss
            loss.backward()
            optimizer.step()
        scheduler.step()


def run_distillation_study(
    teacher: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    set_seed_fn,
) -> dict:
    set_seed_fn(42)
    student_standalone = CompactStudentCNN()
    t_s0 = time.perf_counter()
    train_standard(student_standalone, train_loader, epochs=6, lr=1e-3)
    standalone_time_s = time.perf_counter() - t_s0
    standalone_acc = evaluate(student_standalone, test_loader)

    set_seed_fn(42)
    student_distilled = CompactStudentCNN()
    t_d0 = time.perf_counter()
    train_with_distillation(
        student_distilled, teacher, train_loader, epochs=6, lr=1e-3, T=4.0, alpha=0.5
    )
    distilled_time_s = time.perf_counter() - t_d0
    distilled_acc = evaluate(student_distilled, test_loader)

    student_params, _ = count_parameters(student_distilled)

    return {
        "student_params": student_params,
        "student_size_kb": round(get_dense_size_kb(student_distilled), 1),
        "student_latency_bs1_ms": round(measure_latency_ms(student_distilled, batch_size=1), 3),
        "student_latency_bs64_ms": round(measure_latency_ms(student_distilled, batch_size=64), 3),
        "student_macs_millions": round(estimate_macs_m(student_distilled), 2),
        "standalone_student_acc_pct": round(standalone_acc, 2),
        "standalone_train_time_s": round(standalone_time_s, 1),
        "distilled_student_acc_pct": round(distilled_acc, 2),
        "distilled_train_time_s": round(distilled_time_s, 1),
        "kd_gain_pct": round(distilled_acc - standalone_acc, 2),
        "hyperparams": {"T": 4.0, "alpha": 0.5, "epochs": 6},
    }