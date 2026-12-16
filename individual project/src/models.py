import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, mean_absolute_error, roc_auc_score
from torch.utils.data import DataLoader


class Teacher1DCNN(nn.Module):
    def __init__(self, in_channels: int = 10):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.deg_head = nn.Linear(128, 1)
        self.pit_head = nn.Linear(128, 1)

    def forward(self, x):
        h = self.backbone(x)
        deg = self.deg_head(h).squeeze(-1)
        pit_logit = self.pit_head(h).squeeze(-1)
        return deg, pit_logit


class Student1DCNN(nn.Module):
    def __init__(self, in_channels: int = 10):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv1d(in_channels, 24, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(24, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.deg_head = nn.Linear(32, 1)
        self.pit_head = nn.Linear(32, 1)

    def forward(self, x):
        h = self.backbone(x)
        deg = self.deg_head(h).squeeze(-1)
        pit_logit = self.pit_head(h).squeeze(-1)
        return deg, pit_logit


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def train_baseline(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 12,
    lr: float = 2e-3,
    pos_weight_val: float = 4.5,
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    huber = nn.SmoothL1Loss(beta=0.25)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val]))

    best_score = -1e9
    best_state = None

    for _ in range(epochs):
        model.train()
        for x, y_deg, y_pit in train_loader:
            optimizer.zero_grad()
            pred_deg, pred_logit = model(x)
            loss = huber(pred_deg, y_deg) + 0.6 * bce(pred_logit, y_pit)
            loss.backward()
            optimizer.step()
        scheduler.step()

        metrics = evaluate_pytorch(model, val_loader)
        score = metrics["pit_f1"] - 0.5 * metrics["deg_mae_s"]
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)


def train_distilled_student(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 12,
    lr: float = 3e-3,
    pos_weight_val: float = 4.5,
    temp: float = 3.0,
    alpha: float = 0.5,
):
    teacher.eval()
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    huber = nn.SmoothL1Loss(beta=0.25)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val]))

    best_score = -1e9
    best_state = None

    for _ in range(epochs):
        student.train()
        for x, y_deg, y_pit in train_loader:
            optimizer.zero_grad()
            s_deg, s_logit = student(x)
            with torch.no_grad():
                t_deg, t_logit = teacher(x)

            loss_deg_hard = huber(s_deg, y_deg)
            loss_deg_soft = F.mse_loss(s_deg, t_deg)
            loss_deg = alpha * loss_deg_hard + (1.0 - alpha) * loss_deg_soft

            loss_pit_hard = bce(s_logit, y_pit)
            t_prob = torch.sigmoid(t_logit / temp)
            loss_pit_soft = F.binary_cross_entropy_with_logits(s_logit / temp, t_prob) * (temp ** 2)
            loss_pit = alpha * loss_pit_hard + (1.0 - alpha) * loss_pit_soft

            loss = loss_deg + 0.6 * loss_pit
            loss.backward()
            optimizer.step()
        scheduler.step()

        metrics = evaluate_pytorch(student, val_loader)
        score = metrics["pit_f1"] - 0.5 * metrics["deg_mae_s"]
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}

    if best_state is not None:
        student.load_state_dict(best_state)


@torch.no_grad()
def evaluate_pytorch(model: nn.Module, loader: DataLoader, threshold: float = 0.5) -> dict:
    model.eval()
    all_deg_true, all_deg_pred = [], []
    all_pit_true, all_pit_prob = [], []

    for x, y_deg, y_pit in loader:
        pred_deg, pred_logit = model(x)
        prob = torch.sigmoid(pred_logit)
        all_deg_true.append(y_deg.numpy())
        all_deg_pred.append(pred_deg.numpy())
        all_pit_true.append(y_pit.numpy())
        all_pit_prob.append(prob.numpy())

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