import io
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class TeacherCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(256, num_classes)
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = torch.flatten(x, 1)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)

    def fuse_model(self):
        torch.ao.quantization.fuse_modules(
            self,
            [
                ["conv1", "bn1", "relu1"],
                ["conv2", "bn2", "relu2"],
                ["conv3", "bn3", "relu3"],
                ["fc1", "relu4"],
            ],
            inplace=True,
        )


class StudentCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 3 * 3, 128)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = torch.flatten(x, 1)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)

    def fuse_model(self):
        torch.ao.quantization.fuse_modules(
            self,
            [
                ["conv1", "bn1", "relu1"],
                ["conv2", "bn2", "relu2"],
                ["conv3", "bn3", "relu3"],
                ["fc1", "relu4"],
            ],
            inplace=True,
        )


def get_dataloaders(lab_root: Path, batch_size: int = 512):
    lab06_data = lab_root.parent / "lab06" / "data"
    root = lab06_data if (lab06_data / "FashionMNIST").exists() else (lab_root / "data")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ]
    )
    train_ds = datasets.FashionMNIST(root=str(root), train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root=str(root), train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_ds, train_loader, test_loader


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def get_model_size_kb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1024.0


@torch.no_grad()
def measure_latency_ms(model: nn.Module, batch_size: int = 1, warmup: int = 20, iters: int = 100) -> float:
    model.eval()
    x = torch.randn(batch_size, 1, 28, 28)
    for _ in range(warmup):
        _ = model(x)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x)
    return ((time.perf_counter() - t0) / iters) * 1000.0


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return (correct / total) * 100.0


def train_standard(model: nn.Module, train_loader: DataLoader, epochs: int = 4, lr: float = 2e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()


def train_distilled(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader,
    epochs: int = 4,
    lr: float = 2e-3,
    T: float = 4.0,
    alpha: float = 0.5,
):
    teacher.eval()
    ce = nn.CrossEntropyLoss()
    kl = nn.KLDivLoss(reduction="batchmean")
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for _ in range(epochs):
        student.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            s_logits = student(x)
            with torch.no_grad():
                t_logits = teacher(x)
            loss_h = ce(s_logits, y)
            loss_s = kl(F.log_softmax(s_logits / T, dim=1), F.softmax(t_logits / T, dim=1))
            loss = alpha * loss_h + (1.0 - alpha) * (T ** 2) * loss_s
            loss.backward()
            optimizer.step()
        scheduler.step()


def prune_global_and_finetune(model: nn.Module, train_loader: DataLoader, amount: float = 0.75, epochs: int = 2):
    params = [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=amount)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    for m, name in params:
        prune.remove(m, name)
    return model