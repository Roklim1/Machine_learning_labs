import io
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class OversizedCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(256 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class CompactStudentCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 3 * 3, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def get_dataloaders(lab_root: Path, batch_size: int = 128):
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
    return train_loader, test_loader


def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    nonzero = sum(int((p != 0).sum().item()) for p in model.parameters())
    return total, nonzero


def get_dense_size_kb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1024.0


def get_sparse_size_kb(model: nn.Module) -> float:
    sparse_sd = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point() and v.ndim >= 2:
            sparse_sd[k] = v.detach().cpu().to_sparse_coo()
        else:
            sparse_sd[k] = v.detach().cpu()
    buf = io.BytesIO()
    torch.save(sparse_sd, buf)
    return buf.tell() / 1024.0


def estimate_macs_m(model: nn.Module, input_size=(1, 1, 28, 28)) -> float:
    macs = 0
    hooks = []

    def conv_hook(module, inp, out):
        nonlocal macs
        _, c_out, h_out, w_out = out.shape
        c_in = module.in_channels // module.groups
        kh, kw = module.kernel_size
        nz_ratio = float((module.weight != 0).sum().item()) / module.weight.numel()
        macs += h_out * w_out * c_out * c_in * kh * kw * nz_ratio

    def linear_hook(module, inp, out):
        nonlocal macs
        nz_ratio = float((module.weight != 0).sum().item()) / module.weight.numel()
        macs += module.in_features * module.out_features * nz_ratio

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_size))

    for h in hooks:
        h.remove()
    return macs / 1e6


@torch.no_grad()
def measure_latency_ms(model: nn.Module, batch_size: int = 1, warmup: int = 30, iters: int = 150) -> float:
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


def train_standard(model: nn.Module, train_loader: DataLoader, epochs: int = 6, lr: float = 1e-3):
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