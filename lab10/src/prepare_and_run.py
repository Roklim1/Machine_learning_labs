import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .monitoring import run_drift_simulation


LAB_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = LAB_ROOT / "artifacts"
RESULTS_DIR = LAB_ROOT / "results"
LOGS_DIR = LAB_ROOT / "logs"


class FashionCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_artifacts():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(os.cpu_count() or 4)

    lab08_onnx = LAB_ROOT.parent / "lab08" / "results" / "teacher_fp32.onnx"
    lab06_data = LAB_ROOT.parent / "lab06" / "data"
    data_root = lab06_data if (lab06_data / "FashionMNIST").exists() else (LAB_ROOT / "data")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ]
    )
    train_ds = datasets.FashionMNIST(root=str(data_root), train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root=str(data_root), train=False, download=True, transform=transform)

    onnx_target = ARTIFACTS_DIR / "fashion_cnn.onnx"
    if lab08_onnx.exists():
        onnx_target.write_bytes(lab08_onnx.read_bytes())
    else:
        model = FashionCNN()
        loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=0)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(3):
            model.train()
            for x, y in loader:
                opt.zero_grad()
                loss_fn(model(x), y).backward()
                opt.step()
        model.eval()
        dummy = torch.randn(1, 1, 28, 28)
        torch.onnx.export(
            model,
            dummy,
            str(onnx_target),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
        )

    imgs = np.stack([test_ds[i][0].numpy() for i in range(1000)], axis=0).astype(np.float32)
    labels = np.array([test_ds[i][1] for i in range(1000)], dtype=np.int64)
    np.savez_compressed(ARTIFACTS_DIR / "test_1000.npz", images=imgs, labels=labels)

    sess = ort.InferenceSession(str(onnx_target), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    preds = []
    for i in range(0, 1000, 100):
        out = sess.run(None, {in_name: imgs[i : i + 100]})[0]
        preds.append(np.argmax(out, axis=1))
    acc = float(np.mean(np.concatenate(preds) == labels))

    meta = {
        "baseline_accuracy_1000": round(acc, 4),
        "regression_threshold": round(acc - 0.02, 4),
    }
    with open(ARTIFACTS_DIR / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def run_locust_benchmarks() -> list:
    concurrencies = [1, 10, 50, 100]
    results = []
    port = 8010
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.app:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "error"],
        cwd=str(LAB_ROOT),
    )
    time.sleep(2.5)
    try:
        for users in concurrencies:
            csv_prefix = RESULTS_DIR / f"locust_u{users}"
            cmd = [
                sys.executable,
                "-m",
                "locust",
                "-f",
                "locustfile.py",
                "--headless",
                "-u",
                str(users),
                "-r",
                str(users),
                "--run-time",
                "5s",
                "--host",
                f"http://127.0.0.1:{port}",
                "--csv",
                str(csv_prefix),
                "--only-summary",
            ]
            subprocess.run(cmd, cwd=str(LAB_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            stats_file = Path(f"{csv_prefix}_stats.csv")
            df = pd.read_csv(stats_file)
            row = df[df["Name"] == "/predict"].iloc[0]
            results.append(
                {
                    "concurrency": users,
                    "requests": int(row["Request Count"]),
                    "rps": round(float(row["Requests/s"]), 1),
                    "p50_ms": round(float(row["50%"]), 2),
                    "p95_ms": round(float(row["95%"]), 2),
                    "p99_ms": round(float(row["99%"]), 2),
                }
            )
    finally:
        server.terminate()
        server.wait(timeout=5)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup-only", action="store_true")
    args = parser.parse_args()

    print("[1/4] Building ONNX artifact & fixed 1000-image regression dataset...", flush=True)
    build_artifacts()
    if args.setup_only:
        print("Setup complete.", flush=True)
        return

    print("[2/4] Running pytest unit, API, and regression tests...", flush=True)
    subprocess.run([sys.executable, "-m", "pytest", "-v"], cwd=str(LAB_ROOT), check=True)

    print("[3/4] Running Locust load tests (concurrency 1, 10, 50, 100)...", flush=True)
    locust_res = run_locust_benchmarks()

    print("[4/4] Running request logging & KS drift detection simulation...", flush=True)
    drift_res = run_drift_simulation(ARTIFACTS_DIR, LOGS_DIR)

    with open(ARTIFACTS_DIR / "model_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    summary = {
        "task1_model_schema": {
            "artifact": "artifacts/fashion_cnn.onnx",
            "input_schema": "28x28 grayscale float32 normalized ((x - 0.2860) / 0.3530)",
            "output_schema": "10 class probabilities (softmax)",
        },
        "task3_regression_baseline": meta,
        "task4_locust_load_test": locust_res,
        "task6_monitoring_and_drift": drift_res,
    }
    summary_path = RESULTS_DIR / "lab10_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Done! Summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()