import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


LAB_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = LAB_ROOT / "artifacts"


def test_model_regression_accuracy():
    with open(ARTIFACTS_DIR / "model_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    data = np.load(ARTIFACTS_DIR / "test_1000.npz")
    images = data["images"]
    labels = data["labels"]

    sess = ort.InferenceSession(str(ARTIFACTS_DIR / "fashion_cnn.onnx"), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    preds = []
    for i in range(0, len(images), 100):
        logits = sess.run(None, {in_name: images[i : i + 100]})[0]
        preds.append(np.argmax(logits, axis=1))

    acc = float(np.mean(np.concatenate(preds) == labels))
    threshold = float(meta["regression_threshold"])
    assert acc >= threshold, f"Regression failure: accuracy {acc:.4f} < threshold {threshold:.4f}"