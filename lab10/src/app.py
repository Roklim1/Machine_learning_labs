import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .preprocessing import compute_input_hash, validate_and_preprocess


LAB_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = LAB_ROOT / "artifacts" / "fashion_cnn.onnx"
LOG_PATH = LAB_ROOT / "logs" / "requests.jsonl"

STATE = {"session": None, "input_name": None}


def ensure_session():
    if STATE["session"] is None:
        if not MODEL_PATH.exists():
            from .prepare_and_run import build_artifacts
            build_artifacts()
        sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
        STATE["session"] = sess
        STATE["input_name"] = sess.get_inputs()[0].name
    return STATE["session"], STATE["input_name"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ensure_session()
    yield


app = FastAPI(title="Fashion-MNIST ONNX Inference Service", version="1.0.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    image: list


class PredictResponse(BaseModel):
    predicted_class: int
    confidence: float
    probabilities: list[float]
    latency_ms: float


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


@app.get("/health")
def health():
    sess, _ = ensure_session()
    return {
        "status": "ok",
        "model_loaded": sess is not None,
        "model_path": MODEL_PATH.name,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    try:
        tensor = validate_and_preprocess(req.image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    sess, input_name = ensure_session()
    logits = sess.run(None, {input_name: tensor})[0][0]
    probs = softmax(logits)
    pred_class = int(np.argmax(probs))
    confidence = float(np.max(probs))
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "input_hash": compute_input_hash(tensor),
        "prediction": pred_class,
        "confidence": round(confidence, 6),
        "latency_ms": latency_ms,
        "mean_pixel": round(float(tensor.mean()), 6),
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return PredictResponse(
        predicted_class=pred_class,
        confidence=round(confidence, 6),
        probabilities=[round(float(p), 6) for p in probs],
        latency_ms=latency_ms,
    )