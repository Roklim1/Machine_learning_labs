import hashlib
import numpy as np


MEAN = 0.2860
STD = 0.3530


def validate_and_preprocess(image_list) -> np.ndarray:
    try:
        arr = np.asarray(image_list, dtype=np.float32)
    except (ValueError, TypeError) as exc:
        raise ValueError("Input must be a numeric 28x28 array") from exc

    if arr.shape != (28, 28):
        raise ValueError(f"Expected shape (28, 28), got {arr.shape}")

    if not np.isfinite(arr).all():
        raise ValueError("Input contains NaN or Inf values")

    if arr.min() < 0.0 or arr.max() > 255.0:
        raise ValueError(f"Pixel values out of valid range [0, 255]: [{arr.min()}, {arr.max()}]")

    if arr.max() > 1.0:
        arr = arr / 255.0

    norm = (arr - MEAN) / STD
    return norm.reshape(1, 1, 28, 28).astype(np.float32)


def compute_input_hash(tensor: np.ndarray) -> str:
    return hashlib.sha256(tensor.tobytes()).hexdigest()[:16]