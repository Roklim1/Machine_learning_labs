from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp


def check_data_drift(reference_means: np.ndarray, recent_means: np.ndarray, p_threshold: float = 0.01) -> dict:
    stat, p_value = ks_2samp(reference_means, recent_means)
    drift_detected = bool(p_value < p_threshold)
    return {
        "ks_statistic": round(float(stat), 4),
        "p_value": float(f"{p_value:.4e}"),
        "p_threshold": p_threshold,
        "drift_detected": drift_detected,
        "alert": f"ALERT: Drift detected (p={p_value:.2e} < {p_threshold})" if drift_detected else "OK: No drift",
    }


def run_drift_simulation(artifacts_dir: Path, logs_dir: Path) -> dict:
    ref_data = np.load(artifacts_dir / "test_1000.npz")
    ref_images = ref_data["images"]
    ref_means = ref_images.mean(axis=(1, 2, 3))

    normal_batch = ref_images[:200].mean(axis=(1, 2, 3))
    shifted_images = ref_images[:200] + 0.85
    shifted_batch = shifted_images.mean(axis=(1, 2, 3))

    no_drift_res = check_data_drift(ref_means, normal_batch, p_threshold=0.01)
    shifted_drift_res = check_data_drift(ref_means, shifted_batch, p_threshold=0.01)

    logged_count = 0
    log_file = logs_dir / "requests.jsonl"
    if log_file.exists():
        with open(log_file, "r", encoding="utf-8") as f:
            logged_count = sum(1 for _ in f)

    return {
        "logged_requests_count": logged_count,
        "normal_traffic_check": no_drift_res,
        "simulated_shift_check": shifted_drift_res,
        "retraining_policy": "Trigger automated retraining if KS drift alert (p < 0.01) persists for 3 consecutive days OR rolling accuracy drops by > 5%.",
        "hidden_technical_debt": [
            "Training-serving skew: offline training used torchvision transforms while online API relies on custom NumPy normalization.",
            "Unbounded feedback loop and missing ground-truth labels in production logs (only predicted confidence is logged, delaying true accuracy monitoring).",
        ],
    }