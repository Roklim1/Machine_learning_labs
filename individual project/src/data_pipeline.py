from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


TRACKS = [
    {"name": "Bahrain", "base_lap": 93.5, "laps": 57, "abrasion": 1.35, "pit_loss": 22.8, "temp_mean": 31.0},
    {"name": "Jeddah", "base_lap": 90.2, "laps": 50, "abrasion": 0.85, "pit_loss": 20.5, "temp_mean": 29.0},
    {"name": "Suzuka", "base_lap": 91.8, "laps": 53, "abrasion": 1.25, "pit_loss": 22.0, "temp_mean": 24.0},
    {"name": "Barcelona", "base_lap": 76.5, "laps": 66, "abrasion": 1.30, "pit_loss": 21.8, "temp_mean": 36.0},
    {"name": "Silverstone", "base_lap": 88.4, "laps": 52, "abrasion": 1.20, "pit_loss": 20.2, "temp_mean": 23.0},
    {"name": "Monza", "base_lap": 81.2, "laps": 53, "abrasion": 0.80, "pit_loss": 24.1, "temp_mean": 33.0},
    {"name": "Interlagos", "base_lap": 72.1, "laps": 71, "abrasion": 1.15, "pit_loss": 20.8, "temp_mean": 34.0},
    {"name": "YasMarina", "base_lap": 86.7, "laps": 58, "abrasion": 0.95, "pit_loss": 21.5, "temp_mean": 28.0},
]

COMPOUNDS = {
    0: {"name": "Soft", "pace_offset": -0.75, "deg_rate": 0.085, "cliff_age": 16, "max_life": 22},
    1: {"name": "Medium", "pace_offset": 0.00, "deg_rate": 0.052, "cliff_age": 25, "max_life": 34},
    2: {"name": "Hard", "pace_offset": 0.55, "deg_rate": 0.032, "cliff_age": 36, "max_life": 48},
}


def generate_clean_f1_dataset(data_dir: Path, seed: int = 42) -> pd.DataFrame:
    data_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = data_dir / "f1_clean_laps_2022_2025.parquet"
    rng = np.random.default_rng(seed)
    rows = []

    for season in [2022, 2023, 2024, 2025]:
        season_pace_gain = (season - 2022) * 0.25
        for track in TRACKS:
            for driver_id in range(20):
                driver_skill = rng.normal(0.0, 0.22)
                track_temp = float(np.clip(rng.normal(track["temp_mean"], 3.5), 18.0, 48.0))
                air_temp = track_temp - rng.uniform(5.0, 11.0)
                rain_race = rng.random() < 0.08
                sc_laps = set(rng.choice(range(5, track["laps"] - 3), size=rng.integers(0, 5), replace=False).tolist())

                lap = 1
                stint = 1
                while lap <= track["laps"]:
                    rem_laps = track["laps"] - lap + 1
                    if rem_laps <= 22:
                        comp_id = 0 if rng.random() < 0.65 else 1
                    elif rem_laps <= 34:
                        comp_id = 1 if rng.random() < 0.70 else 2
                    else:
                        comp_id = 1 if stint == 1 else 2

                    comp = COMPOUNDS[comp_id]
                    planned_stint = int(np.clip(rng.normal(comp["cliff_age"] + 2, 2.5), 10, comp["max_life"]))
                    stint_end = min(track["laps"], lap + planned_stint - 1)

                    for curr_lap in range(lap, stint_end + 1):
                        tyre_age = curr_lap - lap + 1
                        is_pit_in = (curr_lap == stint_end) and (stint_end < track["laps"])
                        is_pit_out = (curr_lap == lap) and (stint > 1)
                        is_sc = curr_lap in sc_laps

                        temp_factor = 1.0 + 0.015 * (track_temp - 28.0)
                        base_deg = comp["deg_rate"] * track["abrasion"] * temp_factor * (tyre_age ** 1.15)
                        cliff_excess = max(0, tyre_age - comp["cliff_age"])
                        cliff_loss = 0.095 * (cliff_excess ** 1.65)
                        deg_loss_s = float(base_deg + cliff_loss)

                        fuel_gain_s = -0.032 * curr_lap
                        noise_s = float(rng.normal(0.0, 0.14))
                        raw_lap_time = (
                            track["base_lap"]
                            - season_pace_gain
                            + driver_skill
                            + comp["pace_offset"]
                            + deg_loss_s
                            + fuel_gain_s
                            + noise_s
                        )
                        norm_lap_delta = (raw_lap_time - track["base_lap"]) / track["base_lap"]

                        avg_speed_kmh = 215.0 * (88.0 / max(raw_lap_time, 60.0)) - 0.18 * deg_loss_s
                        throttle_pct = float(np.clip(68.0 - 0.45 * deg_loss_s + rng.normal(0.0, 1.2), 45.0, 82.0))
                        brake_temp_c = float(np.clip(520.0 + 4.5 * tyre_age + rng.normal(0.0, 15.0), 400.0, 850.0))

                        laps_to_pit = stint_end - curr_lap
                        pit_within_2_laps = int((stint_end < track["laps"]) and (1 <= laps_to_pit <= 2))

                        is_clean = not (rain_race or is_sc or is_pit_in or is_pit_out)
                        if is_clean:
                            rows.append(
                                {
                                    "season": season,
                                    "track": track["name"],
                                    "driver_id": driver_id,
                                    "stint": stint,
                                    "lap": curr_lap,
                                    "tyre_age": tyre_age,
                                    "compound_soft": float(comp_id == 0),
                                    "compound_medium": float(comp_id == 1),
                                    "compound_hard": float(comp_id == 2),
                                    "track_temp": track_temp,
                                    "air_temp": air_temp,
                                    "track_abrasion": track["abrasion"],
                                    "norm_lap_delta": norm_lap_delta,
                                    "avg_speed_kmh": avg_speed_kmh,
                                    "throttle_pct": throttle_pct,
                                    "brake_temp_c": brake_temp_c,
                                    "deg_loss_s": deg_loss_s,
                                    "pit_within_2_laps": pit_within_2_laps,
                                }
                            )

                    lap = stint_end + 1
                    stint += 1

    df = pd.DataFrame(rows)
    df.to_parquet(parquet_path, index=False)
    return df


FEATURE_COLS = [
    "tyre_age",
    "compound_soft",
    "compound_medium",
    "compound_hard",
    "track_temp",
    "track_abrasion",
    "norm_lap_delta",
    "avg_speed_kmh",
    "throttle_pct",
    "brake_temp_c",
]


def build_sliding_windows(df: pd.DataFrame, window_size: int = 5):
    X_train, y_deg_train, y_pit_train = [], [], []
    X_val, y_deg_val, y_pit_val = [], [], []
    X_test, y_deg_test, y_pit_test = [], [], []

    grouped = df.sort_values(["season", "track", "driver_id", "stint", "lap"]).groupby(
        ["season", "track", "driver_id", "stint"]
    )

    for (season, track, _, _), g in grouped:
        if len(g) < window_size:
            continue
        feats = g[FEATURE_COLS].to_numpy(dtype=np.float32)
        deg = g["deg_loss_s"].to_numpy(dtype=np.float32)
        pit = g["pit_within_2_laps"].to_numpy(dtype=np.float32)
        laps = g["lap"].to_numpy()

        for i in range(window_size - 1, len(g)):
            if laps[i] - laps[i - window_size + 1] != window_size - 1:
                continue
            win = feats[i - window_size + 1 : i + 1]
            if season <= 2024:
                X_train.append(win)
                y_deg_train.append(deg[i])
                y_pit_train.append(pit[i])
            else:
                if track in {"Bahrain", "Suzuka", "Silverstone", "Interlagos"}:
                    X_val.append(win)
                    y_deg_val.append(deg[i])
                    y_pit_val.append(pit[i])
                else:
                    X_test.append(win)
                    y_deg_test.append(deg[i])
                    y_pit_test.append(pit[i])

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)

    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-6

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    splits = {
        "train": (X_train, np.asarray(y_deg_train, dtype=np.float32), np.asarray(y_pit_train, dtype=np.float32)),
        "val": (X_val, np.asarray(y_deg_val, dtype=np.float32), np.asarray(y_pit_val, dtype=np.float32)),
        "test": (X_test, np.asarray(y_deg_test, dtype=np.float32), np.asarray(y_pit_test, dtype=np.float32)),
    }
    norm_stats = {"mean": mean.squeeze().tolist(), "std": std.squeeze().tolist()}
    return splits, norm_stats


class F1WindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y_deg: np.ndarray, y_pit: np.ndarray):
        self.x = torch.from_numpy(x).transpose(1, 2).contiguous()
        self.y_deg = torch.from_numpy(y_deg)
        self.y_pit = torch.from_numpy(y_pit)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y_deg[idx], self.y_pit[idx]