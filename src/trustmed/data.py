from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass
class SynthesizedDataset:
    trajectories: np.ndarray
    patient_table: pd.DataFrame
    complications: np.ndarray
    true_groups: np.ndarray


def _generate_group_trajectories(
    n_patients: int,
    n_timepoints: int,
    base_temp: float,
    peak_temp: float,
    decline_rate: float,
    noise_std: float,
    bounds: Tuple[float, float],
) -> np.ndarray:
    time_points = np.arange(n_timepoints)
    trajectories = []
    for _ in range(n_patients):
        peak_time = np.random.uniform(8, 16)
        curve = base_temp + (peak_temp - base_temp) * np.exp(
            -decline_rate * (time_points - peak_time)
        )
        curve += np.random.normal(0.0, noise_std, n_timepoints)
        trajectories.append(np.clip(curve, bounds[0], bounds[1]))
    return np.asarray(trajectories)


def synthesize_tka_dataset(config: Dict) -> SynthesizedDataset:
    data_cfg = config["data"]
    n_patients = data_cfg["n_patients"]
    n_timepoints = data_cfg["n_timepoints"]
    bounds = tuple(data_cfg["temperature_bounds_c"])
    group_proportions = data_cfg["group_proportions"]
    complication_rates = data_cfg["complication_rates"]

    group_sizes = [int(n_patients * p) for p in group_proportions]
    group_sizes[-1] = n_patients - sum(group_sizes[:-1])

    group1 = _generate_group_trajectories(
        group_sizes[0], n_timepoints, 37.5, 39.5, 0.03, 0.30, bounds
    )
    group2 = _generate_group_trajectories(
        group_sizes[1], n_timepoints, 37.2, 38.5, 0.05, 0.25, bounds
    )
    group3 = _generate_group_trajectories(
        group_sizes[2], n_timepoints, 37.0, 37.8, 0.08, 0.20, bounds
    )

    trajectories = np.vstack([group1, group2, group3])
    true_groups = np.array([0] * group_sizes[0] + [1] * group_sizes[1] + [2] * group_sizes[2])

    complications = np.zeros(n_patients, dtype=int)
    for idx, group in enumerate(true_groups):
        if np.random.random() < complication_rates[group]:
            complications[idx] = 1

    patient_table = pd.DataFrame(
        {
            "patient_id": np.arange(n_patients),
            "age": np.random.normal(68, 10, n_patients).clip(40, 90),
            "bmi": np.random.normal(28, 5, n_patients).clip(18, 45),
            "diabetes": np.random.binomial(1, 0.25, n_patients),
            "hypertension": np.random.binomial(1, 0.45, n_patients),
            "asa_score": np.random.choice([1, 2, 3, 4], n_patients, p=[0.1, 0.5, 0.3, 0.1]),
            "surgery_duration_min": np.random.normal(90, 20, n_patients).clip(45, 180),
        }
    )
    patient_table["true_group"] = true_groups
    patient_table["complication"] = complications
    patient_table["age_group"] = pd.cut(
        patient_table["age"], bins=[0, 60, 70, 120], labels=["<60", "60-70", ">70"]
    )
    patient_table["bmi_group"] = pd.cut(
        patient_table["bmi"], bins=[0, 25, 30, 100], labels=["Normal", "Overweight", "Obese"]
    )

    return SynthesizedDataset(trajectories, patient_table, complications, true_groups)


def simulate_missing_readings(
    trajectories: np.ndarray,
    missingness: float,
    mode: str = "random",
) -> np.ndarray:
    masked = trajectories.copy()
    n_samples, n_timepoints = masked.shape
    if mode == "random":
        mask = np.random.random(masked.shape) < missingness
        masked[mask] = np.nan
        return masked

    block_length = max(1, int(n_timepoints * missingness))
    for row in range(n_samples):
        start = np.random.randint(0, max(1, n_timepoints - block_length + 1))
        masked[row, start : start + block_length] = np.nan
    return masked


def impute_missing_trajectories(trajectories: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(trajectories.T)
    df = df.ffill().bfill()
    df = df.fillna(df.mean())
    return df.T.to_numpy()
