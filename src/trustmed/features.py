from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def extract_advanced_features(traj: np.ndarray) -> List[float]:
    """
    Extract advanced temperature trajectory features for improved predictive performance.

    New features:
    1. Circadian patterns (night vs day temperature dynamics)
    2. Changepoint detection (abrupt temperature shifts)
    3. Fever burden (cumulative time above fever threshold)
    4. Rate of change (max hourly increase/decrease)
    5. Variability metrics (coefficient of variation)
    6. Early warning signs (first 12h behavior)
    """
    features = []

    # ========== CIRCADIAN FEATURES ==========
    # Night period: hours 0-8 (midnight to 8am)
    # Day period: hours 8-20 (8am to 8pm)
    # Evening: hours 20-24, 24-48 (8pm to midnight, repeat)

    night_hours = list(range(0, 8)) + list(range(24, 32))
    day_hours = list(range(8, 20)) + list(range(32, 44))

    night_temps = traj[night_hours] if len(traj) >= 44 else traj[:len(night_hours)]
    day_temps = traj[day_hours] if len(traj) >= 44 else traj[:len(day_hours)]

    features.append(np.mean(night_temps))  # night_temp_mean
    features.append(np.mean(day_temps))    # day_temp_mean
    features.append(np.mean(day_temps) - np.mean(night_temps))  # circadian_amplitude

    # ========== CHANGEPOINT / VOLATILITY FEATURES ==========
    # Detect abrupt temperature shifts (potential complication onset)
    temp_diff = np.diff(traj)
    features.append(np.max(temp_diff))  # max_hourly_increase
    features.append(np.min(temp_diff))  # max_hourly_decrease
    features.append(np.std(temp_diff))  # temp_change_volatility

    # Simple changepoint count (threshold-based)
    changepoints = np.sum(np.abs(temp_diff) > 0.5)  # >0.5°C change
    features.append(changepoints)  # n_changepoints

    # ========== FEVER BURDEN FEATURES ==========
    # Clinical fever thresholds: 38.0°C (100.4°F)
    fever_threshold = 38.0
    high_fever_threshold = 39.0

    fever_burden = np.sum(np.maximum(traj - fever_threshold, 0))
    high_fever_burden = np.sum(np.maximum(traj - high_fever_threshold, 0))
    hours_above_fever = np.sum(traj > fever_threshold)

    features.append(fever_burden)        # fever_burden_auc
    features.append(high_fever_burden)   # high_fever_burden_auc
    features.append(hours_above_fever)   # hours_febrile

    # ========== VARIABILITY / STABILITY FEATURES ==========
    # Coefficient of variation (relative variability)
    cv = np.std(traj) / np.mean(traj) if np.mean(traj) > 0 else 0
    features.append(cv)  # coefficient_variation

    # Temperature range
    features.append(np.max(traj) - np.min(traj))  # temp_range

    # ========== EARLY WARNING FEATURES (First 12 hours) ==========
    early_temps = traj[:12]
    features.append(np.mean(early_temps))       # early_12h_mean
    features.append(np.max(early_temps))        # early_12h_max
    features.append(early_temps[-1] - early_temps[0])  # early_12h_trend

    return features


def extract_trajectory_features(trajectories: np.ndarray, use_advanced: bool = True) -> Tuple[np.ndarray, List[str]]:
    """
    Extract trajectory features with optional advanced feature engineering.

    Args:
        trajectories: Array of shape (n_patients, n_timepoints)
        use_advanced: If True, include advanced features (default: True for better performance)

    Returns:
        features: Array of shape (n_patients, n_features)
        feature_names: List of feature names
    """
    features = []
    for traj in trajectories:
        # ========== BASELINE FEATURES (Original 10) ==========
        peak_time = int(np.argmax(traj))
        decline_slope = 0.0
        if peak_time < len(traj) - 1:
            decline_slope = (traj[-1] - traj[peak_time]) / max(1, len(traj) - peak_time)

        baseline_features = [
            np.mean(traj),
            np.max(traj),
            np.min(traj),
            np.std(traj),
            peak_time,
            np.trapezoid(traj - 37.0),
            decline_slope,
            traj[11] if len(traj) > 11 else traj[-1],
            traj[23] if len(traj) > 23 else traj[-1],
            traj[-1],
        ]

        if use_advanced:
            # Add advanced features
            advanced = extract_advanced_features(traj)
            features.append(baseline_features + advanced)
        else:
            features.append(baseline_features)

    # Feature names
    baseline_names = [
        "mean_temp",
        "max_temp",
        "min_temp",
        "std_temp",
        "peak_time",
        "auc_temp_above_baseline",
        "decline_slope",
        "temp_12h",
        "temp_24h",
        "temp_48h",
    ]

    if use_advanced:
        advanced_names = [
            "night_temp_mean",
            "day_temp_mean",
            "circadian_amplitude",
            "max_hourly_increase",
            "max_hourly_decrease",
            "temp_change_volatility",
            "n_changepoints",
            "fever_burden_auc",
            "high_fever_burden_auc",
            "hours_febrile",
            "coefficient_variation",
            "temp_range",
            "early_12h_mean",
            "early_12h_max",
            "early_12h_trend",
        ]
        names = baseline_names + advanced_names
    else:
        names = baseline_names

    return np.asarray(features), names


def assemble_model_table(
    trajectory_features: np.ndarray,
    patient_table: pd.DataFrame,
) -> pd.DataFrame:
    traj_cols = [f"traj_{idx}" for idx in range(trajectory_features.shape[1])]
    features_df = pd.DataFrame(trajectory_features, columns=traj_cols)
    model_df = pd.concat(
        [
            features_df,
            patient_table[
                [
                    "age",
                    "bmi",
                    "diabetes",
                    "hypertension",
                    "asa_score",
                    "surgery_duration_min",
                    "predicted_group",
                    "age_group",
                    "bmi_group",
                    "complication",
                    "true_group",
                ]
            ].reset_index(drop=True),
        ],
        axis=1,
    )
    return model_df
