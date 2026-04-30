from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .data import impute_missing_trajectories, simulate_missing_readings
from .features import assemble_model_table, extract_trajectory_features
from .models import cluster_risk_groups, train_baseline_models


def run_missingness_ablations(dataset, config: Dict) -> Dict:
    results = {}
    for missingness in config["robustness"]["missingness_levels"]:
        masked = simulate_missing_readings(dataset.trajectories, missingness, mode="random")
        imputed = impute_missing_trajectories(masked)
        features, _ = extract_trajectory_features(imputed)
        predicted_groups, _, _ = cluster_risk_groups(features, config["modeling"]["n_clusters"])
        dataset.patient_table["predicted_group"] = predicted_groups
        model_df = assemble_model_table(features, dataset.patient_table)
        trained = train_baseline_models(model_df, config["modeling"]["test_size"])
        logistic = trained["models"]["logistic_regression"]
        results[str(missingness)] = {
            "auc": logistic["auc"],
            "accuracy": logistic["accuracy"],
            "f1": logistic["f1"],
        }
    return results


def compare_variants(y_true: np.ndarray, variant_probabilities: Dict[str, np.ndarray]) -> Dict:
    summary = {}
    for name, probas in variant_probabilities.items():
        preds = (probas >= 0.5).astype(int)
        summary[name] = {
            "auc": roc_auc_score(y_true, probas),
            "accuracy": accuracy_score(y_true, preds),
            "f1": f1_score(y_true, preds, zero_division=0),
        }
    return summary
