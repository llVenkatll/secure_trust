from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .ablation import run_missingness_ablations
from .attacks import gradient_like_feature_attack, membership_inference_gap, poisoning_attack
from .data import synthesize_tka_dataset
from .defenses import adversarial_training
from .fairness import run_fairness_suite
from .features import assemble_model_table, extract_trajectory_features
from .governance import build_compliance_report, summarize_gaps
from .models import (
    cluster_risk_groups,
    get_model_feature_columns,
    select_best_model,
    train_baseline_models,
)
from .privacy import train_private_model


def _cluster_risk_mapping(predicted_groups, complications) -> Dict[int, str]:
    rates = []
    for cluster_id in sorted(set(predicted_groups.tolist())):
        mask = predicted_groups == cluster_id
        rate = float(complications[mask].mean()) if mask.any() else 0.0
        rates.append((cluster_id, rate))
    rates.sort(key=lambda item: item[1], reverse=True)
    labels = ["high", "medium", "low"]
    return {cluster_id: labels[idx] for idx, (cluster_id, _) in enumerate(rates)}


def run_full_pipeline(config: Dict) -> Dict:
    dataset = synthesize_tka_dataset(config)
    # IMPROVEMENT: Use advanced features (25 total instead of 10)
    trajectory_features, feature_names = extract_trajectory_features(
        dataset.trajectories,
        use_advanced=True  # Enable 15 additional advanced features
    )
    predicted_groups, _, _ = cluster_risk_groups(
        trajectory_features, config["modeling"]["n_clusters"]
    )
    dataset.patient_table["predicted_group"] = predicted_groups

    model_df = assemble_model_table(trajectory_features, dataset.patient_table)
    trained = train_baseline_models(model_df, config["modeling"]["test_size"])
    best_name, best_result = select_best_model(trained)
    best_model = best_result["model"]

    poisoned_X = poisoning_attack(
        trained["X_train"], trained["y_train"], len(feature_names), poison_fraction=0.05
    )
    poisoned_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    poisoned_model.fit(poisoned_X, trained["y_train"])
    poisoned_auc = roc_auc_score(
        trained["y_test"], poisoned_model.predict_proba(trained["X_test"])[:, 1]
    )

    membership = membership_inference_gap(
        best_model, trained["X_train"][:100], trained["X_test"][:100]
    )

    X_adv = gradient_like_feature_attack(
        best_model, trained["X_test"], trained["y_test"], config["adversarial"]["epsilon"]
    )
    adv_auc = roc_auc_score(trained["y_test"], best_model.predict_proba(X_adv)[:, 1])

    defended = adversarial_training(
        trained["X_train"],
        trained["y_train"],
        trained["X_test"],
        trained["y_test"],
        epsilon=config["adversarial"]["epsilon"],
    )

    fairness = run_fairness_suite(
        trained["test_df"],
        trained["y_test"],
        best_result["probas"],
        fnr_gap_target=config["fairness"]["fnr_gap_target"],
    )

    privacy = train_private_model(
        trained["X_train"],
        trained["y_train"],
        trained["X_test"],
        trained["y_test"],
        config["privacy"],
    )

    missingness = run_missingness_ablations(dataset, config)
    compliance = build_compliance_report()

    return {
        "baseline": {
            "best_model": best_name,
            "models": {
                name: {k: v for k, v in result.items() if k != "model"}
                for name, result in trained["models"].items()
            },
        },
        "security": {
            "poisoned_auc": poisoned_auc,
            "baseline_best_auc": best_result["auc"],
            "membership_inference": membership,
            "adversarial_auc_under_attack": adv_auc,
            "adversarial_defense": {k: v for k, v in defended.items() if k != "model"},
        },
        "fairness": fairness,
        "privacy": {k: v for k, v in privacy.items() if k != "model"},
        "robustness": {"missingness_ablations": missingness},
        "governance": {
            "compliance": compliance,
            "gaps": summarize_gaps(compliance),
        },
    }


def train_deployment_assets(config: Dict) -> Dict:
    dataset = synthesize_tka_dataset(config)
    trajectory_features, _ = extract_trajectory_features(dataset.trajectories)
    predicted_groups, kmeans, trajectory_scaler = cluster_risk_groups(
        trajectory_features, config["modeling"]["n_clusters"]
    )
    dataset.patient_table["predicted_group"] = predicted_groups
    risk_mapping = _cluster_risk_mapping(predicted_groups, dataset.complications)
    model_df = assemble_model_table(trajectory_features, dataset.patient_table)
    trained = train_baseline_models(model_df, config["modeling"]["test_size"])
    best_name, best_result = select_best_model(trained)
    return {
        "trajectory_scaler": trajectory_scaler,
        "trajectory_clusterer": kmeans,
        "risk_mapping": risk_mapping,
        "feature_scaler": trained["scaler"],
        "prediction_model": best_result["model"],
        "prediction_model_name": best_name,
        "model_feature_columns": get_model_feature_columns(model_df),
    }


def save_deployment_assets(assets: Dict, output_dir: str | Path) -> Path:
    output_path = Path(output_dir) / "artifacts" / "deployment_assets.pkl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as handle:
        pickle.dump(assets, handle)
    return output_path


def load_deployment_assets(output_dir: str | Path) -> Dict | None:
    output_path = Path(output_dir) / "artifacts" / "deployment_assets.pkl"
    if not output_path.exists():
        return None
    with open(output_path, "rb") as handle:
        return pickle.load(handle)
