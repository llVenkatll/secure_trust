from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trustmed.ablation import compare_variants
from trustmed.config import ensure_output_dirs, load_config
from trustmed.data import synthesize_tka_dataset
from trustmed.defenses import adversarial_training
from trustmed.features import assemble_model_table, extract_trajectory_features
from trustmed.models import select_best_model, train_baseline_models
from trustmed.privacy import train_private_model
from trustmed.reporting import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    random.seed(config["seed"])
    try:
        import numpy as np

        np.random.seed(config["seed"])
    except Exception:
        pass

    output_dir = ensure_output_dirs(config)
    dataset = synthesize_tka_dataset(config)
    features, _ = extract_trajectory_features(dataset.trajectories)
    model_df = assemble_model_table(features, dataset.patient_table)
    trained = train_baseline_models(model_df, config["modeling"]["test_size"])
    best_name, best_result = select_best_model(trained)

    defended = adversarial_training(
        trained["X_train"],
        trained["y_train"],
        trained["X_test"],
        trained["y_test"],
        epsilon=config["adversarial"]["epsilon"],
    )
    private = train_private_model(
        trained["X_train"],
        trained["y_train"],
        trained["X_test"],
        trained["y_test"],
        config["privacy"],
    )

    results = compare_variants(
        trained["y_test"],
        {
            f"baseline_{best_name}": best_result["probas"],
            "adversarially_trained": defended["model"].predict_proba(trained["X_test"])[:, 1],
            "private_model": private["model"].predict_proba(trained["X_test"])[:, 1],
        },
    )
    write_json(output_dir / "ablation_results.json", results)


if __name__ == "__main__":
    main()
