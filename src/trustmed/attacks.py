from __future__ import annotations

from typing import Dict

import numpy as np


def gradient_like_feature_attack(model, X: np.ndarray, y: np.ndarray, epsilon: float) -> np.ndarray:
    attacked = X.copy()
    if hasattr(model, "coef_"):
        direction = -np.sign(model.coef_[0])
    elif hasattr(model, "feature_importances_"):
        direction = -np.sign(model.feature_importances_ + 1e-8)
    else:
        direction = -np.ones(X.shape[1])
    mask = y == 1
    attacked[mask] = attacked[mask] + epsilon * direction
    return attacked


def poisoning_attack(X_train: np.ndarray, y_train: np.ndarray, temp_feature_count: int, poison_fraction: float) -> np.ndarray:
    poisoned = X_train.copy()
    n_poison = int(len(X_train) * poison_fraction)
    indices = np.random.choice(len(X_train), n_poison, replace=False)
    for idx in indices:
        if y_train[idx] == 1:
            poisoned[idx, :temp_feature_count] -= 1.5
    return poisoned


def membership_inference_gap(model, X_member: np.ndarray, X_non_member: np.ndarray) -> Dict[str, float]:
    member_conf = np.max(model.predict_proba(X_member), axis=1).mean()
    non_member_conf = np.max(model.predict_proba(X_non_member), axis=1).mean()
    gap = float(member_conf - non_member_conf)
    return {
        "member_confidence": float(member_conf),
        "non_member_confidence": float(non_member_conf),
        "gap": gap,
        "attack_success": bool(gap > 0.05),
    }
