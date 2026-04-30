from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from .attacks import gradient_like_feature_attack


def adversarial_training(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epsilon: float,
) -> Dict:
    surrogate = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    surrogate.fit(X_train, y_train)

    X_adv = gradient_like_feature_attack(surrogate, X_train, y_train, epsilon=epsilon)
    X_aug = np.vstack([X_train, X_adv])
    y_aug = np.concatenate([y_train, y_train])

    defended = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    defended.fit(X_aug, y_aug)

    clean_probas = defended.predict_proba(X_test)[:, 1]
    adv_test = gradient_like_feature_attack(defended, X_test, y_test, epsilon=epsilon)
    adv_probas = defended.predict_proba(adv_test)[:, 1]
    clean_preds = (clean_probas >= 0.5).astype(int)
    adv_preds = (adv_probas >= 0.5).astype(int)

    # Compute AUC safely - check if we have both classes
    try:
        clean_auc = roc_auc_score(y_test, clean_probas)
    except ValueError:
        clean_auc = 0.5  # Fallback if only one class present

    try:
        # Check if adv_probas has variation (not all same value)
        if len(np.unique(adv_probas)) > 1 and len(np.unique(y_test)) > 1:
            adv_auc = roc_auc_score(y_test, adv_probas)
        else:
            # If predictions are constant, use accuracy as proxy
            adv_auc = accuracy_score(y_test, adv_preds)
    except ValueError:
        adv_auc = 0.5  # Fallback

    return {
        "model": defended,
        "clean_auc": clean_auc,
        "adv_auc": adv_auc,
        "clean_accuracy": accuracy_score(y_test, clean_preds),
        "adv_accuracy": accuracy_score(y_test, adv_preds),
        "clean_recall": recall_score(y_test, clean_preds, zero_division=0),
        "adv_recall": recall_score(y_test, adv_preds, zero_division=0),
        "clean_precision": precision_score(y_test, clean_preds, zero_division=0),
        "adv_precision": precision_score(y_test, adv_preds, zero_division=0),
        "clean_f1": f1_score(y_test, clean_preds, zero_division=0),
        "adv_f1": f1_score(y_test, adv_preds, zero_division=0),
        "evasion_rate_positive_cases": float(((y_test == 1) & (adv_preds == 0)).sum() / max(1, (y_test == 1).sum())),
    }
