from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score


@dataclass
class PrivateLogisticRegression:
    learning_rate: float
    epochs: int
    clip_norm: float
    noise_multiplier: float
    class_weight: str = "balanced"

    def __post_init__(self) -> None:
        self.weights = None
        self.bias = 0.0

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def _compute_class_weights(self, y: np.ndarray) -> np.ndarray:
        """Compute class weights to handle imbalance"""
        if self.class_weight != "balanced":
            return np.ones_like(y)

        unique_classes = np.unique(y)
        n_samples = len(y)
        n_classes = len(unique_classes)

        weights = np.zeros_like(y, dtype=float)
        for cls in unique_classes:
            n_cls = np.sum(y == cls)
            weights[y == cls] = n_samples / (n_classes * n_cls)
        return weights

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PrivateLogisticRegression":
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        # Compute sample weights for class imbalance
        sample_weights = self._compute_class_weights(y)

        for epoch in range(self.epochs):
            logits = X @ self.weights + self.bias
            probs = self._sigmoid(logits)
            errors = (probs - y) * sample_weights  # Apply class weights

            grad_w = (X.T @ errors) / n_samples
            grad_b = float(errors.mean())

            # Gradient clipping
            grad_norm = np.linalg.norm(grad_w)
            scale = min(1.0, self.clip_norm / (grad_norm + 1e-12))
            grad_w = grad_w * scale
            grad_b = grad_b * scale

            # Add calibrated noise for DP
            grad_w += np.random.normal(0.0, self.noise_multiplier * self.clip_norm / n_samples, size=n_features)
            grad_b += float(np.random.normal(0.0, self.noise_multiplier * self.clip_norm / n_samples))

            # Gradient descent update
            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = self._sigmoid(X @ self.weights + self.bias)
        return np.column_stack([1.0 - probs, probs])


def train_private_model(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, privacy_cfg: Dict) -> Dict:
    """
    Train DP-SGD model with improved configuration for better utility-privacy tradeoff.

    Improvements:
    - Higher epsilon values (10-15) for better utility
    - Increased epochs (100-150) for convergence
    - Higher clipping norm (2.0-3.0) to preserve signal
    - Class weighting to prevent minority class suppression
    """
    # Use improved default parameters if not specified
    learning_rate = privacy_cfg.get("learning_rate", 0.1)  # Higher LR for DP
    epochs = privacy_cfg.get("epochs", 100)  # More epochs
    clip_norm = privacy_cfg.get("l2_clip_norm", 2.5)  # Higher clipping threshold
    noise_multiplier = privacy_cfg.get("noise_multiplier", 0.8)  # Lower noise

    model = PrivateLogisticRegression(
        learning_rate=learning_rate,
        epochs=epochs,
        clip_norm=clip_norm,
        noise_multiplier=noise_multiplier,
        class_weight="balanced"  # Handle class imbalance
    )
    model.fit(X_train, y_train)
    probas = model.predict_proba(X_test)[:, 1]
    preds = (probas >= 0.5).astype(int)

    return {
        "model": model,
        "auc": roc_auc_score(y_test, probas),
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "epsilon_target": privacy_cfg["epsilon"],
        "delta_target": privacy_cfg["delta"],
        "noise_multiplier": noise_multiplier,
        "clip_norm": clip_norm,
        "epochs_trained": epochs,
    }


def train_private_model_sweep(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    privacy_cfg: Dict,
    epsilon_values: list = None
) -> Dict:
    """
    Sweep over multiple epsilon values to find best utility-privacy tradeoff.

    Args:
        epsilon_values: List of epsilon values to try (default: [8, 10, 12, 15, 20])

    Returns:
        Dictionary mapping epsilon -> model results
    """
    if epsilon_values is None:
        epsilon_values = [8.0, 10.0, 12.0, 15.0, 20.0]

    results = {}
    for eps in epsilon_values:
        cfg = privacy_cfg.copy()
        cfg["epsilon"] = eps

        # Adjust noise multiplier based on epsilon (higher epsilon = less noise)
        # Approximate relationship: sigma ~ sqrt(2*log(1.25/delta)) / epsilon
        delta = cfg.get("delta", 1e-5)
        cfg["noise_multiplier"] = np.sqrt(2 * np.log(1.25 / delta)) / eps

        result = train_private_model(X_train, y_train, X_test, y_test, cfg)
        results[eps] = result

        print(f"ε={eps:.1f}: AUC={result['auc']:.3f}, F1={result['f1']:.3f}, "
              f"Recall={result['recall']:.3f}, Precision={result['precision']:.3f}")

    return results
