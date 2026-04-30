from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Try to import XGBoost (optional dependency)
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not installed. Install with: pip install xgboost")


def get_model_feature_columns(model_df: pd.DataFrame) -> list[str]:
    return [col for col in model_df.columns if col.startswith("traj_")] + [
        "age",
        "bmi",
        "diabetes",
        "hypertension",
        "asa_score",
        "surgery_duration_min",
        "predicted_group",
    ]


def cluster_risk_groups(features: np.ndarray, n_clusters: int) -> Tuple[np.ndarray, KMeans, StandardScaler]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=25)
    predicted = kmeans.fit_predict(scaled)
    return predicted, kmeans, scaler


def train_baseline_models(model_df: pd.DataFrame, test_size: float, use_xgboost: bool = True) -> Dict:
    """
    Train baseline classification models with optional XGBoost for improved performance.

    Args:
        model_df: DataFrame with features and target
        test_size: Fraction of data for testing
        use_xgboost: Whether to include XGBoost model (default: True)

    Returns:
        Dictionary with trained models and evaluation metrics
    """
    feature_cols = get_model_feature_columns(model_df)
    X = model_df[feature_cols].to_numpy()
    y = model_df["complication"].to_numpy()

    X_train, X_test, y_train, y_test, train_df, test_df = train_test_split(
        X, y, model_df, test_size=test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=10,
            class_weight="balanced",
            random_state=42
        ),
        "decision_tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
    }

    # Add XGBoost if available (typically achieves best performance)
    if use_xgboost and XGBOOST_AVAILABLE:
        # Compute class weight for imbalanced data
        n_pos = np.sum(y_train == 1)
        n_neg = np.sum(y_train == 0)
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

        models["xgboost"] = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric='logloss',
            random_state=42,
            use_label_encoder=False
        )

    results = {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "train_df": train_df.reset_index(drop=True),
        "test_df": test_df.reset_index(drop=True),
        "scaler": scaler,
        "models": {},
    }

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
        probas = model.predict_proba(X_test_scaled)[:, 1]
        preds = (probas >= 0.5).astype(int)

        results["models"][name] = {
            "model": model,
            "probas": probas,
            "preds": preds,
            "auc": roc_auc_score(y_test, probas),
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1": f1_score(y_test, preds, zero_division=0),
        }

        print(f"  {name}: AUC={results['models'][name]['auc']:.3f}, "
              f"F1={results['models'][name]['f1']:.3f}, "
              f"Recall={results['models'][name]['recall']:.3f}")

    return results


def select_best_model(training_results: Dict) -> Tuple[str, Dict]:
    best_name = max(training_results["models"], key=lambda name: training_results["models"][name]["auc"])
    return best_name, training_results["models"][best_name]
