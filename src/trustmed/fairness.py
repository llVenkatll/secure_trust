from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd


def subgroup_metrics(y_true: np.ndarray, y_prob: np.ndarray, sensitive: Iterable, threshold: float = 0.5) -> Dict:
    y_pred = (y_prob >= threshold).astype(int)
    sensitive = np.asarray(list(sensitive))
    metrics = {}
    for group in np.unique(sensitive):
        mask = sensitive == group
        yt = y_true[mask]
        yp = y_pred[mask]
        tp = int(((yp == 1) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        tn = int(((yp == 0) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        metrics[str(group)] = {
            "n": int(mask.sum()),
            "tpr": tp / max(1, tp + fn),
            "fpr": fp / max(1, fp + tn),
            "fnr": fn / max(1, fn + tp),
            "ppv": tp / max(1, tp + fp),
            "selection_rate": (tp + fp) / max(1, mask.sum()),
        }
    return metrics


def _evaluate_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sensitive: np.ndarray,
    thresholds: Dict[str, float],
) -> Tuple[np.ndarray, float]:
    preds = np.zeros_like(y_true)
    for group, threshold in thresholds.items():
        mask = sensitive == group
        preds[mask] = (y_prob[mask] >= threshold).astype(int)
    error = float((preds != y_true).mean())
    return preds, error


def equalized_odds_style_threshold_search(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sensitive: Iterable,
    fnr_gap_target: float,
) -> Dict:
    sensitive = np.asarray(list(sensitive)).astype(str)
    groups = np.unique(sensitive)
    best = None
    grid = np.linspace(0.2, 0.8, 25)
    for candidate in np.array(np.meshgrid(*([grid] * len(groups)))).T.reshape(-1, len(groups)):
        thresholds = {group: float(threshold) for group, threshold in zip(groups, candidate)}
        preds, error = _evaluate_thresholds(y_true, y_prob, sensitive, thresholds)
        metrics = subgroup_metrics(y_true, preds.astype(float), sensitive, threshold=0.5)
        fnrs = [metrics[group]["fnr"] for group in metrics]
        fnr_gap = max(fnrs) - min(fnrs) if fnrs else 0.0
        if fnr_gap <= fnr_gap_target:
            score = (fnr_gap, error)
            if best is None or score < best["score"]:
                best = {
                    "score": score,
                    "thresholds": thresholds,
                    "preds": preds,
                    "metrics": metrics,
                    "fnr_gap": fnr_gap,
                    "error": error,
                }
    return best or {
        "thresholds": {group: 0.5 for group in groups},
        "preds": (y_prob >= 0.5).astype(int),
        "metrics": subgroup_metrics(y_true, y_prob, sensitive, threshold=0.5),
        "fnr_gap": None,
        "error": float(((y_prob >= 0.5).astype(int) != y_true).mean()),
    }


def cost_sensitive_fairness_optimization(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sensitive: Iterable,
    fnr_gap_target: float,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
) -> Dict:
    """
    Cost-sensitive fairness mitigation that balances FNR gap with FPR cost.

    Clinical costs:
    - FN (missed complication) = 10x (patient harm, litigation, mortality)
    - FP (false alarm) = 1x (unnecessary monitoring, anxiety)

    Optimization: Minimize (fn_cost * FN + fp_cost * FP)
                  Subject to: FNR_gap <= fnr_gap_target

    Returns:
        Dictionary with optimal thresholds, predictions, and cost analysis
    """
    sensitive = np.asarray(list(sensitive)).astype(str)
    groups = np.unique(sensitive)
    best = None
    grid = np.linspace(0.2, 0.8, 30)  # Finer grid

    for candidate in np.array(np.meshgrid(*([grid] * len(groups)))).T.reshape(-1, len(groups)):
        thresholds = {group: float(threshold) for group, threshold in zip(groups, candidate)}
        preds, error = _evaluate_thresholds(y_true, y_prob, sensitive, thresholds)
        metrics = subgroup_metrics(y_true, preds.astype(float), sensitive, threshold=0.5)

        # Compute FNR gap
        fnrs = [metrics[group]["fnr"] for group in metrics]
        fnr_gap = max(fnrs) - min(fnrs) if fnrs else 0.0

        # Only consider solutions meeting fairness constraint
        if fnr_gap <= fnr_gap_target:
            # Compute total cost
            fn_count = np.sum((preds == 0) & (y_true == 1))
            fp_count = np.sum((preds == 1) & (y_true == 0))
            total_cost = fn_cost * fn_count + fp_cost * fp_count

            # Track mean FPR across groups
            fprs = [metrics[group]["fpr"] for group in metrics]
            mean_fpr = np.mean(fprs)

            score = (fnr_gap, total_cost, mean_fpr)  # Lexicographic: fairness, cost, FPR
            if best is None or score < best["score"]:
                best = {
                    "score": score,
                    "thresholds": thresholds,
                    "preds": preds,
                    "metrics": metrics,
                    "fnr_gap": fnr_gap,
                    "mean_fpr": mean_fpr,
                    "total_cost": total_cost,
                    "fn_count": int(fn_count),
                    "fp_count": int(fp_count),
                    "error": error,
                }

    if best is None:
        # Fallback to standard threshold if no solution found
        preds = (y_prob >= 0.5).astype(int)
        metrics = subgroup_metrics(y_true, y_prob, sensitive, threshold=0.5)
        fn_count = np.sum((preds == 0) & (y_true == 1))
        fp_count = np.sum((preds == 1) & (y_true == 0))

        return {
            "thresholds": {group: 0.5 for group in groups},
            "preds": preds,
            "metrics": metrics,
            "fnr_gap": None,
            "mean_fpr": np.mean([metrics[group]["fpr"] for group in metrics]),
            "total_cost": fn_cost * fn_count + fp_cost * fp_count,
            "fn_count": int(fn_count),
            "fp_count": int(fp_count),
            "error": float((preds != y_true).mean()),
        }

    return best


def compute_pareto_frontier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sensitive: Iterable,
) -> Dict:
    """
    Compute Pareto frontier of FNR gap vs mean FPR.

    Returns:
        Dictionary with lists of FNR gaps, FPRs, and thresholds along the frontier
    """
    sensitive = np.asarray(list(sensitive)).astype(str)
    groups = np.unique(sensitive)

    fnr_gap_targets = np.linspace(0.0, 0.15, 16)  # 0% to 15% gap
    frontier = []

    for fnr_target in fnr_gap_targets:
        result = cost_sensitive_fairness_optimization(
            y_true, y_prob, sensitive, fnr_gap_target=fnr_target
        )
        if result["fnr_gap"] is not None:
            frontier.append({
                "fnr_gap_target": fnr_target,
                "fnr_gap_actual": result["fnr_gap"],
                "mean_fpr": result["mean_fpr"],
                "total_cost": result["total_cost"],
                "thresholds": result["thresholds"],
            })

    return {
        "frontier": frontier,
        "fnr_gaps": [pt["fnr_gap_actual"] for pt in frontier],
        "mean_fprs": [pt["mean_fpr"] for pt in frontier],
        "total_costs": [pt["total_cost"] for pt in frontier],
    }


def run_fairness_suite(test_df: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray, fnr_gap_target: float) -> Dict:
    report = {}
    for attr in ["age_group", "bmi_group"]:
        baseline = subgroup_metrics(y_true, y_prob, test_df[attr].astype(str), threshold=0.5)

        # Original equalized-odds approach
        mitigated = equalized_odds_style_threshold_search(
            y_true, y_prob, test_df[attr].astype(str), fnr_gap_target
        )

        # NEW: Cost-sensitive approach
        cost_sensitive = cost_sensitive_fairness_optimization(
            y_true, y_prob, test_df[attr].astype(str),
            fnr_gap_target=fnr_gap_target,
            fn_cost=10.0,  # Clinical: missed complication = 10x cost
            fp_cost=1.0    # Clinical: false alarm = 1x cost
        )

        # NEW: Pareto frontier analysis
        pareto = compute_pareto_frontier(y_true, y_prob, test_df[attr].astype(str))

        report[attr] = {
            "baseline": baseline,
            "mitigated": mitigated,
            "cost_sensitive": cost_sensitive,
            "pareto_frontier": pareto,
        }
    return report
