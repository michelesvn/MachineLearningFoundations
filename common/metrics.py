"""Evaluation metrics used by the regression and classification exercises."""

import numpy as np


def _aligned_vectors(y, predictions):
    vectors = [np.asarray(a, dtype=float) for a in (y, predictions)]
    if any(a.ndim not in (1, 2) or (a.ndim == 2 and a.shape[1] != 1)
           for a in vectors):
        raise ValueError("Expected single-output targets and predictions.")
    y, predictions = (a.ravel() for a in vectors)
    if not len(y) or y.shape != predictions.shape or not all(
            np.isfinite(a).all() for a in (y, predictions)):
        raise ValueError("Expected equally sized, nonempty, finite vectors.")
    return y, predictions


def regression_metrics(y, predictions):
    y, predictions = _aligned_vectors(y, predictions)
    error = predictions - y
    mse = np.mean(error ** 2)
    total = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - np.sum(error ** 2) / total if total else float("nan")
    return {"mae": np.mean(np.abs(error)), "mse": mse,
            "rmse": np.sqrt(mse), "r2": r2}


def confusion_matrix(y, predictions):
    y, p = _aligned_vectors(y, predictions)
    if not all(np.isin(a, [0, 1]).all() for a in (y, p)):
        raise ValueError("Confusion matrix requires binary labels.")
    return {
        "true_positive": int(np.sum((p == 1) & (y == 1))),
        "true_negative": int(np.sum((p == 0) & (y == 0))),
        "false_positive": int(np.sum((p == 1) & (y == 0))),
        "false_negative": int(np.sum((p == 0) & (y == 1))),
    }


def classification_metrics(y, predictions):
    tp, tn, fp, fn = confusion_matrix(y, predictions).values()
    return {
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
    }


def percentage_errors(y, predictions):
    """Percentage errors on nonzero targets (predicted minus actual)."""
    y, predictions = _aligned_vectors(y, predictions)
    mask = y != 0
    if not mask.any():
        return {"mape": float("nan"), "mpe": float("nan")}
    errors = 100 * (predictions[mask] - y[mask]) / y[mask]
    return {"mape": np.mean(np.abs(errors)), "mpe": np.mean(errors)}


def roc_curve(y, probabilities):
    """Compute ROC coordinates at all distinct score thresholds, including ties."""
    y, probabilities = _aligned_vectors(y, probabilities)
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("ROC requires finite scores and both binary classes.")
    thresholds = np.r_[np.inf, np.unique(probabilities)[::-1]]
    fpr, tpr = [], []
    for threshold in thresholds:
        counts = confusion_matrix(y, probabilities >= threshold)
        fpr.append(counts["false_positive"] / np.sum(y == 0))
        tpr.append(counts["true_positive"] / np.sum(y == 1))
    fpr, tpr = np.array(fpr), np.array(tpr)
    # Trapezoidal area under the ROC curve.
    auc = np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2)
    return fpr, tpr, float(auc)
