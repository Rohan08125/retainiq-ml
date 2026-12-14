import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from src.config import CONTACT_COST, MISSED_CHURN_COST


def metrics(y, scores, threshold):
    labels = scores >= threshold
    matrix = confusion_matrix(y, labels, labels=[0, 1])
    return {
        "accuracy": accuracy_score(y, labels), "precision": precision_score(y, labels, zero_division=0),
        "recall": recall_score(y, labels, zero_division=0), "f1": f1_score(y, labels, zero_division=0),
        "roc_auc": roc_auc_score(y, scores), "average_precision": average_precision_score(y, scores),
        "brier": brier_score_loss(y, scores), "confusion_matrix": matrix.tolist(),
        "cost_per_customer": float((CONTACT_COST * labels.sum() + MISSED_CHURN_COST * matrix[1, 0]) / len(y)),
    }


def choose_threshold(y, scores):
    candidates = []
    for threshold in np.r_[np.linspace(0, 1, 101), np.nextafter(1., 2.)]:
        positives = scores >= threshold
        missed = np.count_nonzero(~positives & (np.asarray(y) == 1))
        candidates.append({
            "threshold": float(threshold),
            "cost_per_customer": float((CONTACT_COST * positives.sum() + MISSED_CHURN_COST * missed) / len(y)),
            "precision": precision_score(y, positives, zero_division=0),
            "recall": recall_score(y, positives, zero_division=0),
        })
    best = min(candidates, key=lambda row: (row["cost_per_customer"], -row["threshold"]))
    return best["threshold"], candidates


def curves(y, scores):
    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    observed, predicted = calibration_curve(y, scores, n_bins=10, strategy="quantile")
    return {"roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            "pr": {"recall": recall.tolist(), "precision": precision.tolist()},
            "calibration": {"predicted": predicted.tolist(), "observed": observed.tolist()}}
