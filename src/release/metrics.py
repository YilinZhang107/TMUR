"""Classification and calibration metrics used by the release entry points."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def expected_calibration_error(
    confidences: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    num_bins: int = 15,
) -> float:
    """Standard confidence ECE for arbitrary confidence scores in [0, 1]."""

    confidences = np.asarray(confidences, dtype=np.float64)
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    correctness = (predictions == labels).astype(np.float64)
    boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    result = 0.0
    for index in range(num_bins):
        if index == 0:
            in_bin = (confidences >= boundaries[index]) & (
                confidences <= boundaries[index + 1]
            )
        else:
            in_bin = (confidences > boundaries[index]) & (
                confidences <= boundaries[index + 1]
            )
        if in_bin.any():
            result += float(in_bin.mean()) * abs(
                float(confidences[in_bin].mean() - correctness[in_bin].mean())
            )
    return result


def classwise_ece(probs: np.ndarray, labels: np.ndarray, num_bins: int = 15) -> float:
    boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    class_errors = []
    for class_index in range(probs.shape[1]):
        class_probs = probs[:, class_index]
        class_targets = (labels == class_index).astype(np.float64)
        error = 0.0
        for index in range(num_bins):
            in_bin = (class_probs > boundaries[index]) & (
                class_probs <= boundaries[index + 1]
            )
            if index == 0:
                in_bin |= class_probs == 0.0
            if in_bin.any():
                error += float(in_bin.mean()) * abs(
                    float(class_probs[in_bin].mean() - class_targets[in_bin].mean())
                )
        class_errors.append(error)
    return float(np.mean(class_errors))


def adaptive_ece(probs: np.ndarray, labels: np.ndarray, num_bins: int = 15) -> float:
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correctness = (predictions == labels).astype(np.float64)
    sorted_indices = np.argsort(confidence)
    result = 0.0
    for indices in np.array_split(sorted_indices, num_bins):
        if indices.size:
            result += (indices.size / labels.size) * abs(
                float(confidence[indices].mean() - correctness[indices].mean())
            )
    return result


def macro_auroc(probs: np.ndarray, labels: np.ndarray) -> float:
    try:
        if probs.shape[1] == 2:
            return float(roc_auc_score(labels, probs[:, 1]))
        return float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    except ValueError:
        return float("nan")


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    one_hot = np.eye(probs.shape[1], dtype=np.float64)[labels]
    return float(np.square(probs - one_hot).sum(axis=1).mean())


def compute_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainties: np.ndarray | None = None,
    num_bins: int = 15,
) -> dict[str, float]:
    """Compute accuracy, probability calibration, and optional uncertainty ECE."""

    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    predictions = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    metrics = {
        "accuracy": float((predictions == labels).mean()),
        "prob_ece": expected_calibration_error(
            confidence, predictions, labels, num_bins
        ),
        "classwise_ece": classwise_ece(probs, labels, num_bins),
        "adaptive_ece": adaptive_ece(probs, labels, num_bins),
        "auroc": macro_auroc(probs, labels),
        "brier": brier_score(probs, labels),
    }
    if uncertainties is not None:
        uncertainty = np.asarray(uncertainties, dtype=np.float64).reshape(-1)
        # Following the paper's protocol, 1-u is interpreted as confidence.
        metrics["u_ece"] = expected_calibration_error(
            1.0 - uncertainty,
            predictions,
            labels,
            num_bins,
        )
        metrics["uncertainty_mean"] = float(uncertainty.mean())
    return metrics
