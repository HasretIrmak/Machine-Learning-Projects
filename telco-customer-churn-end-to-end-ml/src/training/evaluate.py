import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_predictions(y_true, y_proba, threshold=0.60):
    """
    Evaluate binary classification predictions using a probability threshold.
    """
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_1": precision_score(y_true, y_pred, zero_division=0),
        "recall_1": recall_score(y_true, y_pred, zero_division=0),
        "f1_1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred, zero_division=0)
    }

    return metrics


def threshold_search(y_true, y_proba, thresholds=None):
    """
    Evaluate model performance across multiple thresholds.
    """
    if thresholds is None:
        thresholds = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

    results = []

    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)

        results.append({
            "threshold": thr,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_1": precision_score(y_true, y_pred, zero_division=0),
            "recall_1": recall_score(y_true, y_pred, zero_division=0),
            "f1_1": f1_score(y_true, y_pred, zero_division=0)
        })

    results_df = pd.DataFrame(results).sort_values(
        by=["f1_1", "precision_1", "recall_1"],
        ascending=[False, False, False]
    )

    return results_df


def print_evaluation(metrics: dict):
    """
    Pretty print evaluation results.
    """
    print("ROC AUC :", round(metrics["roc_auc"], 4))
    print("PR AUC  :", round(metrics["pr_auc"], 4))
    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Precision:", round(metrics["precision_1"], 4))
    print("Recall   :", round(metrics["recall_1"], 4))
    print("F1 Score :", round(metrics["f1_1"], 4))
    print("\nClassification Report:\n")
    print(metrics["classification_report"])
    print("Confusion Matrix:\n", metrics["confusion_matrix"])