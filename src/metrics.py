"""Evaluation measures used for every model."""
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def compute_metrics(y_true, y_pred):
    """Accuracy and macro-averaged precision, recall and F1.

    Macro = every class counts the same, so small classes (ACL, HOA) matter
    as much as big ones (Healthy, RIL). This is the main score we compare.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "macro_f1": float(f1),
    }
