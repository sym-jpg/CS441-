import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score


def evaluate(labels, predictions, scores, categories):
    labels, predictions, scores = map(np.asarray, (labels, predictions, scores))
    categories = np.asarray(categories)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "human_fpr": float(fp / (tn + fp)) if tn + fp else None,
        "roc_auc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_order": ["Human", "AI"],
        "ai_subtypes": {category: {
            "count": int((categories == category).sum()),
            "recall": float((predictions[categories == category] == 1).mean()),
        } for category in ("inpainting", "text2image") if (categories == category).any()},
    }
