"""Scikit-learn evaluation suite: Accuracy, Precision, Sensitivity, Specificity, F1, ROC-AUC, and Confusion Matrix."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(y_true: List[int], y_probs: np.ndarray, class_names: List[str], normal_idx: int = 2) -> Dict:
    y_pred = y_probs.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred)

    # Binary abnormal-vs-normal slice metrics
    y_bin = np.array([0 if y == normal_idx else 1 for y in y_true])
    anom_scores = 1.0 - y_probs[:, normal_idx]
    b_pred = (anom_scores >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_bin, b_pred, labels=[0, 1]).ravel()

    fpr, tpr, _ = roc_curve(y_bin, anom_scores)

    return {
        "multiclass": {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "macro_roc_auc": float(roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")),
            "confusion_matrix": cm.tolist(),
            "labels": class_names,
        },
        "binary_abnormal": {
            "accuracy": float((tp + tn) / max(1, tp + tn + fp + fn)),
            "precision": float(tp / max(1, tp + fp)),
            "recall_sensitivity": float(tp / max(1, tp + fn)),
            "specificity": float(tn / max(1, tn + fp)),
            "f1": float(f1_score(y_bin, b_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_bin, anom_scores)),
            "confusion": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
            "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        },
    }


def save_plots(report: Dict, output_dir: str | Path = "outputs") -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        report["multiclass"]["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=report["multiclass"]["labels"],
        yticklabels=report["multiclass"]["labels"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Ground Truth")
    plt.title("NeuroScan AI — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close()

    # ROC Curve
    plt.figure(figsize=(6, 5))
    plt.plot(
        report["binary_abnormal"]["roc_curve"]["fpr"],
        report["binary_abnormal"]["roc_curve"]["tpr"],
        color="#0891b2",
        lw=2,
        label=f"AUC = {report['binary_abnormal']['roc_auc']:.3f}",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title("Abnormal Slice Detection ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out / "roc_curve.png", dpi=150)
    plt.close()

    (out / "python_eval_report.json").write_text(json.dumps(report, indent=2))
