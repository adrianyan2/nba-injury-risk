"""
evaluate.py
-----------
Classification metrics suited for imbalanced injury labels.

Key metrics
~~~~~~~~~~~
ROC-AUC    : discrimination (threshold-independent)
PR-AUC     : precision-recall (better for rare events)
Brier score: calibration (predicted probabilities vs actual)
F1 @ 0.3   : practical threshold — err on side of caution
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    f1_score, classification_report, confusion_matrix,
    roc_curve, precision_recall_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.calibration import calibration_curve

THRESHOLD = 0.30   # conservative: flag high-risk games early


def classification_metrics(y_true, y_prob, threshold: float = THRESHOLD) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "ROC-AUC":    roc_auc_score(y_true, y_prob),
        "PR-AUC":     average_precision_score(y_true, y_prob),
        "Brier":      brier_score_loss(y_true, y_prob),
        "F1":         f1_score(y_true, y_pred, zero_division=0),
        "Precision":  f1_score(y_true, y_pred, average=None, zero_division=0)[1] if y_pred.sum() > 0 else 0,
        "Recall":     f1_score(y_true, y_pred, average=None, zero_division=0, labels=[1])[0],
    }


def cv_evaluate(model, X, y, cv: int = 5) -> dict:
    skf     = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scoring = {
        "roc_auc":    "roc_auc",
        "pr_auc":     "average_precision",
        "brier":      "neg_brier_score",
    }
    res = cross_validate(model, X, y, cv=skf, scoring=scoring,
                         return_train_score=False, n_jobs=-1)
    return {
        "CV ROC-AUC":  res["test_roc_auc"].mean(),
        "CV ROC std":  res["test_roc_auc"].std(),
        "CV PR-AUC":   res["test_pr_auc"].mean(),
        "CV PR std":   res["test_pr_auc"].std(),
        "CV Brier":   -res["test_brier"].mean(),
    }


def compare_models(results: dict) -> pd.DataFrame:
    rows = [{"Model": k, **v} for k, v in results.items()]
    return pd.DataFrame(rows).set_index("Model").sort_values("CV ROC-AUC", ascending=False)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_roc_pr(models_probs: dict, y_true, save_path: str = None):
    """Plot ROC and Precision-Recall curves for multiple models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, y_prob in models_probs.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=2)

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        axes[1].plot(rec, prec, label=f"{name} (AP={pr_auc:.3f})", linewidth=2)

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curves")
    axes[0].legend(fontsize=9)

    baseline_rate = y_true.mean()
    axes[1].axhline(baseline_rate, color="k", linestyle="--",
                    linewidth=1, label=f"Baseline ({baseline_rate:.2f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curves")
    axes[1].legend(fontsize=9)

    plt.suptitle("Model Discrimination — Injury Risk", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close()


def plot_calibration(models_probs: dict, y_true, save_path: str = None):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for name, y_prob in models_probs.items():
        fraction_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10)
        ax.plot(mean_pred, fraction_pos, marker="o", label=name, linewidth=2)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curves")
    ax.legend(fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close()


def plot_confusion(y_true, y_prob, model_name: str,
                   threshold: float = THRESHOLD, save_path: str = None):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Injury", "Injury"],
                yticklabels=["No Injury", "Injury"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name} (threshold={threshold})")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close()
    print(classification_report(y_true, y_pred,
          target_names=["No Injury", "Injury"], zero_division=0))
