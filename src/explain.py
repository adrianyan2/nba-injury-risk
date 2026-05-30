"""
explain.py
----------
SHAP-based model explainability for the injury risk model.

Generates:
  - Global feature importance bar chart
  - SHAP beeswarm (summary) plot
  - Single-player waterfall / force plot
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

try:
    import shap
    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False

OUTPUT_DIR = Path("outputs")


def _get_explainer(model, X_background):
    """Return appropriate SHAP explainer for the model type."""
    model_name = type(model).__name__

    if model_name in ("XGBClassifier", "LGBMClassifier",
                      "RandomForestClassifier", "GradientBoostingClassifier",
                      "ExtraTreesClassifier"):
        return shap.TreeExplainer(model)

    # Fallback for any model
    return shap.KernelExplainer(
        model.predict_proba,
        shap.sample(X_background, 100),
    )


def compute_shap_values(model, X: pd.DataFrame, background: pd.DataFrame = None):
    """Compute SHAP values. Returns (explainer, shap_values array)."""
    if not _HAS_SHAP:
        print("SHAP not installed — run: pip install shap")
        return None, None

    bg = background if background is not None else X
    explainer  = _get_explainer(model, bg)
    shap_vals  = explainer.shap_values(X)

    # Binary classifiers return list [class0, class1] — keep class1 (injury)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    return explainer, shap_vals


def plot_global_importance(shap_vals: np.ndarray, feature_names: list,
                           top_n: int = 15, save_path: str = None):
    """Bar chart of mean |SHAP| per feature."""
    mean_abs = np.abs(shap_vals).mean(axis=0)
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": mean_abs})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(importance_df["feature"][::-1],
            importance_df["importance"][::-1],
            color="steelblue", alpha=0.85)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Top {top_n} Features — Global Injury Risk Importance")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close()
    return importance_df


def plot_summary(shap_vals: np.ndarray, X: pd.DataFrame, save_path: str = None):
    """SHAP beeswarm plot."""
    if not _HAS_SHAP:
        return
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, X, show=False, plot_size=(10, 7))
    plt.title("SHAP Summary — Injury Risk Drivers", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close()


def explain_single_prediction(model, X_row: pd.DataFrame,
                               explainer, shap_vals_row: np.ndarray,
                               player_name: str = "Player",
                               save_path: str = None):
    """Waterfall plot for a single game-row prediction."""
    if not _HAS_SHAP:
        return

    prob = model.predict_proba(X_row)[0][1]
    print(f"\n{player_name} — Predicted injury risk: {prob:.1%}")

    expl_obj = shap.Explanation(
        values        = shap_vals_row,
        base_values   = shap.TreeExplainer(model).expected_value,
        data          = X_row.values[0],
        feature_names = X_row.columns.tolist(),
    )
    if isinstance(expl_obj.base_values, (list, np.ndarray)):
        expl_obj.base_values = expl_obj.base_values[1]

    plt.figure(figsize=(10, 5))
    shap.waterfall_plot(expl_obj, show=False)
    plt.title(f"{player_name} — Risk Explanation", fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close()
