"""
train.py
--------
Full training pipeline for the NBA Injury Risk model.

Steps:
  1. Load / collect data
  2. Feature engineering
  3. Train/test split (time-based — avoid data leakage)
  4. Baseline model comparison with cross-validation
  5. Hyperparameter tuning on best model
  6. Final evaluation + plots
  7. Survival analysis (Cox PH)
  8. SHAP explainability
  9. Save best model

Usage:
    python train.py
    python train.py --skip-survival    # skip lifelines step
    python train.py --max-players 50   # quick test run
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib, os
from pathlib import Path

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing   import StandardScaler

import mlflow
import mlflow.sklearn

from src.data_collector import load_or_collect
from src.features       import engineer_features, get_X_y
from src.models         import get_classifiers, get_param_grids
from src.evaluate       import (
    classification_metrics, cv_evaluate, compare_models,
    plot_roc_pr, plot_calibration, plot_confusion,
)
from src.explain        import compute_shap_values, plot_global_importance, plot_summary
from src.survival       import prepare_survival_df, fit_cox, plot_survival_curves, plot_hazard_ratios

OUTPUT = Path("outputs")
MODELS = Path("models")
OUTPUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

RANDOM_STATE = 42


def time_based_split(df: pd.DataFrame, test_seasons: list[str]):
    """Split into train/test based on season — no data leakage."""
    train = df[~df["SEASON"].isin(test_seasons)]
    test  = df[ df["SEASON"].isin(test_seasons)]
    return train, test


def main(args):
    print("=" * 65)
    print("  NBA Player Injury Risk — Training Pipeline")
    print("=" * 65)

    # ── 1. Data ────────────────────────────────────────────────────────────────
    print("\n[1] Loading data …")
    kwargs = {}
    if args.max_players:
        kwargs["max_players"] = args.max_players
    raw = load_or_collect(**kwargs)
    df  = engineer_features(raw)

    print(f"    Total rows  : {len(df):,}")
    print(f"    Players     : {df['PLAYER_ID'].nunique()}")
    print(f"    Seasons     : {sorted(df['SEASON'].unique())}")
    print(f"    Injury rate : {df['injury_next_7d'].mean():.2%}")

    # ── 2. Train / test split (temporal) ──────────────────────────────────────
    print("\n[2] Temporal train/test split …")
    train_df, test_df = time_based_split(df, test_seasons=["2023-24"])
    X_train, y_train  = get_X_y(train_df)
    X_test,  y_test   = get_X_y(test_df)

    print(f"    Train: {len(y_train):,} rows  (injury={y_train.mean():.2%})")
    print(f"    Test : {len(y_test):,}  rows  (injury={y_test.mean():.2%})")

    # ── 3. Baseline model comparison ──────────────────────────────────────────
    print("\n[3] Baseline cross-validation (5-fold stratified) …")
    print(f"    {'Model':<22}  {'CV ROC-AUC':>11}  {'CV PR-AUC':>10}  {'CV Brier':>9}")
    print("    " + "─" * 58)

    classifiers = get_classifiers()
    cv_results  = {}

    mlflow.set_experiment("nba_injury_risk")

    for name, model in classifiers.items():
        with mlflow.start_run(run_name=f"baseline_{name.replace(' ', '_')}"):
            res = cv_evaluate(model, X_train, y_train)
            cv_results[name] = res
            print(f"    {name:<22}  {res['CV ROC-AUC']:>11.4f}  "
                  f"{res['CV PR-AUC']:>10.4f}  {res['CV Brier']:>9.4f}")
            mlflow.log_metrics({k.replace(" ", "_"): v for k, v in res.items()})
            mlflow.log_param("model_type", name)

    leaderboard = compare_models(cv_results)
    leaderboard.to_csv(OUTPUT / "cv_leaderboard.csv")
    print(f"\n    Leaderboard saved → {OUTPUT}/cv_leaderboard.csv")

    # ── 4. Hyperparameter tuning on best model ─────────────────────────────────
    best_name = leaderboard.index[0]
    print(f"\n[4] Tuning best model: {best_name} …")

    param_grids = get_param_grids()
    best_model  = classifiers[best_name]

    if best_name in param_grids:
        skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        search = RandomizedSearchCV(
            best_model, param_grids[best_name],
            n_iter=30, cv=skf,
            scoring="roc_auc",
            random_state=RANDOM_STATE, n_jobs=-1, verbose=0,
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        print(f"    Best CV AUC: {search.best_score_:.4f}")
        print(f"    Best params: {search.best_params_}")
    else:
        best_model.fit(X_train, y_train)
        print(f"    No grid for {best_name} — using defaults")

    # ── 5. Final evaluation ────────────────────────────────────────────────────
    print("\n[5] Final test-set evaluation …")

    # Fit all classifiers on full training set for comparison plots
    fitted_models = {}
    test_probs    = {}
    final_results = {}

    for name, model in classifiers.items():
        if name == best_name:
            m = best_model
        else:
            m = model
            m.fit(X_train, y_train)
        fitted_models[name] = m
        prob = m.predict_proba(X_test)[:, 1]
        test_probs[name]    = prob
        met = classification_metrics(y_test, prob)
        final_results[name] = met
        print(f"    {name:<22}  ROC-AUC={met['ROC-AUC']:.4f}  "
              f"PR-AUC={met['PR-AUC']:.4f}  F1={met['F1']:.4f}")

    with mlflow.start_run(run_name="best_tuned_model"):
        m = final_results[best_name]
        mlflow.log_metrics({k.replace("-", "_"): v for k, v in m.items()})
        mlflow.log_param("model", best_name)

    # Plots
    plot_roc_pr(test_probs, y_test,
                save_path=str(OUTPUT / "eval_roc_pr.png"))
    plot_calibration(test_probs, y_test,
                     save_path=str(OUTPUT / "eval_calibration.png"))
    plot_confusion(y_test, test_probs[best_name], best_name,
                   save_path=str(OUTPUT / f"eval_confusion_{best_name.replace(' ', '_').lower()}.png"))

    print(f"\n    Plots saved to {OUTPUT}/")

    # ── 6. Survival analysis ───────────────────────────────────────────────────
    if not args.skip_survival:
        print("\n[6] Survival analysis (Cox Proportional Hazards) …")
        try:
            surv_df = prepare_survival_df(df)
            print(f"    Survival rows: {len(surv_df):,}")
            cph = fit_cox(surv_df)
            if cph:
                plot_survival_curves(surv_df, group_col="back2back",
                                     save_path=str(OUTPUT / "survival_km_b2b.png"))
                plot_hazard_ratios(cph,
                                   save_path=str(OUTPUT / "survival_hazard_ratios.png"))
                joblib.dump(cph, MODELS / "cox_ph_model.pkl")
                print(f"    Cox model saved → {MODELS}/cox_ph_model.pkl")
        except Exception as e:
            print(f"    Survival analysis skipped: {e}")
    else:
        print("\n[6] Survival analysis skipped (--skip-survival)")

    # ── 7. SHAP explainability ─────────────────────────────────────────────────
    print("\n[7] SHAP explainability …")
    try:
        sample = X_test.sample(min(500, len(X_test)), random_state=RANDOM_STATE)
        _, shap_vals = compute_shap_values(best_model, sample)

        if shap_vals is not None:
            plot_global_importance(
                shap_vals, sample.columns.tolist(),
                save_path=str(OUTPUT / "shap_global_importance.png"),
            )
            plot_summary(
                shap_vals, sample,
                save_path=str(OUTPUT / "shap_summary.png"),
            )
            print(f"    SHAP plots saved to {OUTPUT}/")
    except Exception as e:
        print(f"    SHAP skipped: {e}")

    # ── 8. Save best model ─────────────────────────────────────────────────────
    model_path = MODELS / f"best_{best_name.replace(' ', '_').lower()}.pkl"
    joblib.dump(best_model, model_path)
    joblib.dump(X_train.columns.tolist(), MODELS / "feature_names.pkl")
    print(f"\n[8] Best model saved → {model_path}")

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"  Best model   : {best_name}")
    bm = final_results[best_name]
    print(f"  ROC-AUC      : {bm['ROC-AUC']:.4f}")
    print(f"  PR-AUC       : {bm['PR-AUC']:.4f}")
    print(f"  F1 @ 0.30    : {bm['F1']:.4f}")
    print(f"  Brier score  : {bm['Brier']:.4f}")
    print("=" * 65)
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NBA Injury Risk Training Pipeline")
    parser.add_argument("--skip-survival", action="store_true",
                        help="Skip Cox survival analysis step")
    parser.add_argument("--max-players", type=int, default=None,
                        help="Limit number of players (for quick testing)")
    main(parser.parse_args())
