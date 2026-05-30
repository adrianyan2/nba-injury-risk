"""
models.py
---------
All model definitions and hyperparameter grids for the injury risk pipeline.

Three families:
1. Classical classifiers  (sklearn)
2. Gradient boosted trees (XGBoost, LightGBM)
3. Survival analysis      (lifelines — Cox PH)
"""

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline        import Pipeline
from sklearn.preprocessing   import StandardScaler
from sklearn.calibration     import CalibratedClassifierCV

try:
    from xgboost  import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    _HAS_LGB = False


# ── Classifier catalogue ──────────────────────────────────────────────────────

def get_classifiers() -> dict:
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=42
            )),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            max_depth=8, random_state=42, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05,
            max_depth=4, random_state=42,
        ),
    }
    if _HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            scale_pos_weight=5,   # handles class imbalance
            random_state=42, verbosity=0, eval_metric="logloss",
        )
    if _HAS_LGB:
        models["LightGBM"] = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            class_weight="balanced", random_state=42, verbose=-1,
        )
    return models


# ── Hyperparameter grids (RandomizedSearchCV) ─────────────────────────────────

def get_param_grids() -> dict:
    grids = {
        "Logistic Regression": {
            "clf__C":       [0.01, 0.1, 1, 10, 100],
            "clf__penalty": ["l1", "l2"],
            "clf__solver":  ["liblinear", "saga"],
        },
        "Random Forest": {
            "n_estimators":     [100, 200, 300],
            "max_depth":        [4, 6, 8, None],
            "min_samples_leaf": [1, 5, 10],
            "max_features":     ["sqrt", "log2"],
        },
        "Gradient Boosting": {
            "n_estimators":  [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth":     [3, 4, 5],
            "subsample":     [0.7, 0.85, 1.0],
        },
    }
    if _HAS_XGB:
        grids["XGBoost"] = {
            "n_estimators":     [100, 200, 300],
            "learning_rate":    [0.01, 0.05, 0.1],
            "max_depth":        [3, 4, 6],
            "subsample":        [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
        }
    if _HAS_LGB:
        grids["LightGBM"] = {
            "n_estimators":   [100, 200, 300],
            "learning_rate":  [0.01, 0.05, 0.1],
            "num_leaves":     [15, 31, 63],
            "min_child_samples": [5, 10, 20],
        }
    return grids


# ── Survival model ────────────────────────────────────────────────────────────

def get_survival_model():
    """
    Returns a lifelines CoxPHFitter.
    The survival model predicts TIME-TO-INJURY rather than binary risk.
    Input: DataFrame with duration (games played) and event (injury occurred).
    """
    try:
        from lifelines import CoxPHFitter
        return CoxPHFitter(penalizer=0.1)
    except ImportError:
        return None
