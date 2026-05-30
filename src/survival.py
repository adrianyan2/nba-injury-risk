"""
survival.py
-----------
Survival analysis for injury modeling using lifelines.

Instead of binary prediction (will player get injured this game?),
survival analysis answers: "how many more games until injury?"

Model: Cox Proportional Hazards (CoxPH)
  - hazard ratio tells us WHICH features increase injury rate
  - concordance index (C-index) measures discrimination

Usage:
    from src.survival import prepare_survival_df, fit_cox, plot_survival_curves
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.statistics import logrank_test
    _HAS_LIFELINES = True
except ImportError:
    _HAS_LIFELINES = False


DURATION_COL = "games_until_injury"
EVENT_COL    = "injury_occurred"

SURVIVAL_FEATURES = [
    "acwr", "rest_days", "back2back",
    "min_roll7d", "min_roll30d",
    "cum_season_games", "min_trend5",
    "is_home",
]


def prepare_survival_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a survival DataFrame from the game-log DataFrame.
    Each row = one game.
    duration = cumulative games played within a spell (since last injury/season start)
    event    = 1 if this game is followed by an injury gap
    """
    rows = []
    for (pid, season), grp in df.groupby(["PLAYER_ID", "SEASON"]):
        grp = grp.sort_values("GAME_DATE").reset_index(drop=True)
        spell_start = 0

        for i, row in grp.iterrows():
            duration = i - spell_start + 1
            event    = int(row.get("injury_next_7d", 0))
            feat_row = {f: row.get(f, np.nan) for f in SURVIVAL_FEATURES}
            rows.append({
                DURATION_COL: duration,
                EVENT_COL:    event,
                "PLAYER_ID":  pid,
                "SEASON":     season,
                **feat_row,
            })
            if event:
                spell_start = i + 1   # reset spell after injury

    return pd.DataFrame(rows).dropna()


def fit_cox(survival_df: pd.DataFrame) -> "CoxPHFitter | None":
    """Fit a Cox Proportional Hazards model. Returns the fitted fitter."""
    if not _HAS_LIFELINES:
        print("lifelines not installed — run: pip install lifelines")
        return None

    features = [c for c in SURVIVAL_FEATURES if c in survival_df.columns]
    fit_df   = survival_df[[DURATION_COL, EVENT_COL] + features].copy()
    fit_df   = fit_df.fillna(fit_df.median(numeric_only=True))

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(fit_df, duration_col=DURATION_COL, event_col=EVENT_COL)
    cph.print_summary()
    print(f"\nC-index (train): {cph.concordance_index_:.4f}")
    return cph


def plot_survival_curves(survival_df: pd.DataFrame,
                         group_col: str = "back2back",
                         save_path: str = None):
    """
    Kaplan-Meier survival curves split by a binary feature.
    Default: back-to-back games vs rested players.
    """
    if not _HAS_LIFELINES:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    kmf = KaplanMeierFitter()

    groups = survival_df[group_col].unique()
    colors = ["steelblue", "darkorange"]
    labels = {0: "Rested", 1: "Back-to-Back"} if group_col == "back2back" else {}

    for i, g in enumerate(sorted(groups)):
        mask = survival_df[group_col] == g
        label = labels.get(g, f"{group_col}={g}")
        kmf.fit(
            survival_df.loc[mask, DURATION_COL],
            event_observed=survival_df.loc[mask, EVENT_COL],
            label=label,
        )
        kmf.plot_survival_function(ax=ax, ci_show=True, color=colors[i % len(colors)])

    # Log-rank test
    g0 = survival_df[group_col] == sorted(groups)[0]
    g1 = survival_df[group_col] == sorted(groups)[1] if len(groups) > 1 else g0
    result = logrank_test(
        survival_df.loc[g0, DURATION_COL], survival_df.loc[g1, DURATION_COL],
        event_observed_A=survival_df.loc[g0, EVENT_COL],
        event_observed_B=survival_df.loc[g1, EVENT_COL],
    )
    ax.set_title(f"Kaplan-Meier Survival Curves by {group_col}\n"
                 f"Log-rank p = {result.p_value:.4f}", fontsize=12)
    ax.set_xlabel("Games Played in Spell")
    ax.set_ylabel("Probability of Remaining Injury-Free")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close()


def plot_hazard_ratios(cph, save_path: str = None):
    """Plot Cox model hazard ratios with confidence intervals."""
    if cph is None:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    cph.plot(ax=ax)
    ax.set_title("Cox PH — Hazard Ratios (injury risk factors)", fontsize=12)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close()
