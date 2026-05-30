"""
features.py
-----------
All feature engineering for the injury risk model.

Key concepts
~~~~~~~~~~~~
ACWR  (Acute:Chronic Workload Ratio)
    acute_load  = rolling 7-day minutes
    chronic_load = rolling 28-day minutes / 4
    ACWR = acute / (chronic + ε)
    Values > 1.5 are associated with elevated injury risk in sports science literature.

Rolling windows: 3, 7, 14, 30 days for minutes and games played.
Back-to-back detection from game date differences.
"""

import numpy as np
import pandas as pd

TARGET      = "injury_next_7d"
DROP_COLS   = [
    "GAME_DATE", "MATCHUP", "WL", "VIDEO_AVAILABLE",
    "SEASON_ID", "Game_ID", "GAME_ID",
    "days_to_next_game", "games_missed_after",
]


# ── Raw column standardisation ────────────────────────────────────────────────

def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename nba_api columns to friendlier names."""
    rename = {
        "MIN":     "minutes",
        "PTS":     "points",
        "REB":     "rebounds",
        "AST":     "assists",
        "STL":     "steals",
        "BLK":     "blocks",
        "TOV":     "turnovers",
        "FGA":     "fga",
        "FGM":     "fgm",
        "FG3A":    "fg3a",
        "FG3M":    "fg3m",
        "FTA":     "fta",
        "FTM":     "ftm",
        "PLUS_MINUS": "plus_minus",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    if "minutes" in df.columns and df["minutes"].dtype == object:
        df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)
    return df


# ── Per-player rolling features ───────────────────────────────────────────────

def _rolling_player(grp: pd.DataFrame) -> pd.DataFrame:
    grp = grp.sort_values("GAME_DATE").copy()
    mins = grp["minutes"]

    # Rolling minute loads
    for w in [3, 7, 14, 30]:
        grp[f"min_roll{w}d"] = (
            mins.rolling(w, min_periods=1).sum()
        )
        grp[f"games_roll{w}d"] = (
            mins.gt(0).rolling(w, min_periods=1).sum()
        )

    # ACWR  — acute (7d) / chronic (28d / 4)
    acute   = grp["min_roll7d"]
    chronic = grp["min_roll30d"] / 4
    grp["acwr"] = acute / (chronic + 1e-6)

    # Rest days
    grp["rest_days"] = grp["GAME_DATE"].diff().dt.days.fillna(3).clip(0, 14)
    grp["back2back"] = (grp["rest_days"] == 1).astype(int)

    # Cumulative season load
    grp["cum_season_min"]   = mins.cumsum()
    grp["cum_season_games"] = grp.index.to_series().rank(method="first").astype(int)

    # Minute trend: are minutes increasing? (slope over last 5 games)
    def _slope(x):
        if len(x) < 2:
            return 0.0
        return float(np.polyfit(range(len(x)), x, 1)[0])

    grp["min_trend5"] = mins.rolling(5, min_periods=2).apply(_slope, raw=True).fillna(0)

    return grp


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature engineering pipeline. Returns ML-ready DataFrame."""
    df = df.copy()
    df = standardise_columns(df)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    # Add player age proxy from season
    if "SEASON" in df.columns:
        df["season_year"] = df["SEASON"].str[:4].astype(int)

    # Per-player rolling features
    df = (
        df.groupby("PLAYER_ID", group_keys=False)
          .apply(_rolling_player)
          .reset_index(drop=True)
    )

    # Home / away
    if "MATCHUP" in df.columns:
        df["is_home"] = df["MATCHUP"].str.contains("vs\\.").astype(int)

    # Drop rows where we can't compute a label
    df = df.dropna(subset=[TARGET])

    return df


# ── Feature selection ─────────────────────────────────────────────────────────

FEATURE_COLS = [
    "minutes",
    "points", "rebounds", "assists", "steals", "blocks", "turnovers",
    "plus_minus",
    "min_roll3d", "min_roll7d", "min_roll14d", "min_roll30d",
    "games_roll3d", "games_roll7d", "games_roll14d", "games_roll30d",
    "acwr",
    "rest_days", "back2back",
    "cum_season_min", "cum_season_games",
    "min_trend5",
    "is_home",
]


def get_X_y(df: pd.DataFrame):
    """Return feature matrix X and target y from engineered DataFrame."""
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()
    y = df[TARGET].copy()
    # Impute any remaining NaN with column median
    X = X.fillna(X.median())
    return X, y
