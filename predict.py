"""
predict.py
----------
Generate injury risk scores for a specific player.

Fetches their most recent game log via nba_api, engineers features,
and outputs a risk score with a human-readable explanation.

Usage:
    python predict.py --player "LeBron James"
    python predict.py --player "Stephen Curry" --games 10
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from nba_api.stats.static   import players as nba_players
from nba_api.stats.endpoints import playergamelog

from src.features import engineer_features, standardise_columns, FEATURE_COLS

MODEL_DIR = Path("models")
THRESHOLD = 0.30


def find_player_id(name: str) -> int | None:
    all_players = nba_players.get_players()
    name_lower  = name.lower().strip()
    for p in all_players:
        if p["full_name"].lower() == name_lower:
            return p["id"]
    # fuzzy fallback
    matches = [p for p in all_players if name_lower in p["full_name"].lower()]
    if matches:
        print(f"  Exact match not found. Using: {matches[0]['full_name']}")
        return matches[0]["id"]
    return None


def fetch_recent_games(player_id: int, season: str = "2023-24",
                       n_games: int = 10) -> pd.DataFrame:
    gl = playergamelog.PlayerGameLog(
        player_id=player_id, season=season, timeout=10
    )
    df = gl.get_data_frames()[0]
    df["PLAYER_ID"] = player_id
    df["SEASON"]    = season
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["injury_next_7d"] = 0   # placeholder for feature engineering
    return df.head(n_games)


def predict_risk(player_name: str, n_games: int = 10) -> pd.DataFrame:
    """Return a DataFrame of recent games with predicted injury risk scores."""
    # Load model
    model_files = sorted(MODEL_DIR.glob("best_*.pkl"))
    if not model_files:
        raise FileNotFoundError(
            "No trained model found. Run: python train.py"
        )
    model       = joblib.load(model_files[-1])
    feat_names  = joblib.load(MODEL_DIR / "feature_names.pkl")

    print(f"Using model: {model_files[-1].name}")

    # Fetch player data
    pid = find_player_id(player_name)
    if pid is None:
        raise ValueError(f"Player '{player_name}' not found in NBA database.")

    print(f"Fetching game log for {player_name} (ID={pid}) …")
    raw = fetch_recent_games(pid, n_games=n_games + 30)  # extra for rolling
    df  = engineer_features(raw)

    available = [c for c in feat_names if c in df.columns]
    missing   = [c for c in feat_names if c not in df.columns]
    if missing:
        for col in missing:
            df[col] = 0.0

    X = df[feat_names].fillna(0)
    probs = model.predict_proba(X)[:, 1]

    output = df[["GAME_DATE", "MATCHUP"]].copy() if "MATCHUP" in df.columns \
             else df[["GAME_DATE"]].copy()
    output["minutes"]            = df.get("minutes", np.nan)
    output["injury_risk_score"]  = probs.round(4)
    output["risk_level"]         = pd.cut(
        probs,
        bins=[0, 0.15, THRESHOLD, 0.50, 1.0],
        labels=["Low", "Moderate", "High", "Very High"],
    )
    output["acwr"]     = df.get("acwr",     np.nan).round(3)
    output["rest_days"]= df.get("rest_days",np.nan).round(0)
    output["back2back"]= df.get("back2back",np.nan)

    return output.tail(n_games).sort_values("GAME_DATE", ascending=False)


def main():
    parser = argparse.ArgumentParser(description="NBA Injury Risk Predictor")
    parser.add_argument("--player", type=str, required=True,
                        help="Player full name, e.g. 'LeBron James'")
    parser.add_argument("--games",  type=int, default=10,
                        help="Number of recent games to show (default: 10)")
    args = parser.parse_args()

    try:
        results = predict_risk(args.player, n_games=args.games)
    except Exception as e:
        print(f"Error: {e}")
        return

    print(f"\n{'─'*70}")
    print(f"  Injury Risk Report — {args.player}")
    print(f"{'─'*70}")
    print(results.to_string(index=False))

    latest = results.iloc[0]
    risk   = float(latest["injury_risk_score"])
    print(f"\n  ► Latest game risk score : {risk:.1%}  [{latest['risk_level']}]")

    if risk >= 0.50:
        print("  ⚠ VERY HIGH risk — consider load management or medical review.")
    elif risk >= THRESHOLD:
        print("  ⚠ HIGH risk — monitor minutes and back-to-back scheduling.")
    elif risk >= 0.15:
        print("  ✓ Moderate risk — normal monitoring advised.")
    else:
        print("  ✓ Low risk — player appears to be in good shape.")


if __name__ == "__main__":
    main()
