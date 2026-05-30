"""
data_collector.py
-----------------
Pulls NBA player game logs from nba_api and assembles a master DataFrame.

Injury labels are derived from a standard sports-science proxy:
  If a player appears in game N but then misses 3+ consecutive games,
  that absence is flagged as an injury event and game N is labelled
  as a "high-risk" game (injury_next_7d = 1).

Usage:
    python src/data_collector.py          # collect + save to data/
"""

import time
import json
import logging
from pathlib import Path

import pandas as pd
import numpy as np
from tqdm import tqdm

from nba_api.stats.endpoints import playergamelog, commonallplayers, leaguedashplayerstats
from nba_api.stats.static   import players as nba_players

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

DATA_DIR    = Path("data")
SEASONS     = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24"]
MIN_GAMES   = 20          # drop players with too few games
INJURY_GAP  = 3           # consecutive games missed to be called "injury"
SLEEP_SEC   = 0.65        # polite delay between API calls


# ── Helpers ───────────────────────────────────────────────────────────────────

def _all_active_player_ids() -> list[int]:
    """Return IDs of all players who were active in at least one target season."""
    all_p = nba_players.get_players()
    return [p["id"] for p in all_p if p["is_active"]]


def _fetch_player_season(player_id: int, season: str) -> pd.DataFrame | None:
    """Fetch one player's game log for one season. Returns None on failure."""
    try:
        gl = playergamelog.PlayerGameLog(
            player_id=player_id,
            season=season,
            timeout=10,
        )
        df = gl.get_data_frames()[0]
        if df.empty:
            return None
        df["PLAYER_ID"] = player_id
        df["SEASON"]    = season
        return df
    except Exception as e:
        log.debug(f"  skip player {player_id} season {season}: {e}")
        return None


# ── Injury labelling ──────────────────────────────────────────────────────────

def _label_injuries(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each player, sort games chronologically and label games where
    the player subsequently missed INJURY_GAP+ consecutive games.

    Adds columns:
        days_to_next_game   : days until next game log entry
        injury_next_7d      : 1 if player missed 7+ days after this game
        games_missed_after  : exact games missed after this row (within season)
    """
    df = df.copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df = df.sort_values(["PLAYER_ID", "SEASON", "GAME_DATE"]).reset_index(drop=True)

    results = []
    for (pid, season), grp in df.groupby(["PLAYER_ID", "SEASON"]):
        grp = grp.sort_values("GAME_DATE").reset_index(drop=True)
        grp["days_to_next_game"]  = (
            grp["GAME_DATE"].shift(-1) - grp["GAME_DATE"]
        ).dt.days
        grp["games_missed_after"] = 0
        grp["injury_next_7d"]     = 0

        # Estimate games missed: NBA teams play ~every 2 days on average.
        # >7 day gap almost certainly means missed games (injury or rest).
        grp["games_missed_after"] = ((grp["days_to_next_game"] - 1) / 2).clip(0).fillna(0).astype(int)
        grp["injury_next_7d"]     = (grp["days_to_next_game"] >= 7).astype(int)
        results.append(grp)

    return pd.concat(results, ignore_index=True)


# ── Main collection routine ───────────────────────────────────────────────────

def collect(seasons: list[str] = SEASONS, max_players: int | None = None) -> pd.DataFrame:
    """Pull game logs for all active players across seasons."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = DATA_DIR / "raw_gamelogs.parquet"

    if cache.exists():
        log.info(f"Loading cached data from {cache}")
        return pd.read_parquet(cache)

    player_ids = _all_active_player_ids()
    if max_players:
        player_ids = player_ids[:max_players]

    log.info(f"Fetching {len(player_ids)} players × {len(seasons)} seasons …")

    frames = []
    for pid in tqdm(player_ids, desc="Players"):
        for season in seasons:
            chunk = _fetch_player_season(pid, season)
            if chunk is not None:
                frames.append(chunk)
            time.sleep(SLEEP_SEC)

    if not frames:
        raise RuntimeError("No data collected — check network / nba_api version.")

    df = pd.concat(frames, ignore_index=True)
    df = _label_injuries(df)
    df.to_parquet(cache, index=False)
    log.info(f"Saved {len(df):,} rows to {cache}")
    return df


def load_or_collect(**kwargs) -> pd.DataFrame:
    return collect(**kwargs)


if __name__ == "__main__":
    df = collect()
    print(df.shape)
    print(df.head())
    print("Injury rate:", df["injury_next_7d"].mean().round(3))
