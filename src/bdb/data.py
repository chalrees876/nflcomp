"""Data loading and wrangling helpers for Big Data Bowl 2027.

Usage (from a notebook in notebooks/):
    import sys; sys.path.append("../src")
    from bdb import data
    players = data.player_table()        # one row per prospect: bio + combine + career
    ct = data.combine_tracking()         # 10 Hz combine drill tracking
    gt = data.game_tracking([2023])      # 10 Hz in-game tracking (big! cached to parquet)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "processed"

# Seasons of NFL data that exist for each draft class (2023, 2024, 2025 seasons in tracking).
LAST_SEASON = 2025

COMBINE_DRILLS = ["ten_yd_split", "forty", "vertical", "broad_jump",
                  "three_cone", "short_shuttle", "bench_reps"]
MEASUREMENTS = ["combine_height", "combine_weight", "hand_size", "arm_length", "wing_span"]
# Lower is better for these timed drills (flip sign if you want "higher = better").
LOWER_IS_BETTER = {"ten_yd_split", "forty", "three_cone", "short_shuttle"}


def _csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(ROOT / name, **kw)


def _cached(name: str, loader) -> pd.DataFrame:
    """Read data/processed/<name>.parquet, building it from CSV the first time."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = loader()
    df.to_parquet(path, index=False)
    return df


# ---------------------------------------------------------------- small tables
def players() -> pd.DataFrame:
    df = _csv("players.csv", parse_dates=["birth_date"])
    df["drafted"] = df["draft_round"].notna()
    return df


def combine_results() -> pd.DataFrame:
    return _csv("combine_results.csv")


def career() -> pd.DataFrame:
    return _csv("player_career_successes.csv")


def games() -> pd.DataFrame:
    return _csv("games.csv")


def player_table() -> pd.DataFrame:
    """One row per prospect (510): bio + combine + career outcomes + exposure.

    Adds a few *descriptive* helper columns — deciding which one is your
    "success" target is up to you.
    """
    df = (players()
          .merge(combine_results().drop(columns="draft_year"), on="nfl_id", how="left")
          .merge(career(), on="nfl_id", how="left"))

    # Age on combine day (approx: combines are early March)
    combine_day = pd.to_datetime(df["draft_year"].astype(str) + "-03-01")
    df["age_at_combine"] = (combine_day - df["birth_date"]).dt.days / 365.25

    # Exposure: how many NFL seasons each class could have played (right-censoring!)
    df["seasons_available"] = LAST_SEASON - df["draft_year"] + 1

    df["career_scrimmage_snaps"] = df["career_offensive_snaps"] + df["career_defensive_snaps"]
    df["snaps_per_season"] = df["career_scrimmage_snaps"] / df["seasons_available"]
    df["start_rate"] = np.where(df["career_games_active"] > 0,
                                df["career_games_started"] / df["career_games_active"], 0.0)
    df["any_honor"] = (df[["ap_all_pro_1st_team", "ap_all_pro_2nd_team",
                           "pro_bowl_original_ballot"]].sum(axis=1) > 0)

    # Which drills each player actually ran (missingness is informative!)
    for c in COMBINE_DRILLS:
        df[f"ran_{c}"] = df[c].notna()
    return df


def standardize_within(df: pd.DataFrame, cols: list[str], by: str = "combine_position") -> pd.DataFrame:
    """Add z_<col> columns standardized within position group (a 4.4 forty means
    something very different for a WR than an OL). Timed drills are sign-flipped
    so that positive z always means 'better'."""
    out = df.copy()
    for c in cols:
        g = out.groupby(by)[c]
        z = (out[c] - g.transform("mean")) / g.transform("std")
        out[f"z_{c}"] = -z if c in LOWER_IS_BETTER else z
    return out


# ---------------------------------------------------------------- tracking
def combine_tracking(players_only: bool = True) -> pd.DataFrame:
    def load():
        df = _csv("combine_tracking.csv")
        df["time"] = pd.to_datetime(df["time"])
        return df
    df = _cached("combine_tracking", load)
    if players_only:
        df = df[df["entity_type"] == "PLAYER"]
    return df


def game_tracking(seasons=(2023, 2024, 2025), columns: list[str] | None = None) -> pd.DataFrame:
    """In-game tracking for the prospects only (not all 22 players).
    Files are ~2 GB of CSV total, so each season is cached to parquet on first load
    (first call is slow; later calls take seconds). Pass `columns` to save memory."""
    frames = []
    for s in seasons:
        def load(s=s):
            df = _csv(f"game_tracking_{s}.csv")
            df["time"] = pd.to_datetime(df["time"])
            return df
        df = _cached(f"game_tracking_{s}", load)
        frames.append(df[columns] if columns else df)
    return pd.concat(frames, ignore_index=True)


def player_play() -> pd.DataFrame:
    return _cached("player_play", lambda: _csv("player_play.csv", low_memory=False))


def attempt_summary(ct: pd.DataFrame) -> pd.DataFrame:
    """Collapse combine tracking to one row per (player, drill, attempt) with
    simple kinematic summaries. A starting point — engineer your own features!"""
    keys = ["nfl_id", "drill_type", "drill_name", "attempt"]
    return (ct.groupby(keys)
              .agg(duration_s=("time", lambda t: (t.max() - t.min()).total_seconds()),
                   max_speed=("s", "max"),
                   mean_speed=("s", "mean"),
                   max_accel=("a", "max"),
                   distance=("dis", "sum"),
                   n_frames=("s", "size"))
              .reset_index())
