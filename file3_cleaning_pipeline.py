
# ==============================
# 03. STANDARDISATION & CLEANING
# ==============================

import os
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)

RAW_PATH = "data/raw/IPL.csv"
OUT_MATCHES = "data/processed/matches_clean.csv"
OUT_BALLS = "data/processed/balls_clean.csv"


def main():
    os.makedirs("data/processed", exist_ok=True)

    # ------------------------------
    # 1) Load + minimal base cleaning
    # ------------------------------
    df = pd.read_csv(RAW_PATH, low_memory=False)

    if "Unnamed: 0" in df.columns:
        df.drop(columns=["Unnamed: 0"], inplace=True)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    print("Raw shape:", df.shape)
    print("Raw matches:", df["match_id"].nunique())

    # ---------------------------------
    # 2) Standardise TEAM names (aliases)
    # ---------------------------------
    team_map = {
        "Delhi Daredevils": "Delhi Capitals",
        "Kings XI Punjab": "Punjab Kings",
        "Rising Pune Supergiant": "Rising Pune Supergiants",
        "Gujarat Lions": "Gujarat Lions",
        "Deccan Chargers": "Deccan Chargers",
        "Royal Challengers Bengaluru": "Royal Challengers Bangalore",
    }

    team_cols = [c for c in [
        "batting_team", "bowling_team",
        "team1", "team2",
        "toss_winner",
        "match_won_by"  # winner column in your dataset
    ] if c in df.columns]

    for c in team_cols:
        df[c + "_std"] = df[c].replace(team_map)

    print("\nTeam columns standardised:", team_cols)

    # --------------------------------
    # 3) Standardise VENUE names (aliases)
    # --------------------------------
    venue_map = {
        "Wankhede Stadium, Mumbai": "Wankhede Stadium",
        "MA Chidambaram Stadium, Chepauk": "MA Chidambaram Stadium",
        "MA Chidambaram Stadium, Chepauk, Chennai": "MA Chidambaram Stadium",
        "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium",
        "Punjab Cricket Association Stadium, Mohali": "Punjab Cricket Association Stadium",
        "Feroz Shah Kotla": "Arun Jaitley Stadium",
    }

    if "venue" in df.columns:
        df["venue_std"] = df["venue"].replace(venue_map)

    # City cleanup
    if "city" in df.columns:
        df["city_std"] = df["city"].replace({"": np.nan, "Unknown": np.nan})

    # -----------------------------------------
    # 4) Define analysis universe (main innings)
    # -----------------------------------------
    df_main = df[df["innings"].isin([1, 2])].copy()
    print("\nMain-innings shape:", df_main.shape)
    print("Main-innings matches:", df_main["match_id"].nunique())

    # Winner standardisation (your dataset uses match_won_by)
    if "match_won_by" not in df_main.columns:
        raise ValueError("Expected 'match_won_by' column not found in dataset.")
    df_main["winner_std"] = df_main["match_won_by"].replace(team_map)

    # -----------------------------------------
    # 5) Sanity checks
    # -----------------------------------------
    if all(c in df_main.columns for c in ["runs_total", "runs_batter", "runs_extras"]):
        mismatch = (df_main["runs_total"] != (df_main["runs_batter"] + df_main["runs_extras"])).sum()
        print("Run mismatch rows (main innings):", mismatch)

    if "over" in df_main.columns and "ball" in df_main.columns:
        print("Over range (main):", df_main["over"].min(), df_main["over"].max())
        print("Ball range (main):", df_main["ball"].min(), df_main["ball"].max())

    # -----------------------------------------
    # 6) Build CLEAN match-level table (1 row/match)
    # -----------------------------------------
    match_cols = [
        "match_id", "date", "season", "match_type", "event_name",
        "venue_std", "city_std",
        "toss_winner_std", "toss_decision",
        "winner_std",
        "result_type", "win_outcome", "method",
        "player_of_match", "superover_winner"
    ]
    match_cols = [c for c in match_cols if c in df_main.columns]

    matches_clean = df_main[match_cols].drop_duplicates("match_id").copy()

    print("\nMatches clean shape:", matches_clean.shape)
    print("Matches clean unique matches:", matches_clean["match_id"].nunique())

    # -----------------------------------------
    # 7) Build CLEAN ball-by-ball table (analysis-ready)
    # -----------------------------------------
    ball_keep = [
        "match_id", "date", "season",
        "innings", "over", "ball", "ball_no", "balls_per_over",
        "batting_team_std", "bowling_team_std",
        "striker", "non_striker", "bowler",
        "runs_total", "runs_batter", "runs_extras",
        "extra_type",
        "wicket_kind", "player_dismissed",
        "venue_std", "city_std"
    ]
    ball_keep = [c for c in ball_keep if c in df_main.columns]
    balls_clean = df_main[ball_keep].copy()

    print("\nBalls clean shape:", balls_clean.shape)

    # -----------------------------------------
    # 8) Save cleaned outputs
    # -----------------------------------------
    matches_clean.to_csv(OUT_MATCHES, index=False)
    balls_clean.to_csv(OUT_BALLS, index=False)

    print(f"\nSaved: {OUT_MATCHES}")
    print(f"Saved: {OUT_BALLS}")


if __name__ == "__main__":
    main()
