
# ==============================
# 04. IPL ANALYTICS 
# ==============================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", None)

MATCHES_PATH = "data/processed/matches_clean.csv"
BALLS_PATH = "data/processed/balls_clean.csv"

HIGH_SCORE_THRESHOLD = 250


def determine_win_type(row: pd.Series) -> str:
    decision = row.get("toss_decision")
    toss_winner = row.get("toss_winner_std")
    winner = row.get("winner_std")

    if pd.isna(decision) or pd.isna(toss_winner) or pd.isna(winner):
        return np.nan
    if decision not in ("bat", "field"):
        return np.nan

    if toss_winner == winner:
        return "chase" if decision == "field" else "defend"
    else:
        return "defend" if decision == "field" else "chase"


def main():
    if not os.path.exists(MATCHES_PATH) or not os.path.exists(BALLS_PATH):
        raise FileNotFoundError("Cleaned files not found. Run scripts/file3_cleaning_pipeline.py first.")

    matches = pd.read_csv(MATCHES_PATH, low_memory=False)
    balls = pd.read_csv(BALLS_PATH, low_memory=False)

    print("Matches:", matches.shape)
    print("Balls:", balls.shape)

    # ------------------------------
    # A1) Most runs by team
    # ------------------------------
    team_runs = (
        balls.groupby("batting_team_std")["runs_total"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"batting_team_std": "team", "runs_total": "total_runs"})
    )

    print("\nA1) Top teams by total runs:")
    print(team_runs.head(10))

    plt.figure(figsize=(10, 6))
    plt.barh(team_runs.head(10)["team"][::-1], team_runs.head(10)["total_runs"][::-1])
    plt.title("Top 10 Teams by Total Runs Scored (IPL)")
    plt.xlabel("Total Runs")
    plt.ylabel("Team")
    plt.tight_layout()
    plt.show()

    # ------------------------------
    # A2) Toss impact
    # ------------------------------
    matches["toss_win_match_win"] = (matches["toss_winner_std"] == matches["winner_std"])

    toss_impact_pct = (
        matches["toss_win_match_win"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
        .rename(index={True: "Won Toss & Match", False: "Won Toss, Lost Match"})
    )

    print("\nA2) Toss impact (% of matches):")
    print(toss_impact_pct)

    plt.figure(figsize=(7, 4))
    plt.bar(toss_impact_pct.index, toss_impact_pct.values)
    plt.title("Impact of Winning the Toss on Match Outcome")
    plt.ylabel("Percentage of Matches")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

    # ------------------------------
    # A3) Toss decision impact
    # ------------------------------
    matches["toss_team_won_match"] = (matches["toss_winner_std"] == matches["winner_std"])

    toss_decision_impact = (
        matches.dropna(subset=["toss_decision"])
        .groupby("toss_decision")["toss_team_won_match"]
        .mean()
        .mul(100)
        .round(2)
        .reset_index()
        .rename(columns={"toss_team_won_match": "win_percentage"})
        .sort_values("win_percentage", ascending=False)
    )

    print("\nA3) Win % by toss decision (team that won toss):")
    print(toss_decision_impact)

    plt.figure(figsize=(6, 4))
    plt.bar(toss_decision_impact["toss_decision"], toss_decision_impact["win_percentage"])
    plt.title("Win % by Toss Decision (Team that Won Toss)")
    plt.ylabel("Win Percentage")
    plt.xlabel("Toss Decision")
    plt.tight_layout()
    plt.show()

    # ------------------------------
    # A4) Venue-wise toss decision split
    # ------------------------------
    venue_toss_split = (
        matches.dropna(subset=["venue_std", "toss_decision"])
        .groupby("venue_std")["toss_decision"]
        .value_counts(normalize=True)
        .unstack()
        .fillna(0)
        .mul(100)
    )
    venue_toss_split["matches"] = matches.groupby("venue_std").size()
    venue_toss_split = venue_toss_split.sort_values("matches", ascending=False)

    print("\nA4) Top venues by match count (toss decision %):")
    print(venue_toss_split.head(10))

    top_venues = venue_toss_split.head(10)
    cols = [c for c in ["bat", "field"] if c in top_venues.columns]
    if cols:
        ax = top_venues[cols].plot(kind="bar", stacked=True, figsize=(11, 6))
        ax.set_title("Toss Decision Split at Top 10 Venues (by match count)")
        ax.set_ylabel("Percentage of Matches")
        ax.set_xlabel("Venue")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()

    # ============================================================
    # B) Venue win patterns (chase vs defend)
    # ============================================================
    matches["win_type"] = matches.apply(determine_win_type, axis=1)

    print("\nB1) Win type distribution (overall):")
    print(matches["win_type"].value_counts(dropna=False))

    venue_win_pattern = (
        matches.dropna(subset=["win_type", "venue_std"])
        .groupby("venue_std")["win_type"]
        .value_counts(normalize=True)
        .mul(100)
        .rename("win_percentage")
        .reset_index()
    )

    venue_win_pivot = (
        venue_win_pattern.pivot(index="venue_std", columns="win_type", values="win_percentage")
        .fillna(0)
    )
    venue_win_pivot["matches"] = matches.groupby("venue_std").size()
    venue_win_pivot = venue_win_pivot.sort_values("matches", ascending=False)

    print("\nB1) Top venues by match count (chase/defend win %):")
    print(venue_win_pivot.head(15))

    venues_for_plot = venue_win_pivot[venue_win_pivot["matches"] >= 30].head(10)
    if len(venues_for_plot) > 0:
        ax = venues_for_plot[["chase", "defend"]].plot(kind="bar", stacked=True, figsize=(11, 6))
        ax.set_title("Chasing vs Defending Win % (Venues with ≥ 30 Matches)")
        ax.set_ylabel("Win Percentage")
        ax.set_xlabel("Venue")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()

    # ============================================================
    # C) High-score defense (250+ first innings)
    # ============================================================
    first_innings_team_scores = (
        balls[balls["innings"] == 1]
        .groupby(["match_id", "batting_team_std", "venue_std"])["runs_total"]
        .sum()
        .reset_index()
        .rename(columns={
            "batting_team_std": "team_batting_first",
            "runs_total": "first_innings_runs"
        })
    )

    high_scores = first_innings_team_scores[
        first_innings_team_scores["first_innings_runs"] >= HIGH_SCORE_THRESHOLD
    ].copy()

    print(f"\nC) Total {HIGH_SCORE_THRESHOLD}+ first-innings scores:", len(high_scores))
    if len(high_scores) > 0:
        print("\nTop 10 highest first-innings scores:")
        print(high_scores.sort_values("first_innings_runs", ascending=False).head(10))

    high_score_matches = high_scores.merge(
        matches[["match_id", "winner_std"]],
        on="match_id",
        how="left"
    )

    high_score_matches["defended_successfully"] = (
        high_score_matches["team_batting_first"] == high_score_matches["winner_std"]
    )

    if len(high_score_matches) > 0:
        overall_success = high_score_matches["defended_successfully"].mean() * 100
        print(f"\nC) Overall defense success rate for {HIGH_SCORE_THRESHOLD}+ scores: {overall_success:.2f}%")

        venue_high_defense = (
            high_score_matches
            .groupby("venue_std")["defended_successfully"]
            .agg(
                matches_with_250_plus="count",
                defense_success_rate=lambda x: round(x.mean() * 100, 2)
            )
            .sort_values("matches_with_250_plus", ascending=False)
        )

        print(f"\nC) Venue-wise defense performance for {HIGH_SCORE_THRESHOLD}+ (all venues):")
        print(venue_high_defense)

        venue_high_defense_filtered = venue_high_defense[venue_high_defense["matches_with_250_plus"] >= 2]
        if len(venue_high_defense_filtered) > 0:
            ax = venue_high_defense_filtered["defense_success_rate"].plot(kind="bar", figsize=(11, 6))
            ax.set_title(f"Defense Win % for {HIGH_SCORE_THRESHOLD}+ Scores (Venues with ≥ 2 such matches)")
            ax.set_ylabel("Defense Win Percentage")
            ax.set_xlabel("Venue")
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()
            plt.show()
    else:
        print(f"\nC) No matches found with {HIGH_SCORE_THRESHOLD}+ first-innings totals.")

    # ============================================================
    # D) Add-ons we discussed
    # ============================================================
    # D1) Average first innings score by venue
    first_innings_by_match = (
        balls[balls["innings"] == 1]
        .groupby(["match_id", "venue_std"])["runs_total"]
        .sum()
        .reset_index()
    )

    avg_first_innings_by_venue = (
        first_innings_by_match
        .groupby("venue_std")["runs_total"]
        .mean()
        .round(2)
        .reset_index()
        .rename(columns={"runs_total": "avg_first_innings_score"})
        .sort_values("avg_first_innings_score", ascending=False)
    )

    print("\nD1) Top venues by average 1st innings score:")
    print(avg_first_innings_by_venue.head(10))

    avg_first_innings_by_venue.head(10).plot(
        x="venue_std",
        y="avg_first_innings_score",
        kind="bar",
        figsize=(10, 5),
        title="Average First-Innings Score by Venue (Top 10)"
    )
    plt.ylabel("Average Runs")
    plt.xlabel("Venue")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

    # D2) Chase win % by venue
    venue_chase_win_pct = (
        matches.dropna(subset=["venue_std", "win_type"])
        .assign(chase_win=lambda x: x["win_type"] == "chase")
        .groupby("venue_std")["chase_win"]
        .mean()
        .mul(100)
        .round(2)
        .reset_index(name="chase_win_percentage")
        .sort_values("chase_win_percentage", ascending=False)
    )

    print("\nD2) Top venues by chase win %:")
    print(venue_chase_win_pct.head(10))

    # D3) Score bucket distribution
    bins = [0, 160, 180, 200, 220, 250, 1000]
    labels = ["<160", "160–179", "180–199", "200–219", "220–249", "250+"]

    first_innings_by_match["score_bucket"] = pd.cut(
        first_innings_by_match["runs_total"],
        bins=bins,
        labels=labels,
        right=False
    )

    bucket_distribution = (
        first_innings_by_match["score_bucket"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
        .reindex(labels)
    )

    print("\nD3) First-innings score bucket distribution (% of matches):")
    print(bucket_distribution)

    plt.figure(figsize=(8, 4))
    plt.bar(bucket_distribution.index.astype(str), bucket_distribution.values)
    plt.title("First-Innings Score Distribution (Buckets)")
    plt.ylabel("Percentage of Matches")
    plt.xlabel("Score Bucket")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

    # D4) Teams that defend 250+ best
    if len(high_score_matches) > 0:
        team_high_defense = (
            high_score_matches
            .groupby("team_batting_first")["defended_successfully"]
            .agg(
                matches_with_250_plus="count",
                defense_success_rate=lambda x: round(x.mean() * 100, 2)
            )
            .sort_values("matches_with_250_plus", ascending=False)
        )
        print(f"\nD4) Team-wise defense performance for {HIGH_SCORE_THRESHOLD}+:")
        print(team_high_defense)

    # ============================================================
    # E) Home vs Away (wins-only mapping-based)
    # ============================================================
    home_venues = {
        "Mumbai Indians": ["Wankhede Stadium"],
        "Chennai Super Kings": ["MA Chidambaram Stadium"],
        "Royal Challengers Bangalore": ["M Chinnaswamy Stadium"],
        "Kolkata Knight Riders": ["Eden Gardens"],
        "Delhi Capitals": ["Arun Jaitley Stadium"],
        "Rajasthan Royals": ["Sawai Mansingh Stadium"],
        "Sunrisers Hyderabad": ["Rajiv Gandhi International Stadium"],
        "Punjab Kings": ["Punjab Cricket Association Stadium"],
        "Gujarat Titans": ["Narendra Modi Stadium"],
        "Lucknow Super Giants": ["Bharat Ratna Shri Atal Bihari Vajpayee Ekana Stadium"],
    }

    def home_away_for_winner(row):
        team = row["winner_std"]
        venue = row["venue_std"]
        if team in home_venues and venue in home_venues[team]:
            return "Home"
        return "Away"

    matches["home_away_win"] = matches.apply(home_away_for_winner, axis=1)

    home_away_win_pct = (
        matches.dropna(subset=["winner_std", "home_away_win"])
        .groupby(["winner_std", "home_away_win"])
        .size()
        .unstack(fill_value=0)
    )

    home_away_win_pct["total_wins"] = home_away_win_pct.sum(axis=1)
    home_away_win_pct["home_win_pct"] = (home_away_win_pct.get("Home", 0) / home_away_win_pct["total_wins"] * 100).round(2)
    home_away_win_pct["away_win_pct"] = (home_away_win_pct.get("Away", 0) / home_away_win_pct["total_wins"] * 100).round(2)

    home_away_win_pct = home_away_win_pct.sort_values("home_win_pct", ascending=False)

    print("\nE) Home vs Away win % by team (wins only, mapping-based):")
    print(home_away_win_pct[["home_win_pct", "away_win_pct", "total_wins"]])

    home_away_win_pct[["home_win_pct", "away_win_pct"]].plot(kind="bar", figsize=(12, 6))
    plt.title("Home vs Away Win Percentage by Team (Wins only, based on home venue mapping)")
    plt.ylabel("Win Percentage Share")
    plt.xlabel("Team")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
