
"""
=========================================================
Project: NFL Super Bowl Prediction
Program: nfl_predictor.py
Version: 1.1

Description:
    Calculate NFL team statistics, normalize performance
    categories, and generate weighted power rankings.
=========================================================
"""

import pandas as pd
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# CSV file location
CSV_FILE = BASE_DIR / "data" / "games.csv"

SEASON = 2026

WIN_WEIGHT = 0.35
OFFENSE_WEIGHT = 0.15
DEFENSE_WEIGHT = 0.15
POINT_DIFF_WEIGHT = 0.35


# =======================================================
# Step 1: Load NFL historical data
# =======================================================

def load_data(filename):

    df = pd.read_csv(filename)

    # Remove games that have not been completed
    df = df.dropna(
        subset=["home_score", "away_score"]
    )

    return df


# =======================================================
# Step 2: Calculate individual team statistics
# =======================================================

def calculate_team_stats(df, season):

    # Filter by season and regular-season games
    df = df[
        (df["season"] == season) &
        (df["game_type"] == "REG")
    ]

    # Extract home team statistics
    home = df[
        ["home_team", "home_score", "away_score"]
    ].copy()

    home.columns = [
        "team",
        "points_for",
        "points_against"
    ]

    # Extract away team statistics
    away = df[
        ["away_team", "away_score", "home_score"]
    ].copy()

    away.columns = [
        "team",
        "points_for",
        "points_against"
    ]

    # Combine home and away statistics
    games = pd.concat(
        [home, away],
        ignore_index=True
    )

    # Calculate wins
    games["win"] = (
        games["points_for"] >
        games["points_against"]
    ).astype(int)

    # Calculate losses
    games["loss"] = (
        games["points_for"] <
        games["points_against"]
    ).astype(int)

    # Calculate ties
    games["tie"] = (
        games["points_for"] ==
        games["points_against"]
    ).astype(int)

    # Calculate point differential
    games["point_diff"] = (
        games["points_for"] -
        games["points_against"]
    )

    # Group statistics by NFL team
    stats = games.groupby("team").agg(
        games_played=("win", "size"),
        wins=("win", "sum"),
        losses=("loss", "sum"),
        ties=("tie", "sum"),
        avg_points_for=("points_for", "mean"),
        avg_points_against=("points_against", "mean"),
        avg_point_diff=("point_diff", "mean")
    )

    # Calculate winning percentage
    stats["win_pct"] = (
        (stats["wins"] + 0.5 * stats["ties"]) /
        stats["games_played"]
    )

    return stats.sort_values(
        "win_pct",
        ascending=False
    )


# =======================================================
# Step 3: Normalize statistics between 0 and 1
# =======================================================

def normalize(series):

    minimum = series.min()
    maximum = series.max()

    # Prevent division by zero
    if maximum == minimum:
        return series * 0 + 0.5

    return (series - minimum) / (maximum - minimum)


# =======================================================
# Step 4: Calculate weighted Power Score
# =======================================================

def calculate_power_score(stats):

    stats = stats.copy()

    # Normalize winning percentage
    stats["win_score"] = normalize(
        stats["win_pct"]
    )

    # Normalize offensive performance
    stats["offense_score"] = normalize(
        stats["avg_points_for"]
    )

    # Normalize defensive performance
    # Fewer points allowed means better defense
    stats["defense_score"] = 1 - normalize(
        stats["avg_points_against"]
    )

    # Normalize point differential
    stats["point_diff_score"] = normalize(
        stats["avg_point_diff"]
    )

    # Calculate weighted Power Score
    stats["power_score"] = 100 * (
        WIN_WEIGHT * stats["win_score"] +
        OFFENSE_WEIGHT * stats["offense_score"] +
        DEFENSE_WEIGHT * stats["defense_score"] +
        POINT_DIFF_WEIGHT * stats["point_diff_score"]
    )

    # Sort teams by Power Score
    stats = stats.sort_values(
        "power_score",
        ascending=False
    )

    # Assign team rankings
    stats.insert(
        0,
        "rank",
        range(1, len(stats) + 1)
    )

    return stats


# =======================================================
# Step 5: Main program
# =======================================================

def main():

    print("=" * 70)
    print("NFL SUPER BOWL PREDICTION ENGINE")
    print("Version: 1.1")
    print(f"Season: {SEASON}")
    print("=" * 70)

    # Load historical data
    df = load_data(CSV_FILE)

    # Calculate basic statistics
    stats = calculate_team_stats(df, SEASON)

    if stats.empty:
        print(f"No completed regular-season games for {SEASON}")
        return

    # Calculate weighted Power Score
    stats = calculate_power_score(stats)

    # Display complete team statistics
    print("\nCOMPLETE TEAM STATISTICS\n")
    print(stats.round(3).to_string())

    # Display simplified power rankings
    ranking_columns = [
        "rank",
        "wins",
        "losses",
        "ties",
        "win_pct",
        "avg_points_for",
        "avg_points_against",
        "avg_point_diff",
        "power_score"
    ]

    print("\nNFL POWER RANKINGS\n")
    print(
        stats[ranking_columns]
        .round(3)
        .to_string()
    )

    # Display top five teams
    print("\nTOP FIVE SUPER BOWL CONTENDERS\n")
    print(
        stats[["rank", "power_score"]]
        .head(5)
        .round(3)
        .to_string()
    )

    # Export results to CSV
    output_file = f"team_stats_{SEASON}_v1.1.csv"

    stats.round(3).to_csv(output_file)

    print(f"\nResults saved to: {output_file}")


# =======================================================
# Program entry point
# =======================================================

if __name__ == "__main__":
    main()
