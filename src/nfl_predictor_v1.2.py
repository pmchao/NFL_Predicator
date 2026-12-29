"""
NFL Super Bowl Prediction Engine - Version 1.2
Calculate team statistics, recent form and weighted power rankings.

Power scores are relative rankings, not championship probabilities.
"""

from pathlib import Path

import pandas as pd


# =======================================================
# Configuration
# =======================================================

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_FILE = BASE_DIR / "data" / "games.csv"
REPORT_DIR = BASE_DIR / "reports"

SEASON = 2026
RECENT_GAMES = 5

WEIGHTS = {
    "win_score": 0.25,
    "offense_score": 0.15,
    "defense_score": 0.15,
    "point_diff_score": 0.25,
    "recent_score": 0.20,
}


# =======================================================
# Step 1: Load completed games
# =======================================================

def load_data(filename):
    df = pd.read_csv(filename)

    required = [
        "season", "game_type", "game_id", "gameday",
        "home_team", "away_team", "home_score", "away_score"
    ]

    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")

    df = df.dropna(
        subset=["home_score", "away_score"]
    ).copy()

    df["gameday"] = pd.to_datetime(df["gameday"], errors="raise")

    if df["gameday"].isna().any():
        raise ValueError("Completed games must have a game date.")

    if df["game_id"].isna().any() or df["game_id"].duplicated().any():
        raise ValueError("Completed games must have unique game IDs.")

    return df


# =======================================================
# Step 2: Convert games into one row per team per game
# =======================================================

def prepare_team_games(df, season):
    season_games = df[
        (df["season"] == season) &
        (df["game_type"] == "REG")
    ].copy()

    home = season_games[
        ["game_id", "gameday", "home_team",
         "home_score", "away_score"]
    ].copy()

    home.columns = [
        "game_id", "gameday", "team",
        "points_for", "points_against"
    ]

    away = season_games[
        ["game_id", "gameday", "away_team",
         "away_score", "home_score"]
    ].copy()

    away.columns = [
        "game_id", "gameday", "team",
        "points_for", "points_against"
    ]

    games = pd.concat([home, away], ignore_index=True)

    games["win"] = (
        games["points_for"] > games["points_against"]
    ).astype(int)

    games["loss"] = (
        games["points_for"] < games["points_against"]
    ).astype(int)

    games["tie"] = (
        games["points_for"] == games["points_against"]
    ).astype(int)

    games["point_diff"] = (
        games["points_for"] - games["points_against"]
    )

    # Sort oldest to newest so tail() selects the latest games.
    return games.sort_values(["gameday", "game_id"])


# =======================================================
# Step 3: Calculate full-season team statistics
# =======================================================

def calculate_team_stats(games):
    stats = games.groupby("team").agg(
        games_played=("win", "size"),
        wins=("win", "sum"),
        losses=("loss", "sum"),
        ties=("tie", "sum"),
        avg_points_for=("points_for", "mean"),
        avg_points_against=("points_against", "mean"),
        avg_point_diff=("point_diff", "mean"),
    )

    stats["win_pct"] = (
        (stats["wins"] + 0.5 * stats["ties"]) /
        stats["games_played"]
    )

    return stats


# =======================================================
# Step 4: Calculate recent performance (new in V1.2)
# =======================================================

def calculate_recent_stats(games, num_games=RECENT_GAMES):
    if num_games < 1:
        raise ValueError("Recent game window must be at least 1.")

    # Sort by date, then select each team's last N completed games.
    recent = (
        games.sort_values(["gameday", "game_id"])
        .groupby("team")
        .tail(num_games)
    )

    stats = recent.groupby("team").agg(
        recent_games=("win", "size"),
        recent_wins=("win", "sum"),
        recent_losses=("loss", "sum"),
        recent_ties=("tie", "sum"),
        recent_avg_points_for=("points_for", "mean"),
        recent_avg_points_against=("points_against", "mean"),
        recent_point_diff=("point_diff", "mean"),
    )

    # Use the actual games played, even when fewer than N exist.
    stats["recent_win_pct"] = (
        (stats["recent_wins"] + 0.5 * stats["recent_ties"]) /
        stats["recent_games"]
    )

    return stats


# =======================================================
# Step 5: Normalize statistics
# =======================================================

def normalize(series):
    minimum = series.min()
    maximum = series.max()

    # If all teams have the same value, assign a neutral score.
    if maximum == minimum:
        return series * 0 + 0.5

    return (series - minimum) / (maximum - minimum)


# =======================================================
# Step 6: Calculate weighted Power Score
# =======================================================

def calculate_power_score(stats):
    stats = stats.copy()

    if any(weight < 0 for weight in WEIGHTS.values()):
        raise ValueError("Weights cannot be negative.")

    if abs(sum(WEIGHTS.values()) - 1.0) > 1e-9:
        raise ValueError("Power Score weights must total 1.0.")

    stats["win_score"] = normalize(stats["win_pct"])

    stats["offense_score"] = normalize(
        stats["avg_points_for"]
    )

    # Lower points allowed means better defense.
    stats["defense_score"] = 1 - normalize(
        stats["avg_points_against"]
    )

    stats["point_diff_score"] = normalize(
        stats["avg_point_diff"]
    )

    # V1.2 uses recent win percentage as the recent-form input.
    # Other recent statistics are included for analysis.
    stats["recent_score"] = normalize(
        stats["recent_win_pct"]
    )

    stats["power_score"] = 100 * (
        WEIGHTS["win_score"] * stats["win_score"] +
        WEIGHTS["offense_score"] * stats["offense_score"] +
        WEIGHTS["defense_score"] * stats["defense_score"] +
        WEIGHTS["point_diff_score"] * stats["point_diff_score"] +
        WEIGHTS["recent_score"] * stats["recent_score"]
    )

    stats = stats.sort_values(
        "power_score", ascending=False, kind="stable"
    )

    stats.insert(0, "rank", range(1, len(stats) + 1))

    return stats


# =======================================================
# Step 7: Main program
# =======================================================

def main():
    print("=" * 70)
    print("NFL SUPER BOWL PREDICTION ENGINE")
    print("Version: 1.2")
    print(f"Season: {SEASON}")
    print(f"Recent performance window: {RECENT_GAMES} games")
    print("=" * 70)

    df = load_data(CSV_FILE)
    games = prepare_team_games(df, SEASON)

    if games.empty:
        print(f"No completed regular-season games for {SEASON}.")
        return

    print(f"Latest game date: {games['gameday'].max().date()}")
    print(f"Completed regular-season games: {len(games) // 2}")

    # Full-season and recent statistics share the team index.
    season_stats = calculate_team_stats(games)
    recent_stats = calculate_recent_stats(games, RECENT_GAMES)

    stats = season_stats.join(recent_stats)
    stats = calculate_power_score(stats)

    columns = [
        "rank", "games_played", "wins", "losses", "ties", "win_pct",
        "avg_points_for", "avg_points_against", "avg_point_diff",
        "recent_games", "recent_wins", "recent_losses", "recent_ties",
        "recent_win_pct", "recent_avg_points_for",
        "recent_avg_points_against", "recent_point_diff",
        "power_score",
    ]

    print("\nNFL POWER RANKINGS\n")
    print(stats[columns].round(3).to_string())

    print("\nTOP FIVE TEAMS BY POWER SCORE\n")
    print(stats[["rank", "power_score"]].head(5).round(3).to_string())

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = REPORT_DIR / f"team_stats_{SEASON}_v1.2.csv"

    stats.to_csv(output_file, float_format="%.6f")

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
