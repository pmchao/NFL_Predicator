"""
NFL Super Bowl Prediction Engine - Version 1.3

V1.0: Full-season team statistics
V1.1: Normalization and weighted Power Score
V1.2: Recent performance (last N games)
V1.3: Home and away performance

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
    "win_score": 0.20,
    "offense_score": 0.15,
    "defense_score": 0.15,
    "point_diff_score": 0.20,
    "recent_score": 0.20,
    "home_score": 0.05,
    "away_score": 0.05,
}


# =======================================================
# Step 1: Load completed games
# =======================================================

def load_data(filename):
    df = pd.read_csv(filename)

    required = {
        "season", "game_type", "game_id", "gameday", "location",
        "home_team", "away_team", "home_score", "away_score"
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")

    # Ignore games without final score data.
    df = df.dropna(subset=["home_score", "away_score"]).copy()

    df["gameday"] = pd.to_datetime(df["gameday"], errors="raise")

    if df["gameday"].isna().any():
        raise ValueError("Completed games must have a game date.")

    if df["game_id"].isna().any() or df["game_id"].duplicated().any():
        raise ValueError("Completed games must have unique game IDs.")

    return df


# =======================================================
# Step 2: Create one row per team per game
# =======================================================

def prepare_team_games(df, season):
    season_games = df[
        (df["season"] == season) &
        (df["game_type"] == "REG")
    ].copy()

    # NFLverse marks games as Home or Neutral.
    location = season_games["location"].astype("string").str.strip().str.lower()
    if (~location.isin(["home", "neutral"])).any():
        raise ValueError(
            "Regular-season games must have location Home or Neutral."
        )

    home = season_games[
        ["game_id", "gameday", "home_team", "home_score", "away_score"]
    ].copy()

    home.columns = [
        "game_id", "gameday", "team", "points_for", "points_against"
    ]
    home["venue"] = "home"
    home.loc[location == "neutral", "venue"] = "neutral"

    away = season_games[
        ["game_id", "gameday", "away_team", "away_score", "home_score"]
    ].copy()

    away.columns = [
        "game_id", "gameday", "team", "points_for", "points_against"
    ]
    away["venue"] = "away"
    away.loc[location == "neutral", "venue"] = "neutral"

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

    games["point_diff"] = games["points_for"] - games["points_against"]

    return games.sort_values(["gameday", "game_id"])


# =======================================================
# Step 3: Full-season statistics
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
# Step 4: Recent performance (from V1.2)
# =======================================================

def calculate_recent_stats(games, num_games=RECENT_GAMES):
    if num_games < 1:
        raise ValueError("Recent game window must be at least 1.")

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

    stats["recent_win_pct"] = (
        (stats["recent_wins"] + 0.5 * stats["recent_ties"]) /
        stats["recent_games"]
    )

    return stats


# =======================================================
# Step 5: Home and away performance (new in V1.3)
# =======================================================

def calculate_venue_stats(games, venue):
    if venue not in ("home", "away", "neutral"):
        raise ValueError("Venue must be home, away or neutral.")

    selected = games[games["venue"] == venue]

    # Reuse the existing team statistics function instead of
    # duplicating the same calculations for home and away.
    stats = calculate_team_stats(selected)

    stats = stats.rename(columns={
        "games_played": "games",
        "avg_point_diff": "point_diff",
    })

    stats = stats.add_prefix(f"{venue}_")

    # Retain teams that have not played at this venue.
    all_teams = pd.Index(games["team"].unique(), name="team")
    stats = stats.reindex(all_teams)

    count_columns = [
        f"{venue}_games", f"{venue}_wins",
        f"{venue}_losses", f"{venue}_ties",
    ]

    stats[count_columns] = stats[count_columns].fillna(0).astype(int)

    # Rates and average points remain missing for teams with
    # zero games at this venue; no performance was observed.
    return stats


# =======================================================
# Step 6: Normalize statistics to 0-1
# =======================================================

def normalize(series):
    minimum = series.min()
    maximum = series.max()

    if maximum == minimum:
        return series * 0 + 0.5

    return (series - minimum) / (maximum - minimum)


# =======================================================
# Step 7: Calculate weighted Power Score
# =======================================================

def calculate_power_score(stats):
    stats = stats.copy()

    if any(weight < 0 for weight in WEIGHTS.values()):
        raise ValueError("Weights cannot be negative.")

    if abs(sum(WEIGHTS.values()) - 1.0) > 1e-9:
        raise ValueError("Power Score weights must total 1.0.")

    stats["win_score"] = normalize(stats["win_pct"])
    stats["offense_score"] = normalize(stats["avg_points_for"])

    # Lower points allowed means a better defense.
    stats["defense_score"] = 1 - normalize(stats["avg_points_against"])

    stats["point_diff_score"] = normalize(stats["avg_point_diff"])
    stats["recent_score"] = normalize(stats["recent_win_pct"])

    # New V1.3 scoring inputs: home and away winning percentages.
    # A team without venue games receives a neutral score of 0.5.
    stats["home_score"] = normalize(stats["home_win_pct"]).fillna(0.5)
    stats["away_score"] = normalize(stats["away_win_pct"]).fillna(0.5)

    stats["power_score"] = 100 * (
        WEIGHTS["win_score"] * stats["win_score"] +
        WEIGHTS["offense_score"] * stats["offense_score"] +
        WEIGHTS["defense_score"] * stats["defense_score"] +
        WEIGHTS["point_diff_score"] * stats["point_diff_score"] +
        WEIGHTS["recent_score"] * stats["recent_score"] +
        WEIGHTS["home_score"] * stats["home_score"] +
        WEIGHTS["away_score"] * stats["away_score"]
    )

    stats = stats.sort_values(
        "power_score", ascending=False, kind="stable"
    )

    stats.insert(0, "rank", range(1, len(stats) + 1))
    return stats


# =======================================================
# Step 8: Main program
# =======================================================

def main():
    print("=" * 70)
    print("NFL SUPER BOWL PREDICTION ENGINE")
    print("Version: 1.3")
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

    # Calculate all performance categories.
    season_stats = calculate_team_stats(games)
    recent_stats = calculate_recent_stats(games, RECENT_GAMES)
    home_stats = calculate_venue_stats(games, "home")
    away_stats = calculate_venue_stats(games, "away")
    neutral_stats = calculate_venue_stats(games, "neutral")

    # Join all statistics by team.
    stats = (
        season_stats
        .join(recent_stats)
        .join(home_stats)
        .join(away_stats)
        .join(neutral_stats)
    )

    stats = calculate_power_score(stats)

    ranking_columns = [
        "rank", "games_played", "wins", "losses", "ties",
        "win_pct", "avg_points_for", "avg_points_against",
        "avg_point_diff", "recent_win_pct",
        "home_win_pct", "away_win_pct", "power_score",
    ]

    venue_columns = [
        "home_games", "home_wins", "home_losses", "home_ties",
        "home_win_pct", "home_avg_points_for",
        "home_avg_points_against", "home_point_diff",
        "away_games", "away_wins", "away_losses", "away_ties",
        "away_win_pct", "away_avg_points_for",
        "away_avg_points_against", "away_point_diff",
        "neutral_games",
    ]

    print("\nNFL POWER RANKINGS\n")
    print(stats[ranking_columns].round(3).to_string(na_rep="N/A"))

    print("\nHOME AND AWAY PERFORMANCE\n")
    print(stats[venue_columns].round(3).to_string(na_rep="N/A"))

    print("\nTOP FIVE TEAMS BY POWER SCORE\n")
    print(stats[["rank", "power_score"]].head(5).round(3).to_string())

    # Export every statistic, including neutral-site metrics.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = REPORT_DIR / f"team_stats_{SEASON}_v1.3.csv"
    stats.to_csv(output_file, float_format="%.6f")

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
