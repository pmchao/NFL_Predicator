
import pandas as pd


def load_data(filename):

    df = pd.read_csv(filename)

    # Keep only completed games
    df = df.dropna(
        subset=["home_score", "away_score"]
    )

    return df


def calculate_team_stats(df, season):

    df = df[
        (df["season"] == season) &
        (df["game_type"] == "REG")
    ]

    # Home team statistics
    home = df[
        ["home_team", "home_score", "away_score"]
    ].copy()

    home.columns = [
        "team", "points_for", "points_against"
    ]

    # Away team statistics
    away = df[
        ["away_team", "away_score", "home_score"]
    ].copy()

    away.columns = [
        "team", "points_for", "points_against"
    ]

    # Combine home and away games
    games = pd.concat([home, away])

    games["win"] = (
        games["points_for"] >
        games["points_against"]
    ).astype(int)

    games["loss"] = (
        games["points_for"] <
        games["points_against"]
    ).astype(int)

    games["tie"] = (
        games["points_for"] ==
        games["points_against"]
    ).astype(int)

    games["point_diff"] = (
        games["points_for"] -
        games["points_against"]
    )

    # Aggregate statistics by team
    stats = games.groupby("team").agg(
        games_played=("win", "size"),
        wins=("win", "sum"),
        losses=("loss", "sum"),
        ties=("tie", "sum"),
        avg_points_for=("points_for", "mean"),
        avg_points_against=("points_against", "mean"),
        avg_point_diff=("point_diff", "mean")
    )

    stats["win_pct"] = (
        (stats["wins"] + 0.5 * stats["ties"]) /
        stats["games_played"]
    )

    return stats.sort_values(
        "win_pct", ascending=False
    )

def main():

    filename = "../data/games.csv"

    df = load_data(filename)

    stats = calculate_team_stats(df, 2026)

    print(stats.round(3).to_string())

    stats.to_csv("team_stats_2026.csv")


if __name__ == "__main__":
    main()
