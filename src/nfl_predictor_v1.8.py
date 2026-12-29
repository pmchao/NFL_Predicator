"""
NFL Super Bowl Prediction Engine - Version 1.8

V1.0: Full-season team statistics
V1.1: Normalization and weighted Power Score
V1.2: Recent performance (last N games)
V1.3: Home and away performance
V1.4: Strength of schedule (opponent-adjusted winning percentage)
V1.5: Game-by-game Elo ratings and Elo history
V1.6: Walk-forward historical backtesting against baseline models
V1.7: Logistic regression with a chronological holdout season
V1.8: Monte Carlo regular season and playoff simulation

Power scores are relative rankings, not championship probabilities.
"""

import argparse
import json
import math
from pathlib import Path
import pandas as pd
import numpy as np


# =======================================================
# Configuration
# =======================================================

# Project layout: src/nfl_predictor_v1.8.py, data/games.csv, reports/.
# Resolve the project directory automatically for every developer.
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_FILE = BASE_DIR / "data" / "games.csv"
REPORT_DIR = BASE_DIR / "reports"

SEASON = 2026
RECENT_GAMES = 5

# Backtesting defaults. Skip early games until both teams have played
# at least this many earlier games in the same regular season.
BACKTEST_MIN_GAMES = 3
BACKTEST_NUM_SEASONS = 3

# Machine learning hyperparameters: fixed before examining the holdout.
ML_REGULARIZATION_C = 1.0
ML_MAX_ITERATIONS = 1000

# Experimental Elo settings: start each team equally at the beginning
# of the selected season. Tune these values using historical backtesting.
ELO_INITIAL_RATING = 1500.0
ELO_K_FACTOR = 20.0
ELO_HOME_ADVANTAGE = 55.0

WEIGHTS = {
    "win_score": 0.10,
    "offense_score": 0.15,
    "defense_score": 0.15,
    "point_diff_score": 0.10,
    "recent_score": 0.15,
    "home_score": 0.05,
    "away_score": 0.05,
    "sos_score": 0.10,
    "elo_score": 0.15,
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

    if (
        season_games[["home_team", "away_team"]].isna().any().any()
        or (season_games["home_team"] == season_games["away_team"]).any()
    ):
        raise ValueError("Completed games must have two distinct team names.")

    # V1.4 retains each team's opponent for strength-of-schedule analysis.
    home = season_games[
        ["game_id", "gameday", "home_team", "away_team",
         "home_score", "away_score"]
    ].copy()

    home.columns = [
        "game_id", "gameday", "team", "opponent", "points_for", "points_against"
    ]
    home["venue"] = "home"
    home["is_home_team"] = True
    home.loc[location == "neutral", "venue"] = "neutral"

    away = season_games[
        ["game_id", "gameday", "away_team", "home_team",
         "away_score", "home_score"]
    ].copy()

    away.columns = [
        "game_id", "gameday", "team", "opponent", "points_for", "points_against"
    ]
    away["venue"] = "away"
    away["is_home_team"] = False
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
# Step 6: Strength of schedule (new in V1.4)
# =======================================================

def calculate_strength_of_schedule(games):
    """Average opponent win percentage across completed games.

    Exclude all games against the team being evaluated from each opponent's
    record. Count repeated opponents once per matchup, and ties as half a win.
    Opponents with no other completed games are excluded from the average.
    This is a retrospective schedule metric, not an official NFL tiebreaker
    or a forecast of the remaining schedule.
    """
    results = []

    for team, team_games in games.groupby("team"):
        opponent_counts = team_games["opponent"].value_counts()
        weighted_win_pct = 0.0
        games_with_data = 0

        for opponent, matchup_count in opponent_counts.items():
            opponent_games = games[
                (games["team"] == opponent) &
                (games["opponent"] != team)
            ]

            if opponent_games.empty:
                continue

            # Calculate the opponent's record without games against this team.
            opponent_win_pct = (
                opponent_games["win"].sum() +
                0.5 * opponent_games["tie"].sum()
            ) / len(opponent_games)

            weighted_win_pct += opponent_win_pct * matchup_count
            games_with_data += matchup_count

        # No observed opponent strength: leave the raw metric missing.
        # The Power Score assigns a neutral normalized value in that case.
        sos_win_pct = (
            weighted_win_pct / games_with_data
            if games_with_data else float("nan")
        )

        results.append({
            "team": team,
            "sos_win_pct": sos_win_pct,
            "sos_games_with_data": games_with_data,
            "sos_coverage": games_with_data / len(team_games),
        })

    return pd.DataFrame(
        results,
        columns=["team", "sos_win_pct", "sos_games_with_data", "sos_coverage"],
    ).set_index("team")


# =======================================================
# Step 7: Elo rating system (new in V1.5)
# =======================================================

def expected_elo_score(rating, opponent_rating):
    """Expected score (a win = 1, tie = 0.5, loss = 0) from Elo ratings."""
    return 1.0 / (1.0 + 10.0 ** ((opponent_rating - rating) / 400.0))


def calculate_elo_ratings(
    games,
    initial_rating=ELO_INITIAL_RATING,
    k_factor=ELO_K_FACTOR,
    home_advantage=ELO_HOME_ADVANTAGE,
):
    """Process completed games oldest to newest, updating both teams.

    Only completed regular-season games from the selected season are used.
    All teams start with the same rating; prior seasons are not carried over.
    Home advantage affects the expected result, not the stored team rating.
    Neutral-site games have zero home advantage. Ties count as half a win.
    Ratings use all earlier results, never later results, for each update.
    No margin-of-victory adjustment is applied in this version.
    """
    if not (
        math.isfinite(initial_rating)
        and math.isfinite(k_factor)
        and k_factor > 0
        and math.isfinite(home_advantage)
        and home_advantage >= 0
    ):
        raise ValueError("Invalid Elo settings.")

    teams = sorted(games["team"].unique())
    ratings = {team: float(initial_rating) for team in teams}
    games_played = dict.fromkeys(teams, 0)
    history = []

    # The prepared data contains two rows per game. Use only the
    # designated home-team row (also for neutral-site games).
    home_games = games.loc[games["is_home_team"]].sort_values(
        ["gameday", "game_id"], kind="stable"
    )

    for game in home_games.itertuples(index=False):
        home_team = game.team
        away_team = game.opponent
        home_before = ratings[home_team]
        away_before = ratings[away_team]

        advantage = home_advantage if game.venue == "home" else 0.0

        # Expected score before this game is played, based only on
        # earlier completed games.
        expected_home = expected_elo_score(
            home_before + advantage, away_before
        )

        actual_home = game.win + 0.5 * game.tie

        # Elo is a zero-sum update: the same points that one team gains
        # are lost by the other team.
        change = k_factor * (actual_home - expected_home)
        ratings[home_team] = home_before + change
        ratings[away_team] = away_before - change
        games_played[home_team] += 1
        games_played[away_team] += 1

        history.append({
            "game_id": game.game_id,
            "gameday": game.gameday,
            "venue": game.venue,
            "home_team": home_team,
            "away_team": away_team,
            "home_points": game.points_for,
            "away_points": game.points_against,
            "home_advantage": advantage,
            "home_elo_before": home_before,
            "away_elo_before": away_before,
            "home_expected_score": expected_home,
            "home_result": actual_home,
            "home_elo_change": change,
            "away_elo_change": -change,
            "home_elo_after": ratings[home_team],
            "away_elo_after": ratings[away_team],
        })

    elo_stats = pd.DataFrame(
        [{"team": team,
          "elo_rating": ratings[team],
          "elo_games": games_played[team],
          "elo_change": ratings[team] - initial_rating}
         for team in teams],
        columns=["team", "elo_rating", "elo_games", "elo_change"],
    ).set_index("team")

    elo_history = pd.DataFrame(history, columns=[
        "game_id", "gameday", "venue", "home_team", "away_team",
        "home_points", "away_points", "home_advantage",
        "home_elo_before", "away_elo_before", "home_expected_score",
        "home_result", "home_elo_change", "away_elo_change",
        "home_elo_after", "away_elo_after",
    ])

    return elo_stats, elo_history


# =======================================================
# Step 8: Normalize statistics to 0-1
# =======================================================

def normalize(series):
    minimum = series.min()
    maximum = series.max()

    if maximum == minimum:
        return series * 0 + 0.5

    return (series - minimum) / (maximum - minimum)


# =======================================================
# Step 9: Calculate weighted Power Score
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

    # Stronger opponents give a higher SOS score.
    stats["sos_score"] = normalize(stats["sos_win_pct"]).fillna(0.5)

    # A higher Elo rating means stronger estimated team performance.
    stats["elo_score"] = normalize(stats["elo_rating"])

    stats["power_score"] = 100 * (
        WEIGHTS["win_score"] * stats["win_score"] +
        WEIGHTS["offense_score"] * stats["offense_score"] +
        WEIGHTS["defense_score"] * stats["defense_score"] +
        WEIGHTS["point_diff_score"] * stats["point_diff_score"] +
        WEIGHTS["recent_score"] * stats["recent_score"] +
        WEIGHTS["home_score"] * stats["home_score"] +
        WEIGHTS["away_score"] * stats["away_score"] +
        WEIGHTS["sos_score"] * stats["sos_score"] +
        WEIGHTS["elo_score"] * stats["elo_score"]
    )

    stats = stats.sort_values(
        "power_score", ascending=False, kind="stable"
    )

    stats.insert(0, "rank", range(1, len(stats) + 1))
    return stats


# =======================================================
# Step 10: Build a full Power Score snapshot
# =======================================================

def calculate_all_stats(games):
    """Reuse the complete V1.5 calculation for current and past snapshots."""
    season_stats = calculate_team_stats(games)
    recent_stats = calculate_recent_stats(games, RECENT_GAMES)
    home_stats = calculate_venue_stats(games, "home")
    away_stats = calculate_venue_stats(games, "away")
    neutral_stats = calculate_venue_stats(games, "neutral")
    sos_stats = calculate_strength_of_schedule(games)
    elo_stats, elo_history = calculate_elo_ratings(games)

    stats = (
        season_stats
        .join(recent_stats)
        .join(home_stats)
        .join(away_stats)
        .join(neutral_stats)
        .join(sos_stats)
        .join(elo_stats)
    )

    return calculate_power_score(stats), elo_history


# =======================================================
# Step 11: Walk-forward historical backtesting (new in V1.6)
# =======================================================

BACKTEST_MODELS = ("power_score", "elo", "win_pct", "home_baseline")

# Each matchup feature is the designated home team's normalized score
# minus the opponent's normalized score, measured strictly before kickoff.
# The tenth feature indicates a true home venue (not a neutral venue).
ML_FEATURES = tuple(f"{factor}_diff" for factor in WEIGHTS) + ("home_venue",)


def make_matchup_features(home_stats, away_stats, venue):
    """Construct the ten pregame features used by logistic regression."""
    if venue not in ("home", "neutral"):
        raise ValueError("Matchup venue must be home or neutral.")
    features = {
        f"{factor}_diff": float(home_stats[factor] - away_stats[factor])
        for factor in WEIGHTS
    }
    features["home_venue"] = float(venue == "home")
    return features

BACKTEST_COLUMNS = [
    "season", "game_id", "gameday", "venue", "home_team", "away_team",
    "home_points", "away_points", "actual_result", "actual_winner",
    "home_games_before", "away_games_before", "eligible", "skip_reason",
    "home_power_score", "away_power_score", "home_win_pct", "away_win_pct",
    "home_elo_before", "away_elo_before", "home_elo_expected_score",
] + list(ML_FEATURES)
for model in BACKTEST_MODELS:
    BACKTEST_COLUMNS += [
        f"{model}_pick", f"{model}_predicted_team", f"{model}_credit"
    ]

SUMMARY_COLUMNS = [
    "season", "model", "completed_games", "skipped_warmup_games",
    "eligible_games", "eligible_ties", "evaluated_non_ties",
    "correct_picks", "incorrect_picks", "no_picks",
    "credited_correct", "accuracy_pct",
]


def choose_winner(home_value, away_value):
    """Return the stronger side, or no_pick when the two values are equal."""
    if math.isclose(home_value, away_value, rel_tol=0.0, abs_tol=1e-9):
        return "no_pick"
    return "home" if home_value > away_value else "away"


def prediction_credit(pick, actual_result):
    """Winner accuracy: 1 correct, 0 wrong, 0.5 no-pick (coin-flip credit).

    Actual tied games have no winner and are excluded from winner accuracy.
    """
    if actual_result == "tie":
        return float("nan")
    if pick == "no_pick":
        return 0.5
    return float(pick == actual_result)


def walk_forward_backtest(df, season, min_games=BACKTEST_MIN_GAMES):
    """Replay completed regular-season games without look-ahead leakage.

    For each game date, create one snapshot using only completed games
    strictly before that date. Same-day games cannot affect each other's
    predictions. Ratings reset at the start of each season.

    A game becomes eligible only after BOTH teams have at least min_games
    prior games. Evaluate all four methods on exactly the same eligible
    non-tied games; retain skipped and tied games in the detail report.
    """
    if min_games < 1:
        raise ValueError("Minimum prior games must be at least 1.")

    games = prepare_team_games(df, season)
    if games.empty:
        return pd.DataFrame(columns=BACKTEST_COLUMNS)

    dates = games["gameday"].dt.normalize()
    home_rows = games.loc[games["is_home_team"]].sort_values(
        ["gameday", "game_id"], kind="stable"
    )
    results = []

    # Group by date instead of individual games. This also avoids using
    # results from a game on the same date when kickoff times are unknown.
    for day, today in home_rows.groupby(
        home_rows["gameday"].dt.normalize(), sort=True
    ):
        prior = games.loc[dates < day]
        prior_counts = prior.groupby("team").size().to_dict()

        eligible_today = any(
            prior_counts.get(game.team, 0) >= min_games
            and prior_counts.get(game.opponent, 0) >= min_games
            for game in today.itertuples(index=False)
        )

        # Calculate the entire existing model only once for this date.
        snapshot = None
        if eligible_today:
            snapshot, _ = calculate_all_stats(prior)

        for game in today.itertuples(index=False):
            home = game.team
            away = game.opponent
            home_count = prior_counts.get(home, 0)
            away_count = prior_counts.get(away, 0)
            eligible = home_count >= min_games and away_count >= min_games

            actual_result = "home" if game.win else (
                "away" if game.loss else "tie"
            )
            actual_winner = (
                home if actual_result == "home" else
                away if actual_result == "away" else "TIE"
            )

            record = {
                "season": season,
                "game_id": game.game_id,
                "gameday": game.gameday,
                "venue": game.venue,
                "home_team": home,
                "away_team": away,
                "home_points": game.points_for,
                "away_points": game.points_against,
                "actual_result": actual_result,
                "actual_winner": actual_winner,
                "home_games_before": home_count,
                "away_games_before": away_count,
                "eligible": eligible,
                "skip_reason": "" if eligible else "insufficient_prior_games",
            }

            if eligible:
                home_stats = snapshot.loc[home]
                away_stats = snapshot.loc[away]
                home_elo = home_stats["elo_rating"]
                away_elo = away_stats["elo_rating"]
                advantage = ELO_HOME_ADVANTAGE if game.venue == "home" else 0.0
                elo_expected = expected_elo_score(home_elo + advantage, away_elo)

                record.update({
                    "home_power_score": home_stats["power_score"],
                    "away_power_score": away_stats["power_score"],
                    "home_win_pct": home_stats["win_pct"],
                    "away_win_pct": away_stats["win_pct"],
                    "home_elo_before": home_elo,
                    "away_elo_before": away_elo,
                    "home_elo_expected_score": elo_expected,
                })

                # Export only information available before the game;
                # actual results are labels, never part of these features.
                record.update(make_matchup_features(home_stats, away_stats, game.venue))

                # The existing combined Power Score is a relative ranking,
                # not a calibrated probability. Pick its higher-rated team.
                picks = {
                    "power_score": choose_winner(
                        home_stats["power_score"], away_stats["power_score"]
                    ),
                    "elo": choose_winner(elo_expected, 1.0 - elo_expected),
                    "win_pct": choose_winner(
                        home_stats["win_pct"], away_stats["win_pct"]
                    ),
                    # True home venue: always pick the home team.
                    # Neutral venue: no pick; use 50/50 credit.
                    "home_baseline": "home" if game.venue == "home" else "no_pick",
                }

                for model, pick in picks.items():
                    record[f"{model}_pick"] = pick
                    record[f"{model}_predicted_team"] = (
                        home if pick == "home" else
                        away if pick == "away" else "NO_PICK"
                    )
                    record[f"{model}_credit"] = prediction_credit(pick, actual_result)

            results.append(record)

    return pd.DataFrame(results, columns=BACKTEST_COLUMNS)


def summarize_backtests(predictions):
    """Summarize accuracy by season and across all seasons.

    Accuracy uses the same eligible non-tied games for every model and
    gives half credit to no-pick cases rather than hiding them.
    """
    if predictions.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    groups = [
        (str(season), group) for season, group in predictions.groupby("season")
    ]
    groups.append(("ALL", predictions))
    rows = []

    for season_label, group in groups:
        eligible = group.loc[group["eligible"]]
        evaluated = eligible.loc[eligible["actual_result"] != "tie"]

        for model in BACKTEST_MODELS:
            credit = evaluated[f"{model}_credit"]
            picks = evaluated[f"{model}_pick"]
            if credit.isna().any():
                raise ValueError("Eligible non-tied games must have prediction credit.")

            total_credit = float(credit.sum())
            rows.append({
                "season": season_label,
                "model": model,
                "completed_games": len(group),
                "skipped_warmup_games": len(group) - len(eligible),
                "eligible_games": len(eligible),
                "eligible_ties": len(eligible) - len(evaluated),
                "evaluated_non_ties": len(evaluated),
                "correct_picks": int((credit == 1.0).sum()),
                "incorrect_picks": int((credit == 0.0).sum()),
                "no_picks": int((picks == "no_pick").sum()),
                "credited_correct": total_credit,
                "accuracy_pct": (
                    100.0 * total_credit / len(evaluated)
                    if len(evaluated) else float("nan")
                ),
            })

    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def run_backtests(df, seasons, min_games, report_dir):
    """Run each selected season, export predictions and summary."""
    frames = []

    for season in sorted(set(seasons)):
        print(f"Backtesting season {season}...", flush=True)
        predictions = walk_forward_backtest(df, season, min_games)

        if predictions.empty:
            print(f"No completed regular-season games for {season}. Skipping.")
            continue

        frames.append(predictions)

    if not frames:
        print("No completed regular-season games in the requested backtest seasons.")
        return pd.DataFrame(columns=BACKTEST_COLUMNS)

    predictions = pd.concat(frames, ignore_index=True)
    summary = summarize_backtests(predictions)

    print("\nHISTORICAL BACKTEST — WINNER ACCURACY (%)\n")
    columns = [
        "season", "model", "completed_games", "skipped_warmup_games",
        "eligible_ties", "evaluated_non_ties", "correct_picks", "no_picks",
        "accuracy_pct",
    ]
    print(summary[columns].round(2).to_string(index=False, na_rep="N/A"))
    print("Actual ties are excluded; no-pick results receive half credit.")
    print("All models use the same eligible games. Higher accuracy is better.")
    print("These results evaluate game-winner selection, not Super Bowl probabilities.")

    report_dir.mkdir(parents=True, exist_ok=True)
    prediction_file = report_dir / "backtest_predictions_v1.8.csv"
    summary_file = report_dir / "backtest_summary_v1.8.csv"
    predictions.to_csv(prediction_file, index=False, float_format="%.6f")
    summary.to_csv(summary_file, index=False, float_format="%.6f")

    print(f"\nBacktest predictions saved to: {prediction_file}")
    print(f"Backtest summary saved to: {summary_file}")
    return predictions


# =======================================================
# Step 12: Machine learning — logistic regression (new in V1.7)
# =======================================================

def split_ml_data(predictions, test_season):
    """Train on earlier seasons; reserve the full chosen season for testing.

    No same-season random split. Ties and warm-up games are excluded from
    the binary target, so the output estimates home win probability
    conditional on a decisive outcome (home win or away win).
    """
    eligible = predictions.loc[
        predictions["eligible"].eq(True)
        & predictions["actual_result"].isin(["home", "away"])
    ].copy()
    eligible = eligible.sort_values(
        ["season", "gameday", "game_id"], kind="stable"
    )
    train = eligible.loc[eligible["season"] < test_season].copy()
    test = eligible.loc[eligible["season"] == test_season].copy()
    return train, test


def fit_logistic_model(train):
    """Fit scaling and logistic regression using training games ONLY."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    feature_names = list(ML_FEATURES)
    X_train = train[feature_names]
    y_train = train["actual_result"].eq("home").astype(int)

    if len(train) < 2 or y_train.nunique() < 2:
        raise ValueError("Training requires at least one home win and one away win.")
    if not all(math.isfinite(float(v)) for v in X_train.to_numpy().ravel()):
        raise ValueError("Training features must be finite.")

    model = Pipeline([
        ("scale", StandardScaler()),
        ("logistic", LogisticRegression(
            C=ML_REGULARIZATION_C,
            max_iter=ML_MAX_ITERATIONS,
            solver="lbfgs",
        )),
    ])
    model.fit(X_train, y_train)
    return model


def export_logistic_parameters(model, training_seasons, test_season,
                               training_games, min_games):
    """Convert the pipeline into JSON-safe raw-feature model parameters.

    Learned coefficients act on the *normalized score differences*.
    They are not new Power Score percentages and need not sum to 100.
    """
    scale = model.named_steps["scale"]
    logistic = model.named_steps["logistic"]

    # Standardized model: z = intercept + sum(beta * ((x - mean) / scale)).
    # Equivalent raw-feature model: z = raw_intercept + sum(raw_beta * x).
    standardized = logistic.coef_[0]
    raw = standardized / scale.scale_
    raw_intercept = float(logistic.intercept_[0] - (raw * scale.mean_).sum())

    return {
        "version": "1.8",
        "model": "logistic_regression",
        "target": "home_win_given_decisive_game",
        "feature_names": list(ML_FEATURES),
        "coefficients": {name: float(value) for name, value in zip(ML_FEATURES, raw)},
        "intercept": raw_intercept,
        "standardized_coefficients": {
            name: float(value) for name, value in zip(ML_FEATURES, standardized)
        },
        "standardized_intercept": float(logistic.intercept_[0]),
        "training_feature_means": {
            name: float(value) for name, value in zip(ML_FEATURES, scale.mean_)
        },
        "training_feature_scales": {
            name: float(value) for name, value in zip(ML_FEATURES, scale.scale_)
        },
        "training_seasons": [int(season) for season in training_seasons],
        "holdout_season": int(test_season),
        "training_games": int(training_games),
        "minimum_prior_games": int(min_games),
        "regularization_C": ML_REGULARIZATION_C,
        "recent_games": RECENT_GAMES,
        "elo_initial_rating": ELO_INITIAL_RATING,
        "elo_k_factor": ELO_K_FACTOR,
        "elo_home_advantage": ELO_HOME_ADVANTAGE,
    }


def probability_from_parameters(parameters, features):
    """Calculate a probability from the saved JSON; no sklearn needed.

    This helper will also support the V1.8 playoff simulation. It returns
    a binary/decisive-game probability, not a Super Bowl probability.
    """
    z = parameters["intercept"] + sum(
        parameters["coefficients"][name] * float(features[name])
        for name in parameters["feature_names"]
    )
    # Numerically stable sigmoid for both positive and negative logits.
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def evaluate_machine_learning(predictions, test_season,
                              min_games=BACKTEST_MIN_GAMES):
    """Return a frozen training-only model and holdout evaluation.

    All five methods are compared on exactly the same decisive games
    from the unseen season. No model fitting or tuning uses that season.
    """
    from sklearn.metrics import brier_score_loss, log_loss

    train, test = split_ml_data(predictions, test_season)
    if train.empty:
        print(f"ML skipped: no eligible training games before {test_season}.")
        return None
    if test.empty:
        print(f"ML skipped: no eligible non-tied games in {test_season}.")
        return None
    if train["actual_result"].nunique() < 2:
        print("ML skipped: training needs both home wins and away wins.")
        return None

    training_seasons = sorted(train["season"].unique())
    assert max(training_seasons) < test_season
    model = fit_logistic_model(train)

    X_test = test[list(ML_FEATURES)]
    if not all(math.isfinite(float(v)) for v in X_test.to_numpy().ravel()):
        raise ValueError("Holdout features must be finite.")
    y_test = test["actual_result"].eq("home").astype(int)
    positive_class = list(model.classes_).index(1)
    probabilities = model.predict_proba(X_test)[:, positive_class]

    test["ml_home_win_probability"] = probabilities
    test["ml_away_win_probability"] = 1.0 - probabilities
    test["ml_pick"] = [
        choose_winner(p, 1.0 - p) for p in probabilities
    ]
    test["ml_predicted_team"] = [
        home if pick == "home" else away if pick == "away" else "NO_PICK"
        for home, away, pick in zip(test.home_team, test.away_team, test.ml_pick)
    ]
    test["ml_credit"] = [
        prediction_credit(pick, actual)
        for pick, actual in zip(test.ml_pick, test.actual_result)
    ]

    # Baselines use precisely the original V1.6 credit policy:
    # correct=1, wrong=0, and no-pick=0.5.
    rows = []
    for method in ("ml",) + BACKTEST_MODELS:
        credit = test[f"{method}_credit"]
        if credit.isna().any():
            raise ValueError("Holdout predictions must all have evaluation credit.")
        rows.append({
            "model": "logistic_regression" if method == "ml" else method,
            "training_seasons": ",".join(map(str, training_seasons)) if method == "ml" else "",
            "training_games": len(train) if method == "ml" else 0,
            "test_season": test_season,
            "evaluated_games": len(test),
            "correct_picks": int((credit == 1.0).sum()),
            "incorrect_picks": int((credit == 0.0).sum()),
            "no_picks": int((credit == 0.5).sum()),
            "accuracy_pct": float(100.0 * credit.mean()),
            "brier_score": float(brier_score_loss(y_test, probabilities)) if method == "ml" else float("nan"),
            "log_loss": float(log_loss(y_test, probabilities, labels=[0, 1])) if method == "ml" else float("nan"),
        })

    params = export_logistic_parameters(
        model, training_seasons, test_season, len(train), min_games
    )

    # Confirm that the saved numeric parameters reproduce the trained model.
    restored = [
        probability_from_parameters(params, features)
        for features in X_test.to_dict(orient="records")
    ]
    if any(abs(a - b) > 1e-10 for a, b in zip(restored, probabilities)):
        raise ValueError("Exported model parameters do not reproduce sklearn probabilities.")

    summary = pd.DataFrame(rows)
    return test, summary, params


def run_machine_learning(predictions, test_season, min_games, report_dir):
    result = evaluate_machine_learning(predictions, test_season, min_games)
    if result is None:
        return

    test, summary, parameters = result
    print("\nMACHINE LEARNING — CHRONOLOGICAL HOLDOUT\n")
    print(f"Training seasons: {parameters['training_seasons']}")
    print(f"Training games: {parameters['training_games']}")
    print(f"Unseen test season: {test_season}")
    print(f"Evaluated non-tied games: {len(test)}")
    print(summary[[
        "model", "evaluated_games", "correct_picks",
        "no_picks", "accuracy_pct", "brier_score", "log_loss",
    ]].round(4).to_string(index=False, na_rep="N/A"))
    print("Accuracy comparisons use the same holdout games and half-credit no-picks.")
    print("Brier score and log loss evaluate logistic probabilities; lower is better.")
    print("Probabilities are conditional on a decisive game and are not title odds.")

    # Report learned signed coefficients, not percentage weights.
    coefficients = pd.DataFrame([
        {"feature": name,
         "standardized_coefficient": parameters["standardized_coefficients"][name],
         "raw_feature_coefficient": parameters["coefficients"][name]}
        for name in ML_FEATURES
    ])
    print("\nLEARNED LOGISTIC REGRESSION COEFFICIENTS\n")
    print(coefficients.round(4).to_string(index=False))
    print(f"Raw-feature intercept: {parameters['intercept']:.4f}")

    report_dir.mkdir(parents=True, exist_ok=True)
    prediction_file = report_dir / "ml_holdout_predictions_v1.8.csv"
    summary_file = report_dir / "ml_holdout_summary_v1.8.csv"
    coefficient_file = report_dir / "ml_coefficients_v1.8.csv"
    model_file = report_dir / "ml_model_v1.8.json"

    test.to_csv(prediction_file, index=False, float_format="%.6f")
    summary.to_csv(summary_file, index=False, float_format="%.6f")
    coefficients.to_csv(coefficient_file, index=False, float_format="%.6f")
    model_file.write_text(
        json.dumps(parameters, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    for path in (prediction_file, summary_file, coefficient_file, model_file):
        print(f"Saved: {path}")


# =======================================================
# Step 13: Monte Carlo season and playoff simulation (V1.8)
# =======================================================

# Modern divisions (2020+). The NFLverse code LA denotes the Rams.
NFL_DIVISIONS = {
    "AFC East": ("BUF", "MIA", "NE", "NYJ"),
    "AFC North": ("BAL", "CIN", "CLE", "PIT"),
    "AFC South": ("HOU", "IND", "JAX", "TEN"),
    "AFC West": ("DEN", "KC", "LAC", "LV"),
    "NFC East": ("DAL", "NYG", "PHI", "WAS"),
    "NFC North": ("CHI", "DET", "GB", "MIN"),
    "NFC South": ("ATL", "CAR", "NO", "TB"),
    "NFC West": ("ARI", "LA", "SEA", "SF"),
}
TEAM_ALIASES = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS"}
CANONICAL_DIVISION = {
    team: division for division, members in NFL_DIVISIONS.items()
    for team in members
}
SIMULATION_MODELS = ("power_score", "win_pct", "elo", "logistic")
SIMULATIONS_DEFAULT = 10_000
SIMULATION_SEED_DEFAULT = 42
REGULAR_TIE_PROBABILITY_DEFAULT = 0.005


def canonical_team(team):
    value = str(team).strip().upper()
    return TEAM_ALIASES.get(value, value)


def team_structure(teams):
    """Map the exact CSV team codes to modern NFL conference/division."""
    teams = list(teams)
    canonical = [canonical_team(t) for t in teams]
    if len(canonical) != 32 or set(canonical) != set(CANONICAL_DIVISION):
        raise ValueError(
            "Simulation requires statistics for all 32 modern NFL teams; "
            "check the team codes and season."
        )
    divisions = [CANONICAL_DIVISION[t] for t in canonical]
    conferences = [d.split()[0] for d in divisions]
    return teams, divisions, conferences


def load_simulation_schedule(filename, season, teams):
    """Read all regular-season games, including unplayed scheduled games."""
    if season < 2020:
        raise ValueError("The 14-team playoff format is supported for seasons 2020+.")

    raw = pd.read_csv(filename)
    schedule = raw.loc[
        (raw["season"] == season) & (raw["game_type"] == "REG"),
        ["game_id", "gameday", "home_team", "away_team",
         "home_score", "away_score", "location"],
    ].copy()

    if schedule.empty:
        raise ValueError("The selected season has no regular-season schedule.")
    if schedule["game_id"].isna().any() or schedule["game_id"].duplicated().any():
        raise ValueError("Regular-season schedule game IDs must be unique and nonempty.")

    schedule["gameday"] = pd.to_datetime(schedule["gameday"], errors="raise")
    if schedule["gameday"].isna().any():
        raise ValueError("All scheduled games must have dates.")
    schedule["location"] = schedule["location"].astype("string").str.strip().str.lower()
    if (~schedule["location"].isin(["home", "neutral"])).any():
        raise ValueError("Schedule venues must be Home or Neutral.")

    if (schedule["home_score"].isna() != schedule["away_score"].isna()).any():
        raise ValueError("A scheduled game has only one recorded score.")
    if not (set(schedule.home_team) | set(schedule.away_team)) == set(teams):
        raise ValueError("Schedule teams must match all 32 ranked teams.")
    if (schedule.home_team == schedule.away_team).any():
        raise ValueError("A team cannot play itself.")
    counts = pd.concat([schedule.home_team, schedule.away_team]).value_counts()
    expected = 16 if season == 2020 else 17
    if not counts.eq(expected).all() or len(counts) != 32:
        raise ValueError(
            f"Automatic seeding needs every team's full {expected}-game schedule, "
            "including unplayed games. Supply the full CSV or explicit playoff seeds."
        )

    schedule["completed"] = schedule.home_score.notna() & schedule.away_score.notna()
    schedule = schedule.sort_values(["gameday", "game_id"], kind="stable")
    return schedule.reset_index(drop=True)


def simulation_features(home_stats, away_stats, venue, method):
    """Create the feature vector for a specific future matchup."""
    if method == "logistic":
        return make_matchup_features(home_stats, away_stats, venue)
    if method == "power_score":
        difference = (home_stats["power_score"] - away_stats["power_score"]) / 100.0
    elif method == "win_pct":
        difference = home_stats["win_pct"] - away_stats["win_pct"]
    else:
        raise ValueError(f"No logistic features for {method}.")
    return {"strength_diff": float(difference), "home_venue": float(venue == "home")}


def historical_simulation_features(row, method):
    if method == "logistic":
        return {name: float(row[name]) for name in ML_FEATURES}
    if method == "power_score":
        difference = (row["home_power_score"] - row["away_power_score"]) / 100.0
    elif method == "win_pct":
        difference = row["home_win_pct"] - row["away_win_pct"]
    else:
        raise ValueError(f"No historical features for {method}.")
    return {"strength_diff": float(difference), "home_venue": float(row["venue"] == "home")}


def fit_simulation_probability_model(predictions, season, requested_model,
                                     disable_ml=False):
    """Fit matchup probabilities on eligible decisive games BEFORE season.

    The default calibrates Power Score differences plus venue through
    logistic regression. Win-percentage and all-feature models are optional.
    Elo's expected-game score is available as a transparent fallback.
    """
    if requested_model == "elo":
        return {"method": "elo", "training_seasons": [], "training_games": 0}

    train = pd.DataFrame()
    if predictions is not None and not predictions.empty:
        train = predictions.loc[
            predictions["eligible"].eq(True)
            & predictions["actual_result"].isin(["home", "away"])
            & (predictions["season"] < season)
        ].copy()

    if disable_ml or train.empty or train.actual_result.nunique() < 2:
        reason = (
            "machine learning disabled" if disable_ml else
            "insufficient earlier decisive games for probability fitting"
        )
        print(f"Simulation requested {requested_model}: {reason}; using Elo fallback.")
        return {
            "method": "elo", "training_seasons": [], "training_games": 0,
            "fallback_reason": reason,
        }

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    names = list(ML_FEATURES) if requested_model == "logistic" else [
        "strength_diff", "home_venue"
    ]
    features = pd.DataFrame([
        historical_simulation_features(row, requested_model)
        for row in train.to_dict(orient="records")
    ], columns=names)

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Simulation training features must be finite.")

    y = train["actual_result"].eq("home").astype(int)
    fitted = Pipeline([
        ("scale", StandardScaler()),
        ("logistic", LogisticRegression(C=ML_REGULARIZATION_C,
                                       max_iter=ML_MAX_ITERATIONS,
                                       solver="lbfgs")),
    ])
    fitted.fit(features, y)
    scaler = fitted.named_steps["scale"]
    model = fitted.named_steps["logistic"]
    raw = model.coef_[0] / scaler.scale_
    parameters = {
        "feature_names": names,
        "coefficients": {n: float(v) for n, v in zip(names, raw)},
        "intercept": float(model.intercept_[0] - (raw * scaler.mean_).sum()),
    }
    # Validate that the portable parameters reproduce the sklearn pipeline.
    p = fitted.predict_proba(features)[:, list(fitted.classes_).index(1)]
    p_json = [probability_from_parameters(parameters, row)
              for row in features.to_dict(orient="records")]
    if not np.allclose(p, p_json, atol=1e-10, rtol=0):
        raise ValueError("Simulation probability model export validation failed.")

    return {
        "method": requested_model,
        "training_seasons": [int(x) for x in sorted(train["season"].unique())],
        "training_games": len(train),
        "parameters": parameters,
    }


def neutral_probability(parameters, features):
    """Neutral-site probability invariant to the arbitrary home designation.

    Average the forward prediction and the reversed opponent prediction,
    so swapping the teams returns exactly the complementary probability.
    """
    swapped = {
        name: -value if name.endswith("_diff") else 0.0
        for name, value in features.items()
    }
    return 0.5 * (
        probability_from_parameters(parameters, features)
        + 1.0 - probability_from_parameters(parameters, swapped)
    )


def matchup_probability(home_stats, away_stats, venue, model):
    """Estimated home-win probability conditional on a decisive game."""
    method = model["method"]
    if method == "elo":
        advantage = ELO_HOME_ADVANTAGE if venue == "home" else 0.0
        return expected_elo_score(home_stats["elo_rating"] + advantage,
                                  away_stats["elo_rating"])
    features = simulation_features(home_stats, away_stats, venue, method)
    parameters = model["parameters"]
    if venue == "neutral":
        return neutral_probability(parameters, features)
    return probability_from_parameters(parameters, features)


def evaluate_simulation_probability_model(predictions, season, model):
    """Evaluate the frozen simulation model on that season's unseen games."""
    if predictions is None or predictions.empty:
        return None
    test = predictions.loc[
        predictions["eligible"].eq(True)
        & predictions["actual_result"].isin(["home", "away"])
        & (predictions["season"] == season)
    ]
    if test.empty:
        return None
    probabilities = []
    for row in test.to_dict(orient="records"):
        if model["method"] == "elo":
            p = row["home_elo_expected_score"]
        else:
            features = historical_simulation_features(row, model["method"])
            parameters = model["parameters"]
            p = (neutral_probability(parameters, features)
                 if row["venue"] == "neutral" else
                 probability_from_parameters(parameters, features))
        probabilities.append(p)
    p = np.asarray(probabilities, dtype=float)
    y = test["actual_result"].eq("home").astype(float).to_numpy()
    clips = np.clip(p, 1e-15, 1 - 1e-15)
    credit = [prediction_credit(choose_winner(a, 1-a), b)
              for a, b in zip(p, test["actual_result"])]
    return {
        "season": int(season),
        "evaluated_games": len(test),
        "accuracy_pct": float(100 * np.mean(credit)),
        "brier_score": float(np.mean((p-y)**2)),
        "log_loss": float(-np.mean(y*np.log(clips)+(1-y)*np.log(1-clips))),
    }


def make_matchup_matrices(stats, teams, model):
    """Precompute true-home and neutral probabilities for all 32x32 pairs."""
    size = len(teams)
    home = np.full((size, size), 0.5)
    neutral = np.full((size, size), 0.5)
    rows = [stats.loc[team] for team in teams]

    for i in range(size):
        for j in range(size):
            if i == j:
                continue
            home[i, j] = matchup_probability(rows[i], rows[j], "home", model)
        for j in range(i + 1, size):
            p = matchup_probability(rows[i], rows[j], "neutral", model)
            neutral[i, j], neutral[j, i] = p, 1.0 - p
    if not (np.isfinite(home).all() and np.isfinite(neutral).all()
            and ((home >= 0) & (home <= 1)).all()
            and ((neutral >= 0) & (neutral <= 1)).all()):
        raise ValueError("Matchup probabilities must be finite and between 0 and 1.")
    return home, neutral


def max_group(candidates, score):
    highest = max(score(t) for t in candidates)
    return [t for t in candidates
            if math.isclose(score(t), highest, abs_tol=1e-12, rel_tol=0.0)]


def choose_seed_team(candidates, units, div_units, conf_units, div_counts,
                     conf_counts, head_units, head_counts, divisions,
                     random_keys, within_division=False):
    """Approximate standings tiebreaks, not the NFL's full procedures.

    Overall record first. In a division tie, use head-to-head, division
    record, then conference record. For cross-division ties reduce each
    tied division to its top club; use head-to-head if all tied pairs
    played, then conference record. Unresolved ties use a random draw.
    Common-game, strength-of-victory, and other official steps are omitted.
    """
    tied = max_group(list(candidates), lambda t: float(units[t]))

    if len(tied) == 1:
        return tied[0]

    if not within_division:
        grouped = {}
        for t in tied:
            grouped.setdefault(divisions[t], []).append(t)
        if len(grouped) < len(tied):
            tied = [
                choose_seed_team(group, units, div_units, conf_units,
                                 div_counts, conf_counts, head_units,
                                 head_counts, divisions, random_keys, True)
                for group in grouped.values()
            ]
            if len(tied) == 1:
                return tied[0]

    if all(head_counts[a, b] > 0 for a in tied for b in tied if a != b):
        group = tuple(tied)
        tied = max_group(tied, lambda t: float(head_units[t, list(group)].sum())
                        / float(head_counts[t, list(group)].sum()))
        if len(tied) == 1:
            return tied[0]

    if within_division:
        tied = max_group(tied, lambda t: float(div_units[t]) / max(1, div_counts[t]))
        if len(tied) == 1:
            return tied[0]

    tied = max_group(tied, lambda t: float(conf_units[t]) / max(1, conf_counts[t]))
    return max(tied, key=lambda t: random_keys[t])


def select_conference_seeds(conference, units, div_units, conf_units,
                            div_counts, conf_counts, head_units, head_counts,
                            divisions, conferences, random_keys):
    """Four division champions (1-4), followed by three wild cards (5-7)."""
    members = [i for i, c in enumerate(conferences) if c == conference]
    groups = {}
    for i in members:
        groups.setdefault(divisions[i], []).append(i)

    def choose(candidates, within=False):
        return choose_seed_team(candidates, units, div_units, conf_units,
                                div_counts, conf_counts, head_units, head_counts,
                                divisions, random_keys, within)

    champions = [choose(group, True) for group in groups.values()]
    seeds = []
    remaining = list(champions)
    while remaining:
        selected = choose(remaining)
        seeds.append(selected)
        remaining.remove(selected)

    wild = [i for i in members if i not in champions]
    while len(seeds) < 7:
        selected = choose(wild)
        seeds.append(selected)
        wild.remove(selected)
    return seeds


def play_game(home, away, probability_matrix, rng):
    """Sample a decisive game. Playoff games never end in ties."""
    return home if rng.random() < probability_matrix[home, away] else away


def simulate_conference_playoffs(seeds, home_matrix, rng):
    """Simulate one conference: wildcard, reseeded divisional, title game."""
    seed_number = {team: i + 1 for i, team in enumerate(seeds)}
    wild_winners = [
        play_game(seeds[1], seeds[6], home_matrix, rng),
        play_game(seeds[2], seeds[5], home_matrix, rng),
        play_game(seeds[3], seeds[4], home_matrix, rng),
    ]

    weakest_seed = max(wild_winners, key=seed_number.get)
    remaining = sorted([t for t in wild_winners if t != weakest_seed],
                       key=seed_number.get)
    winners = [
        play_game(seeds[0], weakest_seed, home_matrix, rng),
        play_game(remaining[0], remaining[1], home_matrix, rng),
    ]
    winners.sort(key=seed_number.get)
    return play_game(winners[0], winners[1], home_matrix, rng)


def manual_seed_indices(afc_seeds, nfc_seeds, teams, divisions, conferences):
    """Optional official 1-to-7 seeds; bypass projected seeding altogether."""
    if afc_seeds is None and nfc_seeds is None:
        return None
    if afc_seeds is None or nfc_seeds is None:
        raise ValueError("Provide both --afc-seeds and --nfc-seeds.")
    lookup = {canonical_team(team): i for i, team in enumerate(teams)}
    output = []
    for conference, values in (("AFC", afc_seeds), ("NFC", nfc_seeds)):
        if len(values) != 7:
            raise ValueError("Each conference requires exactly seven seeds (1-7).")
        try:
            seeds = [lookup[canonical_team(team)] for team in values]
        except KeyError as exc:
            raise ValueError(f"Unknown playoff seed: {exc}") from exc
        if len(set(seeds)) != 7 or any(conferences[t] != conference for t in seeds):
            raise ValueError(f"{conference} must have seven unique teams from that conference.")
        if len({divisions[t] for t in seeds[:4]}) != 4:
            raise ValueError("Seeds 1-4 must represent the four division champions.")
        output.append(seeds)
    return tuple(output)


def simulate_championships(stats, schedule, model, simulations=SIMULATIONS_DEFAULT,
                           random_seed=SIMULATION_SEED_DEFAULT,
                           tie_probability=REGULAR_TIE_PROBABILITY_DEFAULT,
                           afc_seeds=None, nfc_seeds=None):
    """Monte Carlo: simulate the remaining regular season and playoffs.

    Completed results are fixed. Ratings are frozen at the observed cutoff;
    regular-season ties are sampled separately. Exact seeding can be supplied
    externally to skip the approximate regular-season tiebreak procedure.
    """
    if not 1 <= simulations <= 1_000_000:
        raise ValueError("Simulations must be between 1 and 1,000,000.")
    if not 0 <= tie_probability <= 1:
        raise ValueError("Regular-season tie probability must be between 0 and 1.")
    teams, divisions, conferences = team_structure(sorted(stats.index))
    manual = manual_seed_indices(afc_seeds, nfc_seeds, teams, divisions, conferences)
    if manual is None and schedule is None:
        raise ValueError("Automatic playoff seeding needs the full schedule.")

    home_matrix, neutral_matrix = make_matchup_matrices(stats, teams, model)
    rng = np.random.default_rng(random_seed)
    size = len(teams)
    team_index = {team: i for i, team in enumerate(teams)}
    playoff_counts = np.zeros(size, dtype=np.int64)
    division_counts = np.zeros(size, dtype=np.int64)
    first_seed_counts = np.zeros(size, dtype=np.int64)
    appearance_counts = np.zeros(size, dtype=np.int64)
    champion_counts = np.zeros(size, dtype=np.int64)
    final_units_sum = np.zeros(size, dtype=np.float64)
    remaining_count = np.zeros(size, dtype=np.int64)
    div_counts = np.zeros(size, dtype=np.int16)
    conf_counts = np.zeros(size, dtype=np.int16)
    head_counts = np.zeros((size, size), dtype=np.int16)
    games = []

    if manual is None:
        for game in schedule.itertuples(index=False):
            h, a = team_index[game.home_team], team_index[game.away_team]
            same_div = divisions[h] == divisions[a]
            same_conf = conferences[h] == conferences[a]
            if same_div:
                div_counts[h] += 1
                div_counts[a] += 1
            if same_conf:
                conf_counts[h] += 1
                conf_counts[a] += 1
            head_counts[h, a] += 1
            head_counts[a, h] += 1

            if game.completed:
                fixed = 2 if game.home_score > game.away_score else (
                    0 if game.home_score < game.away_score else 1
                )
            else:
                fixed = None
                remaining_count[h] += 1
                remaining_count[a] += 1

            matrix = home_matrix if game.location == "home" else neutral_matrix
            games.append((h, a, same_div, same_conf, fixed, matrix[h, a]))

    # Vectorize the standings calculations in bounded-size batches.
    # Doubled win units: win=2, loss=0, tie=1.
    for start in range(0, simulations, 1000):
        batch = min(1000, simulations - start)
        if manual is None:
            units = np.zeros((batch, size), dtype=np.int16)
            div_units = np.zeros_like(units)
            conf_units = np.zeros_like(units)
            head_units = np.zeros((batch, size, size), dtype=np.int8)

            for h, a, in_div, in_conf, fixed, p in games:
                if fixed is None:
                    sampled = np.where(
                        rng.random(batch) < tie_probability, 1,
                        np.where(rng.random(batch) < p, 2, 0),
                    ).astype(np.int16)
                else:
                    sampled = fixed
                other = 2 - sampled
                units[:, h] += sampled
                units[:, a] += other
                if in_div:
                    div_units[:, h] += sampled
                    div_units[:, a] += other
                if in_conf:
                    conf_units[:, h] += sampled
                    conf_units[:, a] += other
                head_units[:, h, a] += sampled if np.isscalar(sampled) else sampled.astype(np.int8)
                head_units[:, a, h] += other if np.isscalar(other) else other.astype(np.int8)
            final_units_sum += units.sum(axis=0)
            random_keys = rng.random((batch, size))

        for j in range(batch):
            if manual is None:
                seed_args = (units[j], div_units[j], conf_units[j], div_counts,
                             conf_counts, head_units[j], head_counts, divisions,
                             conferences, random_keys[j])
                afc = select_conference_seeds("AFC", *seed_args)
                nfc = select_conference_seeds("NFC", *seed_args)
            else:
                afc, nfc = manual

            for seeds in (afc, nfc):
                playoff_counts[seeds] += 1
                division_counts[seeds[:4]] += 1
                first_seed_counts[seeds[0]] += 1

            afc_winner = simulate_conference_playoffs(afc, home_matrix, rng)
            nfc_winner = simulate_conference_playoffs(nfc, home_matrix, rng)
            appearance_counts[afc_winner] += 1
            appearance_counts[nfc_winner] += 1
            winner = play_game(afc_winner, nfc_winner, neutral_matrix, rng)
            champion_counts[winner] += 1

    # Conservation checks: every simulation must produce 14 playoff teams,
    # 8 division winners, 2 first seeds, 2 finalists, and 1 champion.
    expected = (14, 8, 2, 2, 1)
    counts = (playoff_counts, division_counts, first_seed_counts,
              appearance_counts, champion_counts)
    if any(int(a.sum()) != multiplier * simulations
           for a, multiplier in zip(counts, expected)):
        raise RuntimeError("Invalid simulation totals.")
    if not ((champion_counts <= appearance_counts).all()
            and (appearance_counts <= playoff_counts).all()
            and (first_seed_counts <= division_counts).all()
            and (division_counts <= playoff_counts).all()):
        raise RuntimeError("Inconsistent playoff and championship counts.")

    champion_rate = champion_counts / simulations
    results = pd.DataFrame({
        "team": teams,
        "conference": conferences,
        "division": divisions,
        "power_score": stats.loc[teams, "power_score"].to_numpy(),
        "elo_rating": stats.loc[teams, "elo_rating"].to_numpy(),
        "current_win_pct": stats.loc[teams, "win_pct"].to_numpy(),
        "remaining_regular_games": remaining_count if manual is None else np.nan,
        "expected_final_win_equivalents": (
            final_units_sum / (2.0 * simulations) if manual is None else np.nan
        ),
        "playoff_pct": 100 * playoff_counts / simulations,
        "division_winner_pct": 100 * division_counts / simulations,
        "first_seed_pct": 100 * first_seed_counts / simulations,
        "super_bowl_appearance_pct": 100 * appearance_counts / simulations,
        "super_bowl_win_pct": 100 * champion_rate,
        "championships": champion_counts,
        "monte_carlo_standard_error_pct": (
            100 * np.sqrt(champion_rate * (1 - champion_rate) / simulations)
        ),
    })
    return results.sort_values(["super_bowl_win_pct", "power_score"],
                               ascending=[False, False], kind="stable")


def run_championship_simulation(df, csv_file, season, predictions, args, report_dir):
    """Run V1.8 with a current regular-season snapshot and save its results."""
    if season < 2020:
        print("Simulation skipped: the modern 14-team playoff format requires 2020+.")
        return
    games = prepare_team_games(df, season)
    if games.empty:
        print("Simulation skipped: no completed regular-season games in selected season.")
        return

    stats, _ = calculate_all_stats(games)
    if (stats["games_played"] < args.min_games).any():
        print("Simulation skipped: at least one team has too few completed games.")
        return
    try:
        teams, divisions, conferences = team_structure(sorted(stats.index))
        manual = args.afc_seeds is not None or args.nfc_seeds is not None
        if manual:
            manual_seed_indices(args.afc_seeds, args.nfc_seeds, teams, divisions, conferences)
        schedule = None if manual else load_simulation_schedule(csv_file, season, teams)
    except ValueError as exc:
        print(f"Simulation skipped: {exc}")
        return

    cutoff = games["gameday"].max().date().isoformat()
    complete_postseason = df.loc[(df["season"] == season) & (df["game_type"] != "REG")]
    if complete_postseason["game_type"].isin(["WC", "DIV", "CON", "SB"]).any():
        print("Note: postseason results are ignored; this is a pre-playoffs simulation.")

    probability_model = fit_simulation_probability_model(
        predictions, season, args.simulation_model, args.no_ml
    )
    holdout = evaluate_simulation_probability_model(predictions, season, probability_model)

    print("\nMONTE CARLO — SEASON AND SUPER BOWL SIMULATION\n")
    print(f"Season: {season}; regular-season snapshot through {cutoff}")
    print(f"Simulations: {args.simulations:,}; random seed: {args.random_seed}")
    print(f"Matchup probability model: {probability_model['method']}")
    print(f"Training seasons: {probability_model['training_seasons']}")
    if holdout:
        print(f"Holdout game-winner accuracy: {holdout['accuracy_pct']:.2f}% "
              f"on {holdout['evaluated_games']} decisive games")
        print(f"Holdout Brier score: {holdout['brier_score']:.4f}")
    if schedule is not None:
        print(f"Completed regular games retained: {int(schedule.completed.sum())}")
        print(f"Remaining regular games simulated: {int((~schedule.completed).sum())}")
        if ((~schedule.completed) & (schedule.gameday.dt.date <= pd.Timestamp(cutoff).date())).any():
            print("Note: unscored games before/on the snapshot date are treated as unknown.")
        print("Seeding: projected with simplified tiebreaks, not official NFL standings.")
    else:
        print("Seeding: supplied playoff seeds; title odds are conditional on that bracket.")
    print("Ratings are frozen at the snapshot; model probabilities are experimental.",
          flush=True)

    results = simulate_championships(
        stats, schedule, probability_model, args.simulations,
        args.random_seed, args.tie_probability, args.afc_seeds, args.nfc_seeds
    )
    print("\nSUPER BOWL CHAMPIONSHIP PROBABILITIES (%)\n")
    columns = ["team", "conference", "power_score", "playoff_pct",
               "super_bowl_appearance_pct", "super_bowl_win_pct", "championships"]
    print(results[columns].round(3).to_string(index=False))
    print(f"\nChampionship probability total: {results.super_bowl_win_pct.sum():.6f}%")

    metadata = {
        "version": "1.8",
        "season": season,
        "snapshot_last_completed_date": cutoff,
        "simulations": args.simulations,
        "random_seed": args.random_seed,
        "requested_matchup_model": args.simulation_model,
        "probability_model": probability_model,
        "holdout_metrics": holdout,
        "mode": "supplied_seeds" if manual else "projected_regular_season",
        "supplied_afc_seeds": args.afc_seeds,
        "supplied_nfc_seeds": args.nfc_seeds,
        "completed_regular_games": (
            int(schedule.completed.sum()) if schedule is not None else len(games) // 2
        ),
        "unknown_regular_games": (
            int((~schedule.completed).sum()) if schedule is not None else None
        ),
        "regular_season_tie_probability_assumed": args.tie_probability,
        "assumptions": [
            "Completed regular-season results fixed; unplayed outcomes sampled.",
            "All team ratings and matchup strengths frozen at the snapshot date.",
            "No injury, personnel, weather, or in-season rating updates.",
            "Projected seeding uses simplified overall/head-to-head/division/conference "
            "records and random unresolved ties, not every official NFL tiebreak.",
            "Playoffs feature seven teams per conference, wild-card reseeding, "
            "higher seed hosting, and a neutral-site Super Bowl.",
            "Conditional decisive-game model; separate fixed tie rate in regular season.",
            "Neutral-site probabilities are symmetric in the arbitrary home designation.",
            "Monte Carlo standard errors represent sampling noise only, not model uncertainty.",
        ],
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    result_file = report_dir / f"super_bowl_probabilities_{season}_v1.8.csv"
    metadata_file = report_dir / f"simulation_metadata_{season}_v1.8.json"
    results.to_csv(result_file, index=False, float_format="%.8f")
    metadata_file.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
    print(f"Saved: {result_file}")
    print(f"Saved: {metadata_file}")


# =======================================================
# Step 14: Current season ranking and main program
# =======================================================

def print_current_rankings(df, season, report_dir):
    games = prepare_team_games(df, season)

    if games.empty:
        print(f"No completed regular-season games for {season}.")
        return

    print(f"Latest game date: {games['gameday'].max().date()}")
    print(f"Completed regular-season games: {len(games) // 2}")

    # Same V1.5 statistical model, with unchanged scoring weights.
    stats, elo_history = calculate_all_stats(games)

    ranking_columns = [
        "rank", "games_played", "wins", "losses", "ties",
        "win_pct", "avg_points_for", "avg_points_against",
        "avg_point_diff", "recent_win_pct",
        "home_win_pct", "away_win_pct", "sos_win_pct", "elo_rating", "power_score",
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

    # Show the toughest completed schedules first.
    print("\nSTRENGTH OF SCHEDULE\n")
    sos_columns = ["sos_win_pct", "sos_games_with_data", "sos_coverage", "sos_score"]
    print(stats[sos_columns].sort_values(
        "sos_win_pct", ascending=False, kind="stable"
    ).round(3).to_string(na_rep="N/A"))

    print("\nELO RATINGS\n")
    elo_columns = ["elo_rating", "elo_games", "elo_change", "elo_score"]
    print(stats[elo_columns].sort_values(
        "elo_rating", ascending=False, kind="stable"
    ).round(3).to_string())

    print("\nTOP FIVE TEAMS BY POWER SCORE\n")
    print(stats[["rank", "power_score"]].head(5).round(3).to_string())

    # Export every statistic, including neutral-site metrics.
    report_dir.mkdir(parents=True, exist_ok=True)
    output_file = report_dir / f"team_stats_{season}_v1.8.csv"
    history_file = report_dir / f"elo_game_history_{season}_v1.8.csv"
    stats.to_csv(output_file, float_format="%.6f")
    elo_history.to_csv(history_file, index=False, float_format="%.6f")

    print(f"\nResults saved to: {output_file}")
    print(f"Elo game history saved to: {history_file}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="NFL Super Bowl Prediction Engine - Version 1.8"
    )
    parser.add_argument("--csv", type=Path, default=CSV_FILE,
                        help="Path to games.csv")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR,
                        help="Directory for generated CSV reports")
    parser.add_argument("--season", type=int, default=SEASON,
                        help="Season for the current Power Score rankings")
    parser.add_argument("--backtest-seasons", type=int, nargs="+",
                        help="Seasons to backtest; default: ranking season and previous two")
    parser.add_argument("--min-games", type=int, default=BACKTEST_MIN_GAMES,
                        help="Minimum previous games per team for a backtest prediction")
    parser.add_argument("--ml-test-season", type=int,
                        help="Held-out ML test season; default: ranking season")
    parser.add_argument("--no-ml", action="store_true",
                        help="Run V1.6-style rankings/backtests without scikit-learn")
    parser.add_argument("--simulations", type=int, default=SIMULATIONS_DEFAULT,
                        help="Number of complete season/playoff simulations (default 10000)")
    parser.add_argument("--random-seed", type=int, default=SIMULATION_SEED_DEFAULT,
                        help="Random seed for reproducible simulations")
    parser.add_argument("--simulation-model", choices=SIMULATION_MODELS,
                        default="power_score",
                        help="Probability model: calibrated power_score (default), win_pct, elo or logistic")
    parser.add_argument("--tie-probability", type=float,
                        default=REGULAR_TIE_PROBABILITY_DEFAULT,
                        help="Assumed regular-season tie probability (default 0.005)")
    parser.add_argument("--afc-seeds", nargs=7, metavar="TEAM",
                        help="Optional exact AFC playoff seeds 1-7")
    parser.add_argument("--nfc-seeds", nargs=7, metavar="TEAM",
                        help="Optional exact NFC playoff seeds 1-7")
    parser.add_argument("--no-simulation", action="store_true",
                        help="Run the V1.7-style rankings, backtesting and machine learning")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-backtest", action="store_true",
                      help="Generate current rankings only")
    mode.add_argument("--backtest-only", action="store_true",
                      help="Evaluate historical games only (no championship simulation)")
    mode.add_argument("--simulation-only", action="store_true",
                      help="Generate championship probabilities only, with historical fitting if needed")
    args = parser.parse_args(argv)

    if args.min_games < 1:
        parser.error("--min-games must be at least 1.")
    if not 1 <= args.simulations <= 1_000_000:
        parser.error("--simulations must be between 1 and 1,000,000.")
    if args.random_seed < 0:
        parser.error("--random-seed must be nonnegative.")
    if not 0 <= args.tie_probability <= 1:
        parser.error("--tie-probability must be between 0 and 1.")
    if (args.afc_seeds is None) != (args.nfc_seeds is None):
        parser.error("Supply both --afc-seeds and --nfc-seeds, or neither.")
    if args.simulation_only and args.no_simulation:
        parser.error("--simulation-only and --no-simulation cannot be combined.")

    csv_file = args.csv.expanduser().resolve()
    report_dir = args.report_dir.expanduser().resolve()
    if not csv_file.is_file():
        parser.error(
            f"CSV file not found: {csv_file}. "
            "Check the path or use --csv /path/to/games.csv."
        )

    need_ml = not args.no_ml and not args.no_backtest and (
        not args.simulation_only or args.simulation_model != "elo"
    )
    if need_ml:
        try:
            import sklearn  # Check dependency before the longer backtest.
        except ImportError:
            parser.error(
                "Machine learning requires scikit-learn. "
                "Install it with python -m pip install scikit-learn "
                "or run with --no-ml --simulation-model elo."
            )

    print("=" * 70)
    print("NFL SUPER BOWL PREDICTION ENGINE")
    print("Version: 1.8")
    print(f"Ranking season: {args.season}")
    print(f"Recent performance window: {RECENT_GAMES} games")
    print(f"Elo: initial={ELO_INITIAL_RATING:g}, K={ELO_K_FACTOR:g}, "
          f"home advantage={ELO_HOME_ADVANTAGE:g}")
    print("=" * 70)
    print(f"CSV file: {csv_file}")

    df = load_data(csv_file)

    if not args.backtest_only and not args.simulation_only:
        print_current_rankings(df, args.season, report_dir)

    predictions = pd.DataFrame(columns=BACKTEST_COLUMNS)
    need_backtest = not args.no_backtest and (
        not args.simulation_only or (not args.no_ml and args.simulation_model != "elo")
    )
    if need_backtest:
        seasons = args.backtest_seasons or list(
            range(args.season - BACKTEST_NUM_SEASONS + 1, args.season + 1)
        )
        print(f"\nBacktest seasons: {sorted(set(seasons))}")
        print(f"Minimum prior games per team: {args.min_games}")
        predictions = run_backtests(df, seasons, args.min_games, report_dir)
        if not args.no_ml and not args.simulation_only and not predictions.empty:
            test_season = (args.ml_test_season
                           if args.ml_test_season is not None else args.season)
            run_machine_learning(predictions, test_season, args.min_games, report_dir)

    if not args.no_backtest and not args.backtest_only and not args.no_simulation:
        run_championship_simulation(df, csv_file, args.season,
                                    predictions, args, report_dir)


if __name__ == "__main__":
    main()
