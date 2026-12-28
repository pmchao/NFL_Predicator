# NFL Super Bowl Prediction Project

Living project notes — December 27, 2026

## 1. Objective

Build a reproducible Python system that ranks NFL teams, predicts individual games, and eventually estimates Super Bowl championship probabilities. Develop it incrementally, with historical validation and pytest tests before deploying prediction logic to AWS.

## 2. Current milestone

- [x] Collect NFL schedule/results data from NFLverse.
- [x] Configure S3, IAM execution role, Lambda and CloudWatch.
- [x] Develop standalone CSV processing code.
- [x] Version 1.0: calculate statistics for all 32 teams. User confirmed successful execution (exit code 0).
- [ ] Version 1.1: normalized weighted Power Score. Code proposed below; local execution not yet confirmed.
- [ ] Version 1.2: recent form (last five completed games).
- [ ] Version 1.3: home and away performance.
- [ ] Version 1.4: strength of schedule.
- [ ] Version 1.5: Elo ratings.
- [ ] Version 2.0: historical backtesting and weight selection.
- [ ] Version 3.0: machine learning with scikit-learn.
- [ ] Version 4.0: remaining-season and playoff Monte Carlo simulation.
- [ ] Version 5.0: deploy prediction engine to AWS Lambda.

## 3. Data source and workflow

- Source: NFLverse (`nflreadpy` is an optional Python interface).
- Historical schedule CSV: https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv
- Local analysis input: `games_1.csv`; production S3 object: `data/games.csv`.
- Required fields for V1: `season`, `game_type`, `home_team`, `away_team`, `home_score`, `away_score`.
- Future features may use date, rest days, quarterback, coach, venue and weather when present and available before kickoff.
- Filter to completed regular-season games for the current team-statistics report. Exclude missing scores; check uniqueness of game IDs and verify that scores really are final before production use.
- Do not use final scores or postgame information as inputs when predicting that same game. Historical features must use only information known before the prediction date.

## 4. AWS architecture

```text
Mac Mini / Python uploader / cron
              |
              v
S3: pnc-nfl-data-2026 (us-east-1)
              | ObjectCreated, suffix .csv
              v
Lambda: nflcsv-processor (Python 3.13)
              |
              v
CloudWatch: /aws/lambda/nflcsv-processor
              |
              v
Future: prediction engine and reports
```

Execution role: `nfl-lambda-execution-role`.
Policies: `AWSLambdaBasicExecutionRole` and `NFL-S3-ReadAccess` (`s3:GetObject` on `arn:aws:s3:::pnc-nfl-data-2026/*`). Use a separate authorized IAM identity for local development, not root. Do not store credentials in Git. The current Lambda reads S3 and logs the CSV record count; prediction logic is not yet deployed. Avoid writing matching CSV outputs back into the triggering bucket/prefix, which could cause recursive invocations.

Useful commands:

```bash
aws sts get-caller-identity
aws s3 ls s3://pnc-nfl-data-2026/
aws s3 cp games.csv s3://pnc-nfl-data-2026/ --region us-east-1
aws logs tail /aws/lambda/nflcsv-processor --region us-east-1 --since 1h
```

Console: Lambda > nflcsv-processor > Monitor > View CloudWatch logs > latest log stream. Edit code under Code > lambda_function.py > Deploy. If local login expires, use `aws login` again. For boto3 login-provider dependency errors, install `python -m pip install "botocore[crt]"` in the project virtual environment.

## 5. Version 1.0 results (user-provided program output)

These are statistics from the uploaded CSV snapshot, not verified live NFL standings. They represent 32 teams and 192 completed game rows if the team appearances are paired correctly. Some teams have different numbers of completed games. The full output is preserved below.

```text
team games wins losses ties avg_points_for avg_points_against avg_point_diff win_pct
SF   12 11 1 0 30.750 20.500 10.250 .917
BUF  12 10 2 0 29.167 20.333 8.833 .833
CHI  12 10 2 0 27.333 20.083 7.250 .833
KC   12 9 3 0 24.833 15.500 9.333 .750
MIN  12 9 3 0 20.333 16.000 4.333 .750
DEN  12 9 3 0 23.500 20.583 2.917 .750
DET  12 9 3 0 28.583 22.583 6.000 .750
PIT  12 8 4 0 21.167 18.000 3.167 .667
CIN  12 8 4 0 27.250 20.917 6.333 .667
JAX  12 8 4 0 27.750 17.833 9.917 .667
NYG  12 7 4 1 23.583 23.083 .500 .625
LA   12 7 5 0 23.667 18.083 5.583 .583
NE   12 7 5 0 23.500 23.000 .500 .583
GB   12 7 5 0 22.667 22.250 .417 .583
CLE  12 7 5 0 19.000 20.500 -1.500 .583
SEA  11 6 5 0 21.818 17.727 4.091 .545
CAR  12 6 6 0 25.750 26.583 -.833 .500
WAS  12 5 6 1 22.083 23.917 -1.833 .458
LV   12 5 7 0 24.250 28.333 -4.083 .417
HOU  12 5 7 0 24.583 21.500 3.083 .417
DAL  12 5 7 0 31.250 29.250 2.000 .417
NYJ  12 4 8 0 20.333 24.167 -3.833 .333
PHI  12 4 8 0 20.333 26.167 -5.833 .333
BAL  12 4 8 0 22.083 26.667 -4.583 .333
TB   12 4 8 0 21.917 21.583 .333 .333
ARI  13 4 9 0 19.000 29.846 -10.846 .308
ATL  12 3 9 0 18.917 25.500 -6.583 .250
NO   12 3 9 0 20.333 25.750 -5.417 .250
IND  12 3 9 0 20.083 27.583 -7.500 .250
TEN  12 2 10 0 20.333 28.917 -8.583 .167
MIA  12 1 11 0 14.917 26.167 -11.250 .083
LAC  12 1 11 0 15.833 26.750 -10.917 .083
```

Observations: SF leads win rate and point differential; KC allows the fewest points; DAL scores the most but allows nearly as many; JAX ranks second in point differential despite an 8–4 record. This motivates using more than win rate alone.

## 6. Version 1.1 — Power Score

Normalize each metric to 0–1 with `(value - min) / (max - min)`. If all values are equal, assign 0.5. Invert points allowed so higher is better.

| Metric | Initial weight |
|---|---:|
| Winning percentage | 35% |
| Offensive strength | 15% |
| Defensive strength | 15% |
| Point differential | 35% |

Power Score = 100 × (0.35 × win score + 0.15 × offense score + 0.15 × defense score + 0.35 × differential score).

The weights are hypotheses, not optimized. Offense, defense and differential overlap mathematically; backtesting should test simpler combinations. Scores are relative rankings, not championship probabilities.

## 7. Complete standalone Python implementation (V1.0 + proposed V1.1)

Save as `src/nfl_predictor.py`. This consolidates the code discussed in chat; it has not been executed in this document-creation step.

```python
import pandas as pd


def load_data(filename):
    df = pd.read_csv(filename)
    return df.dropna(subset=["home_score", "away_score"])


def calculate_team_stats(df, season):
    df = df[(df["season"] == season) & (df["game_type"] == "REG")]
    home = df[["home_team", "home_score", "away_score"]].copy()
    away = df[["away_team", "away_score", "home_score"]].copy()
    home.columns = away.columns = ["team", "points_for", "points_against"]
    games = pd.concat([home, away], ignore_index=True)
    games["win"] = (games["points_for"] > games["points_against"]).astype(int)
    games["loss"] = (games["points_for"] < games["points_against"]).astype(int)
    games["tie"] = (games["points_for"] == games["points_against"]).astype(int)
    games["point_diff"] = games["points_for"] - games["points_against"]
    stats = games.groupby("team").agg(
        games_played=("win", "size"),
        wins=("win", "sum"),
        losses=("loss", "sum"),
        ties=("tie", "sum"),
        avg_points_for=("points_for", "mean"),
        avg_points_against=("points_against", "mean"),
        avg_point_diff=("point_diff", "mean"),
    )
    stats["win_pct"] = (stats["wins"] + 0.5 * stats["ties"]) / stats["games_played"]
    return stats.sort_values("win_pct", ascending=False)


def normalize(series):
    minimum = series.min()
    maximum = series.max()
    if maximum == minimum:
        return series * 0 + 0.5
    return (series - minimum) / (maximum - minimum)


def calculate_power_score(stats):
    stats = stats.copy()
    stats["win_score"] = normalize(stats["win_pct"])
    stats["offense_score"] = normalize(stats["avg_points_for"])
    stats["defense_score"] = 1 - normalize(stats["avg_points_against"])
    stats["point_diff_score"] = normalize(stats["avg_point_diff"])
    stats["power_score"] = 100 * (
        0.35 * stats["win_score"] +
        0.15 * stats["offense_score"] +
        0.15 * stats["defense_score"] +
        0.35 * stats["point_diff_score"]
    )
    return stats.sort_values("power_score", ascending=False)


def main():
    df = load_data("games_1.csv")
    stats = calculate_team_stats(df, 2026)
    stats = calculate_power_score(stats)
    print(stats.round(3).to_string())
    stats.to_csv("team_stats_2026.csv")


if __name__ == "__main__":
    main()
```

Run locally:

```bash
cd ~/company/next_job
source .venv/bin/activate
python -m pip install pandas
python nfl_predictor.py
```

## 8. QA and historical validation plan

- Check wins + losses + ties = games played for each team.
- Across the league, total wins = total losses; total points scored = total points allowed (use unrounded totals).
- Test ties, missing scores, duplicates, empty inputs, normalization with equal values, and defense inversion.
- Check Power Score is within 0–100 and sorted descending.
- Build historical features in chronological order using only prior games; do not randomly split games across time.
- Compare against home-team baseline, win-rate baseline and Elo. Select weights on earlier seasons, then evaluate on untouched later seasons using accuracy, log loss and Brier score when probabilities are available.
- For machine learning, start with logistic regression; compare random forest and other models only if justified by out-of-sample results.
- For Super Bowl predictions, simulate remaining schedule, conference/division standings, qualification, seeding, tiebreakers and playoffs. Count each team's championships over many trials. Validate probabilities and report uncertainty.

## 9. Suggested repository structure

```text
next_job/
  nfl_prediction/
    README.md
    PROJECT_NOTES.md
    requirements.txt
    data/
      games.csv
    src/
      nfl_predictor.py
      team_statistics.py
      power_score.py
    tests/
      test_predictor.py
    reports/
      team_stats_2026.csv
```

This is a proposed structure, not a change to the existing repository. Start with the current working script and refactor only when useful. Keep raw data and secrets out of Git as appropriate.

## 10. Next session

Run V1.1, compare power rankings against V1.0, and add pytest checks. Then implement recent form using the five most recent completed games for each team. Do not treat the rankings as calibrated Super Bowl probabilities.

Resume prompt: “Bo, let's continue our NFL Super Bowl Prediction Project from Version 1.1.”
