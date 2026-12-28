
# NFL Super Bowl Prediction Project

## Project Overview

This project aims to develop a statistical and machine learning
prediction engine to predict NFL game outcomes and estimate
each team's probability of winning the Super Bowl.

The project combines Python programming, data science,
machine learning, cloud computing, and QA automation.

## Project Contributors

- Peter Chao
- Caleb Chao

## Project Objectives

- Collect historical NFL game data.
- Perform data cleaning and feature engineering.
- Calculate individual team performance statistics.
- Develop a weighted team-ranking algorithm.
- Optimize prediction weights using historical data.
- Validate prediction accuracy through backtesting.
- Develop machine learning prediction models.
- Simulate NFL playoffs and Super Bowl outcomes.
- Automate data processing using AWS.

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Mathematical calculations |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| nflreadpy | NFL data collection |
| Boto3 | AWS integration |
| Pytest | Automated testing |
| GitHub | Source control and collaboration |
| AWS S3 | Data storage |
| AWS Lambda | Automated data processing |
| AWS CloudWatch | Logging and monitoring |

## Data Source

Historical NFL data is obtained from the nflverse project.

https://github.com/nflverse

## Prediction Categories

- Winning percentage
- Offensive strength
- Defensive strength
- Point differential
- Recent performance
- Home and away performance
- Strength of schedule
- Elo rating

## Development Roadmap

- [x] AWS S3 infrastructure
- [x] AWS Lambda integration for CSV processing
- [x] Automated CSV uploads
- [x] Basic team statistics
- [ ] Data normalization
- [ ] Weighted power score
- [ ] Correlation analysis
- [ ] Historical backtesting
- [ ] Grid search weight optimization
- [ ] Advanced feature engineering
- [ ] Machine learning
- [ ] Monte Carlo simulation
- [ ] Super Bowl winning probabilities
- [ ] Automated prediction using AWS Lambda

## Project Architecture

NFL Historical Data
    |
    v
Data Collection and Storage (AWS S3)
    |
    v
Data Processing (AWS Lambda / Python)
    |
    v
Feature Engineering
    |
    v
Statistical Prediction Engine
    |
    v
Machine Learning
    |
    v
Monte Carlo Simulation
    |
    v
Super Bowl Prediction

## Installation

Create a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

## Execution

Place the NFL CSV file in the expected project location.

```bash
python nfl_predictor.py
```

## Testing

```bash
python -m pytest -v
```

Automated tests will be expanded as the project progresses.

## Project Documentation

Refer to PROJECT_NOTES.md for technical details,
statistical formulas, design decisions, and development notes.

## Disclaimer

This project is intended for educational and research purposes.
Prediction results are statistical estimates and do not
guarantee actual game outcomes.
