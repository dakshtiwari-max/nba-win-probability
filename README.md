# NBA Live Win Probability Model

A model that gives the home team's chance of winning at **any moment of an NBA game**, using only the score, the clock, who has the ball, and how strong the two teams were before the game.

It is trained on 3 seasons and tested on 2 seasons it has never seen.

**Live demo:** [dakshtiwari-max.github.io/nba-win-probability](https://dakshtiwari-max.github.io/nba-win-probability/): try the win probability calculator and explore real games.

## Results (test set: 2023-24 and 2024-25, 2,632 games, 1.23 million plays)

| Model | Brier score (lower is better) | Log loss |
|---|---|---|
| Score-only baseline (margin + time) | 0.1633 | 0.4817 |
| **Full model (margin, time, possession, Elo)** | **0.1501** | **0.4497** |
| Full model with Vegas spread instead of Elo | 0.1440 | 0.4351 |

- The full model cuts the Brier score by **8%** compared with the score-only baseline, and by **12% in the first quarter**, where team strength matters most.
- Before tip-off, the Elo rating alone picks the winner in **65%** of test games.
- Swapping my Elo rating for the Vegas spread improves things further. This makes sense: the betting market knows about injuries and rest days, which Elo does not.

Full per-quarter numbers are in `results/metrics.csv`.

## Calibration

When the model says 70%, the home team should win about 70% of the time. The curve sits almost on the diagonal.

![Calibration curve](figures/reliability_curve.png)

## Biggest comeback in the test set

Utah at Phoenix, 7 Feb 2025. Phoenix was down 3 with 0.2 seconds left (win probability almost 0%), tied it, and won in overtime.

![Win probability chart](figures/biggest_comeback.png)

## Highest-leverage moments

The plays that moved win probability the most in close games (final margin 5 or less). The top 5:

| Date | Game | Play | Win probability swing |
|---|---|---|---|
| 2025-03-12 | NY at POR (OT) | Mikal Bridges 25-foot three | 97% |
| 2025-03-04 | TOR at ORL | Ja'Kobe Walter 24-foot three | 97% |
| 2024-02-10 | PHX at GS | Stephen Curry 33-foot three | 95% |
| 2024-01-14 | SAC at MIL (OT) | Damian Lillard 32-foot three | 94% |
| 2023-10-27 | TOR at CHI (OT) | Alex Caruso 23-foot three | 94% |

All 10 are in `results/top_moments.csv`.

## How it works

1. **Data**: ESPN play-by-play for 2020-21 to 2024-25 (about 3 million plays, 6,431 games), from the open [sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data) project.
2. **Game state**: for every play, compute the score margin, seconds left, and which team has the ball next.
3. **Team strength**: an **Elo rating** built from game results in order (K = 20, home advantage = 70 points, ratings pulled 25% back to average each new season). Each game only uses ratings from before it, so nothing leaks from the future.
4. **Features** for the logistic regression:
   - `margin / sqrt(time left + 1)`: a 5-point lead means much more with 1 minute left than with 40.
   - `possession / sqrt(time left + 1)`: having the ball matters most late.
   - `Elo log-odds` and `Elo log-odds × fraction of game left`: team strength matters a lot early and fades as the game goes on.
5. **Train** on 2020-21 to 2022-23, **test** on 2023-24 and 2024-25.
6. **Evaluate** with Brier score, log loss and a reliability curve, against a score-only baseline.

Learned weights (`results/coefficients.csv`): margin 4.61, possession 1.32, Elo × time left 0.51, Elo 0.40.

## Run it

```
pip install -r requirements.txt
python download_data.py
python train.py
python plot_game.py BOS NY 2024-10-22
```

`train.py` prints all results and saves the figures and CSV files. `plot_game.py` draws the win probability chart for any game in the data.

## Files

- `download_data.py`: downloads the 5 seasons of play-by-play
- `features.py`: game state, Elo ratings and model features
- `train.py`: trains, evaluates and saves results
- `plot_game.py`: win probability chart for any game
- `build_site.py` + `site_template.html`: export model data and build the live demo in `docs/index.html`
- `results/`: metrics, coefficients, top moments
- `figures/`: calibration curve and comeback chart
