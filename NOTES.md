# BDB 2027: Data notes and learning roadmap

**The question:** which combine measurements and traits predict NFL success?
The data covers WR, TE, DB, OL and DL from the 2023–2025 draft classes.

## The data at a glance

| File | Grain | Rows | Notes |
|---|---|---|---|
| `players.csv` | player | 510 | bio, college, draft slot. **127 undrafted** (draft_round = NA) |
| `combine_results.csv` | player | 510 | measurements, drill results, NGS athleticism/production/final scores |
| `player_career_successes.csv` | player | 510 | snaps, games, starts, All-Pro, Pro Bowl. **Likely target(s)** |
| `combine_tracking.csv` | 10 Hz frame | 463k | 62 drill names (position drills + 40, 3-cone, shuttle); also has BALL rows |
| `game_tracking_20{23,24,25}.csv` | 10 Hz frame | 22M | **only the prospects**, not all 22 players; ~1.6 prospects per play |
| `player_play.csv` | player × play | 314k | play context + per-player stats (routes, separation, pressure, coverage…) |
| `games.csv` | game | 1002 | season, week, REG/PRE/POST |

Join key everywhere: `nfl_id`. Tracking ↔ plays: (`game_id`, `play_id`).

## Gotchas to think about (these make good material for your write-up)

1. **Right-censoring and exposure.** The 2023 class has had about 3 seasons, the 2025 class about 1.
   Median scrimmage snaps fall from 504 to 341 to 123 across those classes. Raw career totals
   aren't comparable across classes, so use rates or model exposure explicitly. Also check the
   Kaggle data page for the exact season cutoff.
2. **Draft capital confounds everything.** High picks get playing time *because* they were
   drafted high. Combine traits → draft slot → snaps. Do you want the total effect of a trait, or
   the effect *beyond* what teams already priced in?
3. **Missing drills are not random.** Bench reps are only about 26–46% observed, and 3-cone and
   shuttle about 35%. Top prospects often skip drills, and injured players do too.
4. **Comparisons only make sense within a position.** `data.standardize_within()` gives z-scores
   within each position, signed so that higher is better.
5. **Rare outcomes.** About 1–3% of players have All-Pro or Pro Bowl honors. With n = 510,
   predicting those directly is mostly noise.
6. **Small n, many features.** There are 510 players and hundreds of possible tracking features.
   Expect to overfit, which is why regularization, priors and honest CV matter.
7. Naming is inconsistent across years: `PASS_PRO-MIRROR_DRILL` vs `PASS_PRO_MIRROR_DRILL`,
   `LINE` vs `LINE_DRILL`, `SPEED_OUT_LEFT` vs `SPEED_OUT_ROUTE_LEFT`, and others.

## Helper code
`src/bdb/data.py` covers loading, caching the large CSVs to parquet, `player_table()`
(one row per player with exposure columns), `standardize_within()` and `attempt_summary()`.
Feature engineering and modeling are left for you.

Setup:
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

## Learning roadmap (each step builds on the last)

### Phase 0: EDA (do it yourself)
- Plot each drill against `snaps_per_season`, faceted by position. Which relationships look real?
- Correlation of the drills with each other within a position (forty vs ten-yard split vs broad jump).
- Plot a few combine tracking attempts (x, y path colored by speed) for a WR and an OL.

### Phase 1: Baseline regression (frequentist anchor)
- Choose a target. Ideas: `start_rate`, `snaps_per_season`, or "became a starter" (binary).
- OLS or logistic regression with statsmodels on z-scored drills plus position. Compare
  models with and without `draft_overall_pick`.

### Phase 2: Bayesian regression (PyMC or Bambi)
- Rebuild the Phase 1 model in Bambi, then rewrite it by hand in PyMC so you understand it.
- **Prior predictive checks:** do your priors produce believable snap counts?
- Use a likelihood that fits the outcome: snaps are counts with many zeros, so try
  Negative Binomial or zero-inflated or hurdle models with `log(seasons_available)` as an
  **offset**. Starts out of games active is binomial.
- Posterior predictive checks with ArviZ, and LOO-CV to compare models.

### Phase 3: Hierarchical model (the core Bayesian idea)
- Slopes vary by position: does speed matter more for DBs than OL?
  `β_trait[position] ~ Normal(μ_trait, σ_trait)`. This uses **partial pooling**, which suits the
  small TE group (n = 42).
- Hierarchical priors over college conference.
- **Missing data in Bayes:** treat a missing 3-cone as a parameter to impute inside the model,
  and compare that to dropping rows.

### Phase 4: Feature engineering from tracking (ML-flavored)
- From combine tracking: top speed, time to top speed, deceleration at breaks, change-of-direction
  speed loss, path efficiency (actual distance vs straight-line distance), and consistency across
  attempts.
- From game tracking and player_play: build *NFL-side* performance measures, such as separation
  for WRs, pressure rate for DL and pressure allowed for OL, as an alternative "success" target.
- Question: does in-drill movement predict anything beyond the classic 40-yard time?

### Phase 5: ML models
- Gradient boosting (LightGBM) and random forests with **grouped CV**. Split by draft class
  (train on 2023–24, test on 2025) or use nested CV. Never leak a player's information across folds.
- SHAP or permutation importance and partial dependence plots, compared against the Bayesian
  coefficients.
- Regularized regression (lasso and ridge) as the bridge: the lasso is a Laplace-prior MAP
  estimate. Work out why.

### Phase 6: Pull it together
- A Bayesian model built on the best engineered features, with posteriors of the form
  "P(starter | traits)" and their uncertainty. Draft-room style output works well for the
  Kaggle write-up.
- Possible stretch goals: a survival model (time to first start), or a causal angle using draft
  slot as a mediator.

## Open questions to settle
- [ ] What exactly is the Kaggle evaluation and submission format? (Probably a write-up and notebook, as in past analytics tracks.)
- [ ] What season and date cutoff applies to the career stats?
- [ ] Which success definition(s) will you defend?
