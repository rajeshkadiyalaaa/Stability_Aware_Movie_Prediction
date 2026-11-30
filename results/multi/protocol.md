# Several chained updates and a score-blending baseline: protocol (frozen 2026-11-23, before the full validation grid)

Requested by the project guide (2026-11-23): add a baseline that blends the old and updated models' scores before
calibrated re-ranking, tune it and SAPR under the same accuracy constraint, and test across several chronological
updates. Code: `sapr/multi.py`, `scripts/run_multi.py`. The original single-update study (`sapr/v3.py`, `results/v3/`)
is unchanged and stays in the paper as a secondary "one long update" result.

This file, `results/multi/val/selected.json` and `results/multi/val/grid.csv` are committed **before any test-era
model is trained or any test-era list is computed**.

## Disclosure
- The test period (ratings from 2017-03-24) was already used once, by the original single-update study.
- To choose the update spacing, eligible and returning user counts were computed for candidate six- and twelve-month
  windows in both eras (2026-11-23). No accuracy, calibration or stability value of the test era was computed.
- After this protocol was drafted, a code check ran the validation pipeline on a random sample of 400 validation-era
  users (`results/multi/val_smoke/`, not committed). Its grid and picks are not used; selection uses all users.
- Checks run on the code: with α = 0 the new candidate pools equal the original study's consensus pools (300 users);
  users the old model does not know keep the updated pool; pool overlap with the old model grows with α.

## Time grid and data
- Cutoffs T_j = C2 + j × 6 months (6 × 30.4375 days), C2 = 2017-03-24 01:50:05 UTC, the original validation/test
  boundary. A model at T_j = three implicit ALS members (rank 40, regularisation 0.1, 10 iterations, seeds below)
  trained on every rating with timestamp < T_j. The update to model j is evaluated on ratings in [T_j, T_{j+1}).
- Validation era: models j = −6 … −1 (2014-03-24 … 2016-09-22); five updates j = −5 … −1; the last window ends at C2.
  Seeds: run A {0, 1, 2}, run B {5, 6, 7}.
- Test era: models j = −1 … 4 (2016-09-22 … 2019-03-24); five updates j = 0 … 4; the last window ends 2019-09-23.
  The final window (2019-09-23 to the end of the data, 2019-11-21) is dropped as too short.
  Repeats r ∈ {0, 1, 2}: run A {10r, 10r+1, 10r+2}, run B {10r+5, 10r+6, 10r+7}. The models at C2 are the original
  study's training + validation models with the same seeds (same data: every rating before C2).
- Evaluated users at update j (unchanged rule): ≥ 5 ratings before T_j and ≥ 1 positive (rating ≥ 4), previously
  unrated catalogue movie in [T_j, T_{j+1}). Returning users are those the old model (j − 1) knows.
  Validation era: 7,784 users; evaluated 2,231 / 2,520 / 3,436 / 3,743 / 3,743; returning 2,020 / 2,109 / 2,374 /
  2,614 / 2,970.
- Popularity groups (H/M/T by interaction share 20/80) and user profiles are recomputed at every model on the ratings
  it was trained on; metrics at update j use model j's groups.

## Chaining
- At every update a method's previous list is its own list from model j − 1 (what the user last saw from that method).
- The first model of each era starts the chain with the method's λ and no update-aware term (η = 0, α = 0), i.e. CP.
- At each model, lists are built for every era user that model knows and who is evaluated at that update or later.

## Methods
| Id | Candidates | Re-ranking |
|---|---|---|
| B0 | single ALS member | none |
| B1 | consensus of 3 members | none |
| B2 | single | CP (λ selected) |
| B3 | consensus | CP (λ selected) |
| B4 | consensus | continuity only (η selected, λ = 0) |
| B5 | blended consensus | CP (λ, α selected) |
| SAPR | consensus | λ and η selected |
| A1 | single | SAPR's λ and η |
| SAPR98, B5_98 | as SAPR / B5 | picks at the 98% floor (secondary) |

**B5, score blending.** For each user, blended score = (1 − α) · z_updated + α · z_old, where z is the consensus of the
three members' per-user standardised scores. The blend chooses its own top-100 candidates, scaled to [0, 1], then CP
re-ranks them. Movies the old model does not know, and users it does not know, keep the updated score alone; this
slightly favours new movies (a mix of two standardised scores has a smaller spread), which is reported as a property of
the baseline. B5 does not use the previous list directly.

## Validation grids (update-weighted means: each update's mean over users and both runs, then the mean over updates)
- Consensus: λ ∈ {0, 1, 2, 5, 10, 20} × η ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0}.
- Blending: λ ∈ {0, 1, 2, 5, 10, 20} × α ∈ {0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9} (α = 0 is CP on the consensus).
- Single member: λ ∈ {0, 1, 2, 5, 10, 20}, η = 0.
- η = 1.0 and α = 0.9 extend the original grids so that both update-aware terms reach strong settings.

## Selection rules (fixed before the full validation grid was computed)
- B2, B3: the lowest miscalibration with NDCG@10 ≥ 98% of the same candidates without re-ranking (ties: smaller λ).
- B4: the highest update stability (update-Jaccard) with NDCG@10 ≥ 97% of B1 (ties: smaller η).
- **SAPR and B5, the same rule**: NDCG@10 ≥ 97% of B1 and miscalibration ≤ 60% of B1, then the highest update
  stability (ties: smaller η or α, then smaller λ); if nothing passes both, the accuracy floor alone (reported).
- SAPR98 and B5_98: the same rule at NDCG@10 ≥ 98% of B1. If either pick falls back to the accuracy floor alone, the
  paper labels SAPR98 − B5_98 as a comparison without the calibration constraint.
- **If B5 selects α = 0**, B5 equals CP on the consensus (B3's family at B5's λ). The paper then states that, under
  this accuracy constraint, blending adds nothing beyond CP, and SAPR − B5 is reported as such.
- **Trade-off figure.** The validation figure (stability against NDCG@10) shows the blending family next to SAPR's for
  every grid point that passes the miscalibration cut, so each method's best trade-off is visible at every accuracy
  level, whatever the rule picks.

## Test-era statistics
- Per user, metrics are averaged over the two runs; per-user paired differences are pooled over the five updates and
  three repeats and averaged per user; 95% percentile bootstrap over users (1,000 resamples, seed 0), because the
  same users appear in several updates.
- A difference is significant if its interval excludes 0 and the three repeat means share its sign. The number of
  updates (of five) whose mean has the same sign is reported next to it. No correction for multiple comparisons.
- Comparisons: SAPR − B5 (primary, new), SAPR − B1, SAPR − B3, SAPR − B4, SAPR − A1, B3 − B1, B5 − B3, and
  SAPR98 − B5_98 (secondary). Metrics: NDCG@10, miscalibration, update-Jaccard, retrain-Jaccard, recent-movie share.
- Descriptive, per update: all metrics, including update RBO, churn and the recent-movie share, to show whether
  continuity makes lists stale over successive updates.
- **Recent-movie share (freshness):** the fraction of a list made of movies first rated on the platform in the 24
  months before T_j. Changed after the 400-user smoke run (validation data only): the first definition, movies the
  previous model did not know (first rated in the last six months), was 0.000–0.002 for every method and could not
  separate them; the 24-month share ranged about 0.024–0.042 on the smoke sample.
