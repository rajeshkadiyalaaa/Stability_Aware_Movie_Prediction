# SAPR (v3) protocol log

Design: `docs/superpowers/specs/2026-11-08-sapr-design.md`; plan: `docs/superpowers/plans/2026-11-08-sapr.md`.
This file and `results/v3/val/selected.json` were committed **before any v3 test computation**.

## Validation phase (frozen)
- v1 = implicit ALS on training ratings with timestamp ≤ 1322152251 (exact nearest-rank 90th percentile of training
  timestamps, 2011-11-24 UTC); v2 = ALS on the full training period; accuracy on the validation split.
- 3,867 eligible users, 2,367 returning (have a v1 list). Run A seeds {0,1,2}, run B seeds {5,6,7}.
- Grid: λ ∈ {0,1,2,5,10,20} × η ∈ {0,0.05,0.1,0.2,0.3,0.5} on consensus (m = 3); λ grid on single model.
- Selected (rules in spec §6.4): CP single λ = 5; CP consensus λ = 5; continuity-only η = 0.5;
  **SAPR λ = 5, η = 0.1** (no fallback).
- Validation values: B1 consensus NDCG 0.1489, miscalibration 0.1709, update-Jaccard 0.512, retrain-Jaccard 0.815;
  B3 CP-consensus 0.1461 / 0.0785 / 0.489 / 0.808; SAPR 0.1447 / 0.0802 / 0.595 / 0.816.

## Test protocol (unchanged from spec §8)
- v1 = ALS on the training period; v2 = ALS on training + validation; accuracy on the test split.
- Repeats r ∈ {0,1,2}; run A seeds {10r,10r+1,10r+2}, run B {10r+5,10r+6,10r+7}; each run anchors to its own v1 list.
- Paired user-bootstrap 95% CIs (1,000 resamples) of per-user Δ averaged over repeats; significant only if the CI
  excludes 0 and all three per-repeat means share its sign.
- Comparisons: SAPR−B1, SAPR−B3, SAPR−B4, SAPR−A1, B3−B1 on NDCG, miscalibration, update-Jaccard, retrain-Jaccard.
