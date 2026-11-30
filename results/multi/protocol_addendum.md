# Addendum to the chained-update protocol: matched accuracy, new releases and a published re-ranker

Written 2026-11-23, **after** the test-era results of `protocol.md` had been seen (commit a05fd8c), in answer to a
second revision from the project guide: show results at matched NDCG, measure whether continuity delays new
releases, and compare with existing methods. Everything below is fixed before the runs it describes. The original
protocol, `val/selected.json`, `val/grid.csv` and `test/` stay unchanged; new outputs go to `val/addendum/` and
`test_addendum/`. All new selections use validation data only.

## 1. Published re-ranker: Chi-Square calibrated popularity (Yalçın, 2025)
Source: E. Yalçın, "Calibrated popularity re-ranking with alternative divergence measures for popularity bias
mitigation", Eskişehir Technical Univ. J. Science and Technology A 26(3), 260–278, 2025 (open access). The paper's CP
objective is (1 − λ) · Rel(L) − λ · D(P ‖ Q(L)) with λ ∈ [0, 1], top-100 candidates, top-10 lists, head/mid/tail
groups by cumulative interaction share 20/60/20, and Chi-Square, D = Σ_c (P_c − Q_c)² / P_c (its Eq. 7), gave the
strongest calibration. DUoR (Gulsoy et al., 2025) and da Silva et al. (2025) were not reproducible (no access to the
full text); Lin et al. (2024) changes training data, not re-ranking.

Implementation ("CP-χ²"), on the same consensus candidates as every other method:
- Greedy list construction as in our CP (the paper describes a greedy swap search only in outline): at each step add
  the candidate maximising (1 − λ_χ) · r(i) − λ_χ · χ²(P̃_u, q(L ∪ {i})), ties to the lower movie ID.
- P̃_u = 0.99 · P_u + 0.01 / 3 (the paper does not say how a zero P_c is handled; a uniform 1% smoothing keeps the
  denominator positive). Users with fewer than five positive ratings skip the penalty, as in CP and SAPR.
- Grid λ_χ ∈ {0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9} (0.5 is the paper's fixed value). No update-aware term.
- A second miscalibration metric, Chi-Square miscalibration χ²(P̃_u, q_u), is reported next to the JS
  miscalibration for every method, so CP-χ² is also judged on its own divergence.

## 2. Matched accuracy at the 97% and 98% floors
For each family the setting is chosen on the validation era at NDCG@10 ≥ f × consensus (f = 0.97 and 0.98):
- CP (λ) and CP-χ² (λ_χ): the lowest JS miscalibration (ties: smaller λ).
- Continuity only (η, λ = 0): the highest update stability (ties: smaller η).
- Score blending (λ, α) and SAPR (λ, η): the existing rule (≥ 40% less miscalibration, then the highest update
  stability), i.e. the committed B5, B5_98, SAPR and SAPR98.
New test methods: CP97, CONT98, CHI97, CHI98 (CP98 is the committed B3, CONT97 the committed B4), and SAPR0, CP on
the consensus with SAPR's λ and η = 0, the exact no-continuity twin of SAPR. Each table shows every method's test
NDCG@10 as a percentage of the consensus, so the match is visible. New paired comparisons (same statistics as
`protocol.md`): SAPR − CP97, SAPR − CHI97, SAPR98 − B3, SAPR98 − CHI98, SAPR98 − CONT98, SAPR − SAPR0.

## 3. New releases
- Release year from the trailing "(YYYY)" of the MovieLens title (62,012 of 62,423 titles have one; movies without a
  year never count as new). A movie is a **new release** at the update to model j if its release year is at least
  the calendar year of T_j minus one (2017-03 and 2017-09: 2016 or later; 2018: 2017 or later; 2019: 2018 or later).
- **New-release share**: the fraction of a list made of new releases, per user and update (paired CIs).
- **Distinct new releases shown**: the number of different new releases in any list of a method at an update (run A,
  mean over repeats; descriptive).
- **Entry delay** (descriptive): for a returning user u and a new release m that the method's no-update-term twin
  shows u at update j (SAPR → SAPR0, B4 → B1, B5 → CP with B5's λ) but that is not in u's previous list of the
  method, the share of pairs where the method shows m at j, one update later, two or more updates later, or not
  before the era ends. Pairs at the last update can only be "same update" or "not shown".
- **Kept versus added items** (descriptive): for returning users, the hit rate (share of items in the user's
  held-out positives) of list items kept from the previous list and of items newly added, for SAPR and SAPR0.

## 4. Runs and checks
- Validation: the CP-χ² grid on the validation era (both runs), written to `val/addendum/grid_chi.csv`; selections
  in `val/addendum/selected.json`, committed before the test run.
- Test: all committed methods plus the new ones, three repeats, lists saved (not committed). Before any new number is
  used, the per-user metrics of the ten committed methods must equal `test/repeat*/per_user.parquet` exactly.
- No multiple-comparison correction; the number of updates with the same sign is reported as before.

## 5. Amendment: DUoR (Gulsoy, Yalcin, Tacli and Bilge, 2025)
Added 2026-11-23, after the user supplied the full text (M. Gulsoy, E. Yalcin, Y. Tacli and A. Bilge, "DUoR: Dynamic
user-oriented re-ranking calibration strategy for popularity bias treatment of recommendation algorithms", Int. J.
Human-Computer Studies 203, 103578, 2025) and after the addendum's test results for the other methods had been seen.
DUoR has no tunable parameter, so no validation pick is involved; it is run once on the test era as published.

Implementation ("DUOR", `sapr/multi_add.py`), on the same consensus candidates (M = 100, N = 10, as in the paper):
- Head set H: the most popular movies receiving the first 20% of all ratings (our group 0, recomputed at every
  model); tail set T: every other movie.
- Popularity inclination (Eq. 1): Pop_u = |E_u ∩ H| / |E_u|, where E_u holds the movies u rated above u's own mean
  rating (better-than-average), on the ratings before the model's cutoff.
- Algorithm 1: the highest-scoring candidate first; then, at each position, if the list's head share is above
  (below) Pop_u, the highest-scoring remaining tail (head) candidate.
- Two cases the paper leaves open, decided here: when the head share equals Pop_u, or when no candidate of the
  needed set remains, the highest-scoring remaining candidate of either set is taken; users with no movie rated
  above their mean use all their rated movies for Pop_u. Ties go to the lower movie ID.
- Check: the implementation reproduces the paper's worked example (Section 3.2, Table 3: {i7, i2, i10, i4}).
- Disclosure: before this amendment was committed, DUoR was run once on the validation era as a code check
  (NDCG@10 99.5% of the consensus, miscalibration 0.122 against 0.173); nothing was selected from it.
- Comparisons: SAPR − DUOR and SAPR98 − DUOR, same statistics as above. DUoR's accuracy is not matched to a floor,
  so its test NDCG@10 is reported next to it.
