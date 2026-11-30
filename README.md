# SAPR: Stability-Aware Popularity Re-Ranking for Movie Recommendation

Course project for Big Data Analytics (DSC 502), SRM University–AP, by Kadiyala Rajesh, Matta Vikas and
Nallapathi Rashmika, under the guidance of Dr. Rajiv Senapati.

- Paper: [`SAPR_Publication_Report.pdf`](SAPR_Publication_Report.pdf) (Word version: `SAPR_Publication_Report.docx`)
- Slides: [`presentation/SAPR_Class_Presentation.pptx`](presentation/SAPR_Class_Presentation.pptx)

## The idea

Movie platforms retrain their recommendation models as new ratings arrive, and each retraining can reshuffle the
lists users see. Calibrated popularity (CP) re-ranking gives each list the user's own mix of popular, mid-popular and
niche movies, but on MovieLens 25M it also made lists less stable after model updates. SAPR is a post-processing
re-ranker that builds each user's top-10 list greedily with one score:

    S(i) = r(i) − λ · JS(p_u, q(L ∪ {i})) + η · 1[i ∈ L_prev(u)]

- `r(i)`: relevance from a consensus of three implicit ALS models;
- the JS term: the CP penalty for moving the list's popularity mix away from the user's profile;
- the η term: a small bonus for movies the previous model already recommended to the user.

SAPR needs no retraining and works with any scoring model.

## Main results

MovieLens 25M, five chained six-monthly model updates (2017–2019), 9,357 test users, settings frozen on an earlier
validation era, three repeats. At the 97% accuracy floor (NDCG@10 relative to the ALS consensus):

| Method | NDCG@10 (% of consensus) | Miscalibration (JS) ↓ | Update stability (Jaccard@10) ↑ |
|---|---:|---:|---:|
| ALS consensus (no re-ranking) | 100.0 | 0.172 | 0.703 |
| CP | 97.5 | 0.058 | 0.657 |
| Chi-Square CP | 97.6 | 0.069 | 0.667 |
| Score blending | 97.4 | 0.090 | 0.722 |
| **SAPR** | 97.1 | 0.092 | **0.837** |

SAPR kept lists the most stable at matched accuracy, with 46% less miscalibration than the consensus. In return, CP
and Chi-Square CP stayed better calibrated, score blending was more stable between retrains with different seeds,
and SAPR recommended 18% fewer new releases. Re-ranking takes about 0.33 ms per user. All results, protocols and
limitations are in the paper.

## Repository layout

```
sapr/                     Python package
  config.py, spark.py     constants, local Spark session
  prep.py                 Spark validation, de-duplication, chronological 70/15/15 split
  als.py, candidates.py   Spark implicit ALS, factor export, candidate pools
  stable.py               consensus of several ALS members
  popgroups.py            head/mid/tail popularity groups and user profiles
  sapr_rerank.py          the SAPR greedy re-ranker (CP when eta = 0)
  multi.py                chained six-monthly updates and the score-blending baseline (main study)
  multi_add.py            addendum: Chi-Square CP, DUoR, matched-accuracy picks, new-release metrics
  v3.py, v3_metrics.py    single long update (secondary study) and the shared metrics
  metrics.py, rerank.py, stats.py   accuracy metrics, JS divergence, paired bootstrap
scripts/
  download_data.sh, run_prep.py     download MovieLens 25M and build the splits
  run_multi.py                      main study (stages listed in the script's docstring)
  run_v3.py, time_v3.py             secondary single-update study and timings
  make_figures_multi.py, make_figures_v3.py, report_figures_v3.py   result figures
  drawio_paper_figure.py, drawio_figures_v3.py                      architecture diagrams (draw.io)
  write_paper_v3.py, paper_toc_pages.py                             build the paper (.docx)
tests/                    pytest suite
results/
  multi/                  main study: protocol, validation selections, test results and CIs
  v3/                     secondary study: protocol, validation, test, timing
  scaling/                Spark preparation benchmark (1M–25M ratings)
  figures/                figures used in the paper
presentation/             class slides and the script that builds them (pptxgenjs)
data/                     not in the repository: MovieLens 25M, splits and cached ALS models
```

## Reproduce

Requires Python 3.12 and Java 17 (for PySpark). Everything runs on one machine; 8 GB of RAM is enough.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e . pytest
bash scripts/download_data.sh                                  # MovieLens 25M -> data/raw/ml-25m
PYTHONPATH=. .venv/bin/python scripts/run_prep.py              # Spark split -> data/processed/
.venv/bin/python -m pytest -q                                  # test suite
```

The main study runs in stages with `scripts/run_multi.py` (validation, then three test repeats, then the addendum);
the exact order is in the docstring at the top of that script. Missing ALS models are trained automatically, about
80 s each. Figures come from `scripts/make_figures_multi.py` and `scripts/make_figures_v3.py`.

`scripts/write_paper_v3.py` rebuilds the paper from the results, but it needs the university's report template,
which is not included here; set `SAPR_TEMPLATE` to its path.

## Data

The study uses the [MovieLens 25M dataset](https://grouplens.org/datasets/movielens/25m/) from GroupLens Research
(F. M. Harper and J. A. Konstan, "The MovieLens datasets: History and context," ACM TiiS 5(4), 2015). The dataset is
not redistributed here; `scripts/download_data.sh` downloads it from GroupLens.

## License

Code: [MIT](LICENSE).
