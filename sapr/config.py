"""Experiment constants. Values follow Section 5 of the proposal."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw" / "ml-25m"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

POS_THRESHOLD = 4.0          # positive feedback / relevance
CUTOFF_Q = (0.70, 0.85)      # global timestamp percentiles
HEAD_FRAC = 0.20             # share of items in head group
MID_FRAC = 0.30              # share of items in middle group
G = 3                        # head, middle, tail
MIN_TRAIN_RATINGS = 5        # eligibility
MIN_POS = 5                  # below this: base-model fallback
M = 100                      # candidate pool size
K = 10                       # list length
B = 20                       # resamples
SAMPLE_FRAC = 0.8            # m(u) = floor(0.8 n(u))
PERTURB_KEEP = 0.9           # 10% history deletion
N_PERTURB = 10
GAMMAS = (0, 10, 100, 1000)
LAMBDAS = (0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)  # extended: see results/protocol_changes.md
SIZE_AS = (5, 20, 50)
ALS_RANKS = (20, 40)
ALS_REGS = (0.05, 0.1)
ALS_ITERS = 10
SEEDS = (0, 1, 2)
NDCG_TOL = 0.98
N_BOOT = 1000
DEV_USERS = 30000

# ---------------------------------------------------------------- v2 (stability-aware redesign, spec 2026-11-07)
V2_HALF_LIVES = (5, 10, 20, 50)
V2_MUS = tuple(round(0.1 * i, 1) for i in range(11))
V2_BETAS = (0.0, 0.2, 0.4, 0.6)
V2_MS = (1, 2, 3, 5)
V2_PRIMARY_M = 3
V2_VAL_SEEDS = (0, 1, 2)
V2_REPEATS = 3
V2_RUN_SIZE = 5
V2_PERTURB_FRAC = 0.1
V2_PERTURB_SEED = 2026
V2_MIN_POS_GATE = 10
V2_TAG = "full_imp"
