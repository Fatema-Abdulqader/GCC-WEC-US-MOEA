"""
config.py
=========
Single place for the protocol constants shared by all scripts of the revised
manuscript, so that every number reported in the paper traces back to the same
settings (added in revision, R1-C2, R1-C4, R1-C5).
"""
import hashlib

import numpy as np

COUNTRIES = ["SAU", "ARE", "QAT", "KWT", "OMN", "BHR"]
NAMES = {"SAU": "Saudi Arabia", "ARE": "UAE", "QAT": "Qatar", "KWT": "Kuwait",
         "OMN": "Oman", "BHR": "Bahrain"}
SEEDS = list(range(5))

# Reference point in baseline-normalised objective space (HV, EHVI, qNEHVI)
REF = np.array([2.0, 1.2, 1.2])

# --- surrogate-assisted budget (all 300-call methods share it)
N_BUDGET = 300
N_INIT = 80              # common 80-design Latin hypercube, identical in every run
Q_BATCH = 10
N_ITER = (N_BUDGET - N_INIT) // Q_BATCH     # 22 infill rounds -> 300 calls
INIT_SEED = 20240101     # common seed of the 80-design LHS (R1-C4)

# --- direct MOEAs run to convergence (R1-C2)
CONV_TOL = 0.005         # < 0.5 % HV improvement ...
CONV_WINDOW = 500        # ... over the last 500 evaluations ...
CONV_CAP = 5000          # ... within this cap
DIRECT_POP = 100         # standard random population of 100

PENALTY = 50.0           # static penalty weight on constraint violations (all algorithms)

# --- ablation (Section 4.x)
ABL_BUDGET = 150
ABL_COUNTRIES = ["SAU", "QAT"]
ABL_SEEDS = [0, 1, 2]
ABL_BASE = dict(members=3, q=10, retrain_every=20, lam=0.5, n_init=80, model_name="UQ-Ensemble",
                alpha=0.10, lam_max=2.0)

# --- calibration / regression
CAL_LEVELS = [0.90, 0.95]
UQ_ALPHA = 0.10


def common_initial_design(n, d, seed=INIT_SEED):
    """The common Latin hypercube shared by every 300-call method (verified by hash)."""
    from scipy.stats import qmc
    return qmc.LatinHypercube(d=d, seed=seed).random(n)


def design_hash(X):
    return hashlib.sha1(np.ascontiguousarray(np.round(X, 10)).tobytes()).hexdigest()[:12]
