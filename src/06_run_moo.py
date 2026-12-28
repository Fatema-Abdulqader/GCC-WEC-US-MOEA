"""
06_run_moo.py
=============
Runs the multi-objective optimisers on the six GCC WEC problems (five seeds each)
and stores every archive for indicator computation.

REVISION -- see CHANGES.md
  * Algorithm set (R1-C2, R1-C3, R1-C4): four direct MOEAs run to convergence,
    six 300-call surrogate-assisted methods (US-MOEA, SAEA-RF, SAEA-GP, EHVI-BO,
    ParEGO, qNEHVI) plus the Matérn-tuned variants of SAEA-GP, EHVI-BO and ParEGO
    used in the paired statistics of Table 20.  RUN_ALGOS can be overridden:
        python 06_run_moo.py NSGA-II US-MOEA ...
  * Each run stores the feasible-HV history (n_eval, HV) over the cumulative
    archive, the HV at exactly 300 evaluations, the evaluation count at which
    the convergence criterion was met, the hash of the common initial design
    (verification of R1-C4) and the penalised objective the surrogates were
    trained on.
  * Surrogate refits are logged to results/moo/refit_log.csv (member weights and
    conformal quantiles, used for the refit statistics in the text).
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import COUNTRIES as _COUNTRIES, PENALTY, SEEDS as _SEEDS, design_hash

# quick tests: N_STATES=2 N_SEEDS=1 python 06_run_moo.py US-MOEA
COUNTRIES = _COUNTRIES[:int(os.environ.get("N_STATES", len(_COUNTRIES)))]
SEEDS = _SEEDS[:int(os.environ.get("N_SEEDS", len(_SEEDS)))]
from nexus_model import NexusModel
from optimizers import ALGORITHMS, PenalizedProblem

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results", "moo"))
os.makedirs(RES, exist_ok=True)

RUN_ALGOS = list(ALGORITHMS)


def _fname(algo, country, seed):
    return os.path.join(RES, f"{country}_{algo.replace('/', '-').replace(' ', '_').replace('(', '').replace(')', '')}_{seed}.pkl")


def run_one(country, algo, seed, force=False):
    path = _fname(algo, country, seed)
    if os.path.exists(path) and not force:
        return path
    model = NexusModel(country, n_scen=8, seed=seed)
    prob = PenalizedProblem(model, penalty=PENALTY)
    log = []
    t0 = time.time()
    res = ALGORITHMS[algo](prob, seed, log=log)
    payload = {
        "country": country, "algo": algo, "seed": seed,
        "X": res.X, "F": res.F, "G": res.G,
        "n_eval": res.n_eval, "runtime": time.time() - t0,
        "history": res.history,             # (n_eval, feasible HV) over the cumulative archive
        "hv300": getattr(res, "hv300", None),  # feasible HV at exactly 300 HF calls
        "converged_at": res.converged_at,   # HF calls at which the convergence criterion was met
        "baseline": np.asarray(model.base["f"]),
        "init_hash": design_hash(res.X[:80]) if len(res.X) >= 80 else None,
        "extra": res.extra,
        "n_scen": model.n_scen,
    }
    with open(path, "wb") as fh:
        pickle.dump(payload, fh)
    if log:
        pd.DataFrame(log).assign(file=os.path.basename(path)).to_csv(
            os.path.join(RES, f"refit_{country}_{algo.replace('/', '-').replace(' ', '_').replace('(', '').replace(')', '')}_{seed}.csv"),
            index=False)
    return path


if __name__ == "__main__":
    if len(sys.argv) > 1:
        RUN_ALGOS = sys.argv[1:]
    force = os.environ.get("FORCE", "0") == "1"
    t0 = time.time()
    out = Parallel(n_jobs=int(os.environ.get("NJOBS", 6)), verbose=5)(
        delayed(run_one)(c, a, s, force) for c in COUNTRIES for a in RUN_ALGOS for s in SEEDS)
    print(f"completed {len(out)} runs in {time.time() - t0:.1f}s")

    # refit log of all US-MOEA / UQ-Ensemble runs, used for the ensemble-weight statistics
    files = sorted(f for f in os.listdir(RES) if f.startswith("refit_") and f.endswith(".csv"))
    if files:
        R = pd.concat([pd.read_csv(os.path.join(RES, f)) for f in files])
        R.to_csv(os.path.join(RES, "refit_log.csv"), index=False)
