"""
07b_ablation_metrics.py
=======================
Recompute the held-out calibration metrics of the ablation runs from the stored
archives (X, F, G), and express the RMSE relative to the magnitude of the
penalised response, which is the quantity the optimiser actually screens.

07_ablation.py already stores both columns (coverage, rmse_rel); this script
recomputes them from the archives if the ablation outputs were produced by an
older version of the code.  The script is deterministic: the optimiser archives
and the scenario sets are reproduced from the country and the seed.

REVISION -- see CHANGES.md: fit_surrogates() now takes the ensemble size
(members) and the conformal level (conformal_alpha); the other ablation factors
(q, retrain_every, lam, n_init) are not surrogate hyperparameters and are no
longer passed to the fit.
"""
import os
import pickle

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from nexus_model import NexusModel
from optimizers import PenalizedProblem, _normalised_penalised, fit_surrogates
from surrogates import design_matrix, lhs, norm

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(RES, "ablation")
PENALTY = 50.0
FIT_KEYS = ("members", "conformal_alpha")


def one(path):
    with open(path, "rb") as fh:
        r = pickle.load(fh)
    cfg = r["cfg"]
    country, seed = r["country"], r["seed"]
    model = NexusModel(country, n_scen=8, seed=seed)
    prob = PenalizedProblem(model, penalty=PENALTY)
    Xte_raw = lhs(40, 8, seed=999)
    Fpen, Gte = prob(Xte_raw)
    b = np.asarray(model.base["f"])
    Xte = design_matrix(Xte_raw, country)
    kw = {k: v for k, v in cfg.items() if k in FIT_KEYS}
    ms = fit_surrogates(r["X"], _normalised_penalised(r["F"], r["G"], b, PENALTY),
                        cfg.get("model_name", "UQ-Ensemble"), seed=7, **kw)
    cov, rel = [], []
    for k in range(3):
        y = _normalised_penalised(Fpen, Gte, b, prob.penalty)[:, k]
        mu, sd = ms[k].predict(Xte, return_std=True)
        lo, hi = mu - norm.ppf(0.95) * sd, mu + norm.ppf(0.95) * sd
        cov.append(np.mean((y >= lo) & (y <= hi)))
        rel.append(np.sqrt(np.mean((y - mu) ** 2)) / max(np.mean(np.abs(y)), 1e-12))
    return dict(country=country, config=r["config"], seed=seed,
                coverage=float(np.mean(cov)), rmse_rel=float(np.mean(rel)))


if __name__ == "__main__":
    files = [os.path.join(OUT, f) for f in os.listdir(OUT) if f.endswith(".pkl")]
    rows = Parallel(n_jobs=6, verbose=5)(delayed(one)(f) for f in files)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "ablation_metrics.csv"), index=False)
    print(df.groupby("config")[["coverage", "rmse_rel"]].mean().round(3).to_string())
    print("done")
