"""
05b_learners.py
===============
Base learners, an equal-weight average and the NNLS stack on held-out designs
(Table 29 of the revised manuscript, R1-C8 "why the heterogeneous ensemble works").

Protocol: 6 states x 5 seeds x training sizes {80, 300}.  Designs are drawn by
Latin hypercube (600 per state and seed); 120 designs are always held out for
testing and the remaining (600 - n - 120) designs form the calibration set used
to estimate the NNLS weights, the equal-weight average and the per-learner
split-conformal 90 % intervals.  Members: random forest (150 trees,
max_features 0.5), XGBoost (200 trees, depth 6, lr 0.05, subsample 0.9) and a
neural network (96-48, early stopping), i.e. exactly the members of US-MOEA.

Reported per objective on the 120 held-out designs:
  rel RMSE = RMSE / s.d.(test), R2, Spearman rho, 90 % coverage (split conformal
  on the calibration set), relative 90 % interval width (2 q / s.d.(test)), bias,
  far / near error (relative RMSE on the sparsest / densest fifth of the test
  designs by distance to the training set), Spearman correlation between the
  stack's member spread and its absolute error, and the Spearman correlations
  between member errors.
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import nnls
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

from config import COUNTRIES as _COUNTRIES, SEEDS as _SEEDS

# quick tests: N_STATES=2 N_SEEDS=1 python 05b_learners.py
COUNTRIES = _COUNTRIES[:int(os.environ.get("N_STATES", len(_COUNTRIES)))]
SEEDS = _SEEDS[:int(os.environ.get("N_SEEDS", len(_SEEDS)))]
from surrogates import design_matrix, lhs

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
SIZES = [80, 300]
MEMBERS = ["RF", "XGB", "NN"]


def members(Xtr, y, seed):
    from xgboost import XGBRegressor
    return {"RF": RandomForestRegressor(150, max_features=0.5, random_state=seed, n_jobs=1).fit(Xtr, y),
            "XGB": XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.9,
                                tree_method="hist", random_state=seed, n_jobs=1).fit(Xtr, y),
            "NN": MLPRegressor(hidden_layer_sizes=(96, 48), max_iter=500, random_state=seed,
                               early_stopping=True, validation_fraction=0.15).fit(Xtr, y)}


def run(args):
    from nexus_model import NexusModel
    c, n, seed = args
    rng = np.random.default_rng(seed)
    model = NexusModel(c, n_scen=8, seed=seed)
    b = model.base["f"]
    X = design_matrix(lhs(600, 8, seed=1000 + 31 * (COUNTRIES.index(c) + 1) + seed), c)
    Y = model.evaluate_batch(X[:, :8])[0] / b
    idx = rng.permutation(600)
    tr, te, cal = idx[:n], idx[480:600], idx[n:480]
    rows = []
    for k, name in enumerate(["cost", "co2", "water"]):
        ymu, ysd = Y[tr, k].mean(), Y[tr, k].std() + 1e-9
        y = (Y[:, k] - ymu) / ysd
        t0 = time.time()
        ms = members(X[tr], y[tr], seed)
        tfit = time.time() - t0
        Pte = {m: f.predict(X[te]) for m, f in ms.items()}
        Pca = {m: f.predict(X[cal]) for m, f in ms.items()}
        A = np.column_stack([Pca[m] for m in MEMBERS])
        wt, _ = nnls(A, y[cal])
        wt = wt / wt.sum() if wt.sum() > 0 else np.ones(3) / 3
        Ate = np.column_stack([Pte[m] for m in MEMBERS])
        preds = {m: Pte[m] for m in MEMBERS}
        preds["STACK"] = Ate @ wt
        preds["AVG"] = Ate.mean(1)
        Pcal = {"STACK": A @ wt, "AVG": A.mean(1), **Pca}
        sd_te = y[te].std() + 1e-9
        d_tr = cdist(X[te], X[tr]).min(1)
        disc = np.sqrt((Ate - preds["STACK"][:, None]) ** 2 @ wt)
        for m, p in preds.items():
            r_cal = np.abs(Pcal[m] - y[cal])
            q = np.quantile(r_cal, 0.9) if len(r_cal) > 2 else np.quantile(np.abs(p - y[te]), 0.9)
            err = p - y[te]
            rows.append(dict(c=c, seed=seed, n=n, obj=name, member=m,
                             rel_rmse=np.sqrt(np.mean(err ** 2)) / sd_te,
                             r2=1 - np.sum(err ** 2) / np.sum((y[te] - y[te].mean()) ** 2),
                             rho=spearmanr(p, y[te]).correlation,
                             cov90=float((np.abs(err) <= q).mean()), width90=float(2 * q / sd_te),
                             bias=float(err.mean()),
                             disc_rho=spearmanr(disc, np.abs(preds["STACK"] - y[te])).correlation if m == "STACK" else np.nan,
                             far_err=np.sqrt(np.mean(err[d_tr >= np.quantile(d_tr, 0.8)] ** 2)) / sd_te,
                             near_err=np.sqrt(np.mean(err[d_tr < np.quantile(d_tr, 0.2)] ** 2)) / sd_te,
                             w_RF=wt[0], w_XGB=wt[1], w_NN=wt[2],
                             tfit=tfit if m == "RF" else np.nan))
        e = {m: (Pte[m] - y[te]) for m in MEMBERS}
        for a, bb in [("RF", "XGB"), ("RF", "NN"), ("XGB", "NN")]:
            rows.append(dict(c=c, seed=seed, n=n, obj=name, member=f"ERRCORR_{a}_{bb}",
                             rho=spearmanr(e[a], e[bb]).correlation))
    return rows


if __name__ == "__main__":
    jobs = [(c, n, s) for c in COUNTRIES for n in SIZES for s in SEEDS]
    out = Parallel(n_jobs=int(os.environ.get("NJOBS", 6)), verbose=5)(delayed(run)(j) for j in jobs)
    d = pd.DataFrame([r for rr in out for r in rr])
    d.to_csv(os.path.join(RES, "learners.csv"), index=False)
    g = (d[~d.member.str.startswith("ERR")].groupby(["n", "member"])
         [["rel_rmse", "r2", "rho", "cov90", "width90", "bias", "far_err", "near_err"]].mean().round(3))
    print(g.to_string())
    print(d[d.member.str.startswith("ERR")].groupby(["n", "member"]).rho.mean().round(3).to_string())
    print("weights:", d[d.member == "STACK"].groupby("n")[["w_RF", "w_XGB", "w_NN"]].mean().round(3).to_string())
    print("disc_rho:", d[d.member == "STACK"].groupby("n").disc_rho.mean().round(3).to_dict())
