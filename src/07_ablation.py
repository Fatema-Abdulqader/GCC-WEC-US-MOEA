"""
07_ablation.py
==============
Hyperparameter ablation for US-MOEA. One factor is varied at a time around the
default configuration (M = 3, q = 10, refit every 20 evaluations, lambda = 0.5,
n0 = 80, alpha = 0.10) on two contrasting states (Saudi Arabia and Qatar),
three seeds each: 32 configurations, 192 runs (manuscript Section 4.x).

REVISION -- see CHANGES.md
  * total budget 150 HF calls for every configuration (n_iter = (150 - n0) / q),
    as stated in the revised text;
  * US-MOEA now follows Algorithm 1 (bounded lambda rule with lam_max = 2,
    refit cadence, floor(q/3) random-LHS replacement, six-draw MC-EHVI);
  * hypervolume is feasible-only w.r.t. the fixed normalised reference point REF;
  * held-out calibration is measured on the penalised, normalised response that
    the optimiser actually screens (relative RMSE = RMSE / mean |y|);
  * HV_rel (ratio to the default configuration in the same state) is computed in
    11_tables.py.
"""
import os
import pickle
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

from config import ABL_BASE, ABL_BUDGET, ABL_COUNTRIES, ABL_SEEDS, REF
from nexus_model import NexusModel
from optimizers import PenalizedProblem, _normalised_penalised, fit_surrogates, hypervolume, nd_front, us_moea
from surrogates import design_matrix, lhs

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(RES, "ablation")
os.makedirs(OUT, exist_ok=True)

# quick tests: N_STATES=1 N_SEEDS=1 N_CONF=4 python 07_ablation.py
COUNTRIES = ABL_COUNTRIES[:int(os.environ.get("N_STATES", len(ABL_COUNTRIES)))]
SEEDS = ABL_SEEDS[:int(os.environ.get("N_SEEDS", len(ABL_SEEDS)))]
BASE = dict(ABL_BASE)
FACTORS = {
    "Ensemble size M": ("members", [1, 3, 5, 7, 9]),
    "Infill batch q": ("q", [5, 10, 20, 40]),
    "Retraining cadence": ("retrain_every", [10, 20, 40, 60]),
    "Uncertainty penalty lambda": ("lam", [0.0, 0.25, 0.5, 1.0, 1.5]),
    "Initial design n0": ("n_init", [20, 40, 60, 80, 100]),
    "Surrogate family": ("model_name", ["GP", "RF", "XGBoost", "MLP", "UQ-Ensemble"]),
    "Conformal level alpha": ("alpha", [0.05, 0.10, 0.20]),
}


def configs():
    out = [("default", dict(BASE))]
    for fname, (key, levels) in FACTORS.items():
        for lv in levels:
            cfg = dict(BASE)
            cfg[key] = lv
            out.append((f"{fname}={lv}", cfg))
    return out


def heldout_metrics(model, res, country):
    """Coverage of the 90 % conformal interval and relative RMSE of the posterior mean,
    on 40 never-evaluated LHS designs through the penalised, normalised simulator."""
    prob = PenalizedProblem(model, penalty=50.0)
    Xte_raw = lhs(40, 8, seed=999)
    Fpen, Gte = prob(Xte_raw)
    b = np.asarray(model.base["f"])
    Xte = design_matrix(Xte_raw, country)
    kw = {k: v for k, v in res["cfg"].items() if k in ("members", "conformal_alpha")}
    ms = fit_surrogates(res["X"], _normalised_penalised(res["F"], res["G"], b, 50.0),
                        res["cfg"].get("model_name", "UQ-Ensemble"), seed=7, **kw)
    cov, rel = [], []
    for k in range(3):
        y = _normalised_penalised(Fpen, Gte, b, prob.penalty)[:, k]
        mu, sd = ms[k].predict(Xte, return_std=True)
        z = norm.ppf(0.95)
        cov.append(np.mean((y >= mu - z * sd) & (y <= mu + z * sd)))
        rel.append(np.sqrt(np.mean((y - mu) ** 2)) / max(np.mean(np.abs(y)), 1e-12))
    return float(np.mean(cov)), float(np.mean(rel))


def run_one(country, cname, cfg, seed):
    path = os.path.join(OUT, f"{country}_{cname.replace('=', '-').replace(' ', '_')}_{seed}.pkl")
    if os.path.exists(path):
        return path
    t0 = time.time()
    model = NexusModel(country, n_scen=8, seed=seed)
    prob = PenalizedProblem(model, penalty=50.0)
    kw = dict(cfg)
    n_iter = int(np.ceil((ABL_BUDGET - kw["n_init"]) / kw["q"]))
    res = us_moea(prob, n_iter=n_iter, seed=seed, members=kw["members"], q=kw["q"],
                  retrain_every=kw["retrain_every"], lam=kw["lam"], lam_max=kw.get("lam_max", 2.0),
                  n_init=kw["n_init"], conformal_alpha=kw["alpha"], model_name=kw["model_name"], budget=ABL_BUDGET)
    b = model.base["f"]
    F = res.F / b
    feas = np.all(res.G <= 0, axis=1)
    nd = F[feas][nd_front(F[feas])] if feas.any() else np.empty((0, 3))
    nd = nd[np.all(nd < REF, axis=1)] if len(nd) else nd
    rec = {"X": res.X, "F": res.F, "G": res.G, "cfg": {"members": kw["members"],
                                                     "conformal_alpha": kw["alpha"],
                                                     "model_name": kw["model_name"]}}
    try:
        cov, rmse_rel = heldout_metrics(model, rec, country)
    except Exception as exc:  # pragma: no cover
        print("held-out metrics failed:", cname, exc)
        cov, rmse_rel = np.nan, np.nan
    payload = {"country": country, "config": cname, "seed": seed, "hv": hypervolume(nd, REF) if len(nd) else 0.0,
               "n_nd": len(nd), "coverage": cov, "rmse_rel": rmse_rel,
               "runtime": time.time() - t0, "n_eval": res.n_eval,
               "feas_rate": float(feas.mean()), "nd": nd, "cfg": cfg}
    with open(path, "wb") as fh:
        pickle.dump(payload, fh)
    return path


if __name__ == "__main__":
    cfgs = configs()[:int(os.environ.get("N_CONF", 32))]
    print(f"{len(cfgs)} configurations")
    t0 = time.time()
    Parallel(n_jobs=int(os.environ.get("NJOBS", 6)), verbose=5)(
        delayed(run_one)(c, name, cfg, s) for name, cfg in cfgs for c in COUNTRIES for s in SEEDS)
    rows = []
    for f in sorted(os.listdir(OUT)):
        if not f.endswith(".pkl"):
            continue
        with open(os.path.join(OUT, f), "rb") as fh:
            r = pickle.load(fh)
        rows.append({k: v for k, v in r.items() if k not in ("nd", "cfg")})
    pd.DataFrame(rows).to_csv(os.path.join(RES, "ablation_results.csv"), index=False)
    print(f"done in {time.time() - t0:.0f}s")
