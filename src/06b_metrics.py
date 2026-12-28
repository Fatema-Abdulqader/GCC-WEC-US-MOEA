"""
06b_metrics.py
==============
Compute the indicators of every stored archive on a common, feasible-only basis.

REVISION -- see CHANGES.md, item R1-C5 (and R1-C2 for HV@300)
  * Objectives are baseline-normalised; every indicator uses feasible designs only
    (g(x) <= 0 for all four constraints).
  * Per-state reference front: non-dominated union of the final feasible fronts of
    ALL runs of that state (every algorithm, every seed, including the Matérn-tuned
    variants), clipped to the hypervolume box (< REF).  This removes the unit
    mismatch of the original IGD (cost in billion USD vs CO2 in Mt vs water in km^3)
    that made IGD dominated by the largest coordinate.
  * Indicators: HV (fixed reference point REF), HV@300 (from the same run, R1-C2),
    additive IGD+ (weakly Pareto-compliant), GD (Euclidean) and Schott spacing
    (front-normalised L1, as in pymoo).  HV_rel = HV / best HV of the state.
  * Feasible (%) is the share of feasible designs in the returned set.
"""
import glob
import os
import pickle

import numpy as np
import pandas as pd

from config import REF
from optimizers import gd, hypervolume, igd_plus, nd_front, spacing

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results", "moo"))
OUT = os.path.abspath(os.path.join(HERE, "..", "results"))


def final_front(rec):
    F = rec["F"][rec["feas"]]
    if len(F) == 0:
        return np.empty((0, 3))
    F = F[np.all(F < REF, axis=1)]
    if len(F) == 0:
        return np.empty((0, 3))
    return F[nd_front(F)]


records = []
for path in sorted(glob.glob(os.path.join(RES, "*.pkl"))):
    with open(path, "rb") as fh:
        r = pickle.load(fh)
    b = np.asarray(r["baseline"], float)
    F = r["F"] / b
    G = r["G"]
    feas = np.all(G <= 0, axis=1)
    records.append({"country": r["country"], "algo": r["algo"], "seed": r["seed"],
                    "n_eval": r["n_eval"], "runtime": r["runtime"],
                    "hv300": r.get("hv300"), "converged_at": r.get("converged_at"),
                    "init_hash": r.get("init_hash"),
                    "feas_rate": float(feas.mean()),
                    "F": F, "G": G, "feas": feas, "X": r["X"], "b": b,
                    "history": r.get("history", [])})

df = pd.DataFrame([{k: v for k, v in rec.items() if k not in ("F", "G", "feas", "X", "b", "history")}
                   for rec in records])

# ---- per-state reference front (feasible non-dominated union, clipped to the HV box)
ref_fronts = {}
for c in df.country.unique():
    pts = [final_front(rec) for rec in records if rec["country"] == c]
    valid = [p for p in pts if len(p)]
    U = np.vstack(valid) if valid else np.empty((0, 3))
    U = U[nd_front(U)]
    ref_fronts[c] = U

for i, rec in enumerate(records):
    c = rec["country"]
    nd = final_front(rec)
    df.loc[i, "hv"] = hypervolume(nd, REF)
    if len(nd) == 0:                       # no feasible design in this run
        df.loc[i, "igdplus"] = np.nan
        df.loc[i, "gd"] = np.nan
        df.loc[i, "spacing"] = np.nan
    else:
        df.loc[i, "igdplus"] = igd_plus(nd, ref_fronts[c])
        df.loc[i, "gd"] = gd(nd, ref_fronts[c])
        df.loc[i, "spacing"] = spacing(nd)
    df.loc[i, "n_nd"] = len(nd)

# ---- HV relative to the best front of the same state
best = df.groupby("country").hv.max()
df["hv_rel"] = df.hv / df.country.map(best)
df["hv300_rel"] = df.hv300 / df.country.map(best)

# ---- sanity check of the common initial design (R1-C4)
SA = ~df.algo.isin(["NSGA-II", "MOEA/D", "SMS-EMOA", "RVEA"])
g = df[SA].dropna(subset=["init_hash"]).groupby(["country", "seed"]).init_hash.nunique()
print(f"common initial design (R1-C4): {int((g == 1).sum())} of {len(g)} state-seed runs share "
      "one 80-design Latin hypercube across all 300-call methods")

cols = ["hv_rel", "hv300_rel", "igdplus", "gd", "spacing", "runtime", "n_eval", "feas_rate", "converged_at"]
print(df.groupby("algo")[cols].mean().sort_values("hv_rel", ascending=False).round(4).to_string())
print("reference-front sizes:", {c: len(v) for c, v in ref_fronts.items()})

# Persist downstream inputs.
os.makedirs(OUT, exist_ok=True)
df.to_csv(os.path.join(OUT, "moo_metrics.csv"), index=False)
with open(os.path.join(OUT, "moo_fronts.pkl"), "wb") as fh:
    pickle.dump({"records": records, "ref_fronts": ref_fronts}, fh)
