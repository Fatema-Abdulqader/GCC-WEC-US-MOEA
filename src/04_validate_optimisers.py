"""
04_validate_optimisers.py
=========================
Validation of the in-house optimisers against the public pymoo implementations
(Table 6 of the revised manuscript, R1-C4).

Benchmarks: ZDT1-ZDT4 (2 objectives), DTLZ1-DTLZ2 (3 objectives); 8 variables;
25,000 evaluations; 30 seeds.  Reported: median IGD (pymoo IGD indicator) of the
in-house NSGA-II, SMS-EMOA, RVEA and MOEA/D and of the corresponding pymoo
algorithms, against the analytical Pareto front (pymoo default sampling).

Usage:  python 04_validate_optimisers.py [n_seeds]
Requires pymoo >= 0.6.
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import REF
from optimizers import moead, nsga2, rvea, sms_emoa

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
os.makedirs(RES, exist_ok=True)
N_EVAL = int(os.environ.get("N_EVAL", 25000))   # override for quick tests, e.g. N_EVAL=3000


def benchmark(name):
    from pymoo.problems import get_problem
    return get_problem(name, n_var=8)


class _Wrapped:
    """Adapter of a pymoo problem to the in-house algorithm interface."""

    def __init__(self, prob):
        self.p = prob
        self.n_eval = 0
        self.penalty = 0.0
        self.base = np.ones(prob.n_obj)
        self.track = False          # no HV bookkeeping on 25,000-evaluation benchmarks

    def __call__(self, X):
        # the in-house optimisers search [0, 1]^n: map it to the problem bounds
        xl, xu = np.asarray(self.p.xl, float), np.asarray(self.p.xu, float)
        out = self.p.evaluate(xl + np.atleast_2d(X) * (xu - xl), return_values_of=["F"])
        self.n_eval += len(X)
        F = np.asarray(out["F"] if isinstance(out, dict) else out, float)
        return F, np.zeros((len(F), 1))


INHOUSE = {"NSGA-II": nsga2, "SMS-EMOA": sms_emoa, "RVEA": rvea, "MOEA/D": moead}


def run_inhouse(args):
    pname, algo, seed = args
    prob = _Wrapped(benchmark(pname))
    kw = {"m": prob.p.n_obj} if algo in ("RVEA", "MOEA/D") else {}
    res = INHOUSE[algo](prob, seed=seed, converge=False, cap=N_EVAL, **kw)
    return {"problem": pname, "algo": algo, "impl": "in-house", "seed": seed, "F": res.F}


def run_pymoo(args):
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.rvea import RVEA
    from pymoo.algorithms.moo.sms import SMSEMOA
    from pymoo.optimize import minimize
    from pymoo.util.ref_dirs import get_reference_directions
    pname, algo, seed = args
    prob = benchmark(pname)
    rd = get_reference_directions("das-dennis", prob.n_obj, n_partitions=12)
    alg = {"NSGA-II": lambda: NSGA2(pop_size=100),
           "SMS-EMOA": lambda: SMSEMOA(pop_size=100),
           "RVEA": lambda: RVEA(ref_dirs=rd),
           "MOEA/D": lambda: MOEAD(ref_dirs=rd, n_neighbors=min(15, len(rd) - 1))}[algo]()
    res = minimize(prob, alg, ("n_eval", N_EVAL), seed=seed, verbose=False)
    return {"problem": pname, "algo": algo, "impl": "pymoo", "seed": seed, "F": res.F}


def igd(F, problem):
    from pymoo.indicators.igd import IGD
    pf = problem.pareto_front()          # analytical front (pymoo default 100 points)
    ind = IGD(pf)
    return float(ind(np.asarray(F)))


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    problems = ["ZDT1", "ZDT2", "ZDT3", "ZDT4", "DTLZ1", "DTLZ2"]
    jobs = [(p, a, s) for p in problems for a in INHOUSE for s in range(n_seeds)]
    out = Parallel(n_jobs=int(os.environ.get("NJOBS", 6)), verbose=5)(
        delayed(run_inhouse)(j) for j in jobs)
    out += Parallel(n_jobs=int(os.environ.get("NJOBS", 6)), verbose=5)(
        delayed(run_pymoo)(j) for j in jobs)
    rows = [{"problem": r["problem"], "algo": r["algo"], "impl": r["impl"], "seed": r["seed"],
             "IGD": igd(r["F"], benchmark(r["problem"]))} for r in out]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "optimiser_validation.csv"), index=False)
    med = df.pivot_table(index="problem", columns=["algo", "impl"], values="IGD", aggfunc="median")
    print(med.round(4).to_string())
