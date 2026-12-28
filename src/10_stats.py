"""
10_stats.py
===========
Statistics of the optimiser comparison (R1-C6, Table 20 of the revised manuscript).

Design: 6 states x 5 seeds per algorithm (seeds are nested in states).
For US-MOEA (300 calls) versus each of eight baselines
    SAEA-RF, NSGA-II (converged), SMS-EMOA (converged), ParEGO (Matérn),
    EHVI-BO (Matérn), SAEA-GP (Matérn), RVEA, MOEA/D
on HV_rel (HV of the run divided by the best HV of the same state):

  d_cs   = HV_rel(US-MOEA) - HV_rel(baseline)
  dHV    = mean paired difference with a 95 % CI clustered by state (t with G-1 = 5 df)
  naive  = two-sided Wilcoxon signed-rank test over the 30 paired runs
  p_MM   = mixed model  d_cs = mu + b_c + e_cs,  b_c ~ N(0, tau^2)  (country random
           intercept); likelihood maximised over rho = tau^2 / s^2 by profile ML;
           Wald test on mu with 5 df, p-value boundary-corrected by half its value
           (Self & Liang, 1987); LRT p also reported
  p_perm = cluster sign-flip permutation over all 2^6 = 64 sign patterns of the
           six state means (exact)
  p_Holm = Holm adjustment of the country-level permutation p-values across the eight baselines

Also written: paired Wilcoxon tests of IGD+ (US-MOEA vs the nine other algorithms)
and Friedman tests of the indicator distributions across algorithms.
"""
import os
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from config import COUNTRIES
from optimizers import TUNED

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(RES, "stats")
os.makedirs(OUT, exist_ok=True)

BASELINES = [("SAEA-RF", "SAEA-RF"),
             ("NSGA-II", "NSGA-II"),
             ("SMS-EMOA", "SMS-EMOA"),
             ("ParEGO", TUNED["ParEGO"]),
             ("EHVI-BO", TUNED["EHVI-BO"]),
             ("SAEA-GP", TUNED["SAEA-GP"]),
             ("RVEA", "RVEA"),
             ("MOEA/D", "MOEA/D")]


def mixed_model(d):
    """Profile-ML fit of the country random-intercept model; returns rho_hat, logLik, mu, s2."""
    n_i = d.groupby("c").d.transform("size").values
    v = d.d.values

    def mll(rho):
        wgt = 1.0 / (1 + rho * n_i)
        mu = (wgt * v).sum() / wgt.sum()
        r = v - mu
        s2 = (wgt * r ** 2).sum() / len(d)
        ll = -0.5 * (len(d) * np.log(2 * np.pi * s2) + np.log(wgt).sum() + len(d))
        return ll, mu, s2

    rhos = np.concatenate([[0.0], np.logspace(-6, 2, 300)])
    L = [mll(r)[0] for r in rhos]
    ib = int(np.argmax(L))
    return rhos[ib], L, mll


def wilcoxon_p(v):
    v = np.asarray(v, float)
    if len(v) < 6 or not np.any(v != 0):
        return np.nan
    return float(stats.wilcoxon(v).pvalue)


def main():
    df = pd.read_csv(os.path.join(RES, "moo_metrics.csv"))
    tab = df.pivot_table(index=["country", "seed"], columns="algo", values="hv_rel")
    rows, praw, igd_rows = [], [], []
    if "US-MOEA" not in tab:
        raise SystemExit("results/moo_metrics.csv contains no US-MOEA runs")
    G = tab.reset_index()["country"].nunique()
    for short, algo in BASELINES:
        if algo not in tab.columns:
            print(f"[skip] {algo}: no runs in results/moo_metrics.csv")
            continue
        d = (tab["US-MOEA"] - tab[algo]).dropna().reset_index()
        d.columns = ["c", "seed", "d"]
        n = len(d)
        p_naive = wilcoxon_p(d.d.values)
        # cluster-robust CI
        mu = d.d.mean()
        vc = d.groupby("c").d.var(ddof=1).sum() / d.c.nunique() ** 2
        tq = stats.t.ppf(0.975, max(d.c.nunique() - 1, 1))
        lo = mu - tq * np.sqrt(vc)
        hi = mu + tq * np.sqrt(vc)
        # mixed model
        rho, L, mll = mixed_model(d)
        lr = 2 * (L[int(np.argmax(L))] - L[0])
        p_lrt = 0.5 * stats.chi2.sf(max(lr, 0), 1) + 0.5 * (lr <= 0)
        w = 1.0 / (1 + rho * d.groupby("c").d.transform("size").values)
        se = np.sqrt(mll(rho)[2] / w.sum())
        p_mm = 2 * stats.t.sf(abs(mll(rho)[1] / se), d.c.nunique() - 1)
        # cluster sign-flip permutation (exact)
        cm = d.groupby("c").d.mean()          # one value per state (states as clusters)
        signs = np.array(list(product([-1, 1], repeat=len(cm))))
        obs = cm.sum()
        p_perm = float(np.mean(np.abs((signs * cm.values).sum(1)) >= abs(obs) - 1e-12))
        rows.append(dict(baseline=short, runs=n, wins=int((d.d > 0).sum()), states_won=int((cm > 0).sum()),
                         dHV=mu, ci_lo=lo, ci_hi=hi, rho=rho, ICC=rho / (1 + rho),
                         p_naive=p_naive, p_mixedWald=p_mm, p_LRT=p_lrt, p_perm=p_perm,
                         baseline_mean=tab[algo].mean()))
        praw.append(p_naive)
        # IGD+ paired test
        if "igdplus" in df.columns:
            t2 = df.pivot_table(index=["country", "seed"], columns="algo", values="igdplus")
            dd = (t2["US-MOEA"] - t2[algo]).dropna()
            igd_rows.append(dict(algo=short, wins=int((dd < 0).sum()), n=len(dd),
                                 p=wilcoxon_p(dd.values)))
    R = pd.DataFrame(rows)
    R["p_Holm"] = multipletests(R.p_perm.fillna(1.0), method="holm")[1]
    R.to_csv(os.path.join(OUT, "table20_paired_tests.csv"), index=False)
    print(R.round(4).to_string())

    # IGD+ vs the remaining algorithms (RVEA, MOEA/D, SAEA-RF already listed)
    t2 = df.pivot_table(index=["country", "seed"], columns="algo", values="igdplus")
    for a in ["SAEA-RF", "NSGA-II", "SMS-EMOA", "ParEGO", "EHVI-BO", "SAEA-GP", "qNEHVI", "RVEA", "MOEA/D"]:
        if a not in t2.columns:
            continue
        dd = (t2["US-MOEA"] - t2[a]).dropna()
        igd_rows.append(dict(algo=a, wins=int((dd < 0).sum()), n=len(dd), p=wilcoxon_p(dd.values)))
    I = pd.DataFrame(igd_rows).drop_duplicates(subset="algo", keep="first")
    I.to_csv(os.path.join(OUT, "igdplus_paired_tests.csv"), index=False)
    print(I.round(4).to_string())

    # Friedman tests across algorithms on the per-state mean indicators
    fr = []
    for col in ["hv_rel", "igdplus", "gd"]:
        M = df.groupby(["country", "algo"])[col].mean().unstack()
        M = M.dropna(axis=1)
        if M.shape[1] < 3 or M.shape[0] < 3:
            print(f"[skip] Friedman test on {col}: needs >= 3 algorithms and >= 3 states")
            continue
        fr.append(dict(indicator=col, chi2=stats.friedmanchisquare(*[M[c].values for c in M]).statistic,
                       p=stats.friedmanchisquare(*[M[c].values for c in M]).pvalue, k=M.shape[1], blocks=M.shape[0]))
    pd.DataFrame(fr).to_csv(os.path.join(OUT, "friedman_indicators.csv"), index=False)
    print(pd.DataFrame(fr).round(4).to_string())

    # At an equal 300-evaluation budget: US-MOEA vs each direct MOEA (HV@300)
    eq = []
    for a in ["NSGA-II", "SMS-EMOA", "RVEA", "MOEA/D"]:
        t3 = df.pivot_table(index=["country", "seed"], columns="algo", values="hv300_rel")
        if a not in t3.columns or "US-MOEA" not in t3.columns:
            continue
        dd = (t3["US-MOEA"] - t3[a]).dropna()
        eq.append(dict(algo=a, dHV300=dd.mean(), wins=int((dd > 0).sum()), n=len(dd),
                       p=wilcoxon_p(dd.values)))
    E = pd.DataFrame(eq)
    E.to_csv(os.path.join(OUT, "equal_budget_300_tests.csv"), index=False)
    print(E.round(4).to_string())


if __name__ == "__main__":
    main()
