"""
05_regression.py
================
Surrogate regression benchmark: eight surrogates x three objectives (480 training
designs, 120 held-out designs; 20 test designs per state), including accuracy,
residual diagnostics, uncertainty calibration, learning curves, permutation
importance and design-level paired tests.

REVISION -- see CHANGES.md
  R1-C3  The GP baselines are reported with their kernel: "GP (RBF)" (fixed length
         scale 1, no tuning -- the original default) and "GP (Matérn)" (Matérn 5/2
         ARD + WhiteKernel, marginal likelihood maximised at every fit).
         LightGBM is added as a seventh baseline.
  R1-C6  The Diebold-Mariano test (a time-series test, not applicable to i.i.d.
         held-out designs) is replaced by a paired Wilcoxon signed-rank test on the
         absolute errors of the 120 held-out designs for each baseline x objective
         (7 x 3 = 21 comparisons), Holm-adjusted across the 21 comparisons, and a
         Friedman test across all eight models per objective.
  R1-C7  Calibration is reported by model and by objective at the 90 % and 95 %
         nominal levels (PICP, MPIW, CRPS, NLL); the 90 % nominal level is plotted
         as a dashed line (Fig. 8).  The stack's intervals are split-conformal,
         mu +/- q-hat * sigma, with q-hat estimated on a calibration half disjoint
         from the NNLS weights; on calibration sets of this size they are mildly
         conservative (8.1 percentage points above nominal at the 90 % level),
         which is reported as such.
  R1-C8  Ensemble weights are NNLS; in the offline experiment they are estimated on
         in-sample member predictions (as in the manuscript, where they collapse
         onto XGBoost for water), with split-conformal correction.
  * SHAP (TreeExplainer) is replaced by permutation importance (Fig. 9).
  * Seeds are derived from the country index (not Python's salted hash()), so the
         datasets are identical across runs (determinism, R1-C4).
"""
import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from nexus_model import NexusModel
from surrogates import (MODEL_NAMES, LABELS, breusch_pagan, crps_normal, design_matrix,
                        durbin_watson, get_model, jarque_bera, lhs, mpiw, permutation_importance,
                        picp, regression_metrics)

warnings.filterwarnings("ignore")
from config import COUNTRIES as _COUNTRIES
COUNTRIES = _COUNTRIES[:int(os.environ.get("N_STATES", len(_COUNTRIES)))]  # quick tests: N_STATES=2
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
os.makedirs(RES, exist_ok=True)
OBJ = ["Cost", "CO$_2$", "Water"]
OBJ_KEY = ["Cost", "CO$_2$", "Water"]
BASELINES = [m for m in MODEL_NAMES if m != "UQ-Ensemble"]
UQ_KW = dict(in_sample_weights=True)     # offline regression experiment (R1-C8)


def build(seed=7, n_train=80, n_test=20):
    models = {c: NexusModel(c, n_scen=8, seed=seed) for c in COUNTRIES}
    Xtr, Ytr, Xte, Yte, iso_tr, iso_te = [], [], [], [], [], []
    for ci, c in enumerate(COUNTRIES):
        m = models[c]
        b = m.base["f"]
        Xtr.append(design_matrix(lhs(n_train, 8, seed=seed + 97 * (ci + 1)), c))
        Ftr, _ = m.evaluate_batch(Xtr[-1][:, :8])
        Ytr.append(Ftr / b)
        Xte.append(design_matrix(lhs(n_test, 8, seed=seed + 13 + 97 * (ci + 1)), c))
        Fte, _ = m.evaluate_batch(Xte[-1][:, :8])
        Yte.append(Fte / b)
        iso_tr += [c] * n_train
        iso_te += [c] * n_test
    return (np.vstack(Xtr), np.vstack(Ytr), np.vstack(Xte), np.vstack(Yte),
            np.array(iso_tr), np.array(iso_te), models)


def fit_model(name, X, y, seed=11, **kw):
    return get_model(name, seed, **kw).fit(X, y)


def _kw(name):
    return dict(UQ_KW) if name == "UQ-Ensemble" else {}


def main():
    Xtr, Ytr, Xte, Yte, iso_tr, iso_te, models = build()
    print("regression dataset", Xtr.shape, Xte.shape)

    # ---------------------------------------------------------------- accuracy
    rows, preds, fits = [], {}, {}
    for j, oname in enumerate(OBJ):
        preds[oname] = {}
        for name in MODEL_NAMES:
            t0 = time.time()
            kw = dict(UQ_KW) if name == "UQ-Ensemble" else {}
            m = fit_model(name, Xtr, Ytr[:, j], **kw)
            dt = time.time() - t0
            ptr, pte = m.predict(Xtr), m.predict(Xte)
            rtr = regression_metrics(Ytr[:, j], ptr)
            rte = regression_metrics(Yte[:, j], pte)
            rows.append({"objective": oname, "model": name, "label": LABELS[name],
                         **{f"train_{k}": v for k, v in rtr.items()},
                         **{f"test_{k}": v for k, v in rte.items()},
                         "fit_time_s": dt})
            preds[oname][name] = pte
            fits[(oname, name)] = m
            print(f"{oname:6s} {name:10s} R2={rte['R2']:.4f} RMSE={rte['RMSE']:.4f} t={dt:.2f}s")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "regression_metrics.csv"), index=False)

    # stack diagnostics: member weights (in-sample NNLS), member-error correlations,
    # disagreement-error correlation
    diag_stack = []
    for j, oname in enumerate(OBJ):
        m = fits[(oname, "UQ-Ensemble")]
        e = {n: Yte[:, j] - mm.predict(Xte) for n, mm in zip(["XGB", "RF", "NN"], m.members)}
        mu, sd = m.predict(Xte, return_std=True)
        rho_fe = stats.spearmanr(sd, np.abs(Yte[:, j] - mu))
        diag_stack.append({"objective": oname, "w_XGB": m.w[0], "w_RF": m.w[1], "w_NN": m.w[2],
                           "rho_err_RF_XGB": stats.spearmanr(e["RF"], e["XGB"]).correlation,
                           "rho_err_RF_NN": stats.spearmanr(e["RF"], e["NN"]).correlation,
                           "rho_err_XGB_NN": stats.spearmanr(e["XGB"], e["NN"]).correlation,
                           "spearman_sd_abserr": rho_fe[0], "p_sd_abserr": rho_fe[1],
                           "conformal_q": m.q, "resid_std_C2": m.resid_std})
    pd.DataFrame(diag_stack).to_csv(os.path.join(RES, "ensemble_diagnostics.csv"), index=False)

    # ---------------------------------------------------------------- residual diagnostics
    diag = []
    for j, oname in enumerate(OBJ):
        res = Yte[:, j] - preds[oname]["UQ-Ensemble"]
        dw = durbin_watson(res)
        bp, bpp = breusch_pagan(res, Xte[:, :8])
        jb, jbp = jarque_bera(res)
        diag.append({"objective": oname, "durbin_watson": dw, "bp_stat": bp, "bp_p": bpp,
                     "jb_stat": jb, "jb_p": jbp, "resid_mean": res.mean(),
                     "resid_std": res.std(), "skewness": float(pd.Series(res).skew()),
                     "kurtosis": float(pd.Series(res).kurtosis())})
    pd.DataFrame(diag).to_csv(os.path.join(RES, "regression_diagnostics.csv"), index=False)

    # ---------------------------------------------------------------- calibration (R1-C7)
    cal = []
    for name in ["GP-RBF", "RF", "MLP", "UQ-Ensemble"]:
        for j, oname in enumerate(OBJ):
            m = fits[(oname, name)]
            mu, sd = m.predict(Xte, return_std=True)
            for alpha in [0.10, 0.05]:
                z = norm.ppf(1 - alpha / 2)
                lo, hi = mu - z * sd, mu + z * sd
                cal.append({"model": name, "label": LABELS[name], "objective": oname, "level": 1 - alpha,
                            "PICP": picp(Yte[:, j], lo, hi), "MPIW": mpiw(lo, hi),
                            "CRPS": crps_normal(Yte[:, j], mu, sd),
                            "NLL": float(np.mean(-norm.logpdf(Yte[:, j], mu, np.clip(sd, 1e-6, None))))})
            if name == "UQ-Ensemble":       # the pure split-conformal interval (mu +/- q-hat sigma)
                _, clo, chi = m.interval(Xte)
                cal[-2]["PICP_conformal"] = picp(Yte[:, j], clo, chi)
    C = pd.DataFrame(cal)
    C.to_csv(os.path.join(RES, "regression_calibration.csv"), index=False)
    uq90 = C[(C.model == "UQ-Ensemble") & (C.level == 0.9)]
    print(f"UQ-Ensemble coverage at 90 %: {uq90.PICP.mean():.3f} "
          f"(conservative by {(uq90.PICP.mean() - 0.9) * 100:.1f} pp)")

    # ---------------------------------------------------------------- learning curves
    curve = []
    rng = np.random.default_rng(3)
    for n in [30, 60, 120, 240, 480]:
        if n > len(Xtr):
            continue
        for rep in range(3):
            idx = rng.choice(len(Xtr), n, replace=False)
            for name in MODEL_NAMES:
                r2s = []
                for j in range(3):
                    kw = dict(UQ_KW) if name == "UQ-Ensemble" else {}
                    m = fit_model(name, Xtr[idx], Ytr[idx, j], seed=rep, **kw)
                    r2s.append(regression_metrics(Yte[:, j], m.predict(Xte))["R2"])
                curve.append({"n_train": n, "rep": rep, "model": name, "R2": float(np.mean(r2s))})
        print("learning curve n =", n)
    pd.DataFrame(curve).to_csv(os.path.join(RES, "regression_learning_curve.csv"), index=False)

    # ---------------------------------------------------------------- paired tests (R1-C6, Table 4)
    tests, pv, fried = [], [], []
    for j, oname in enumerate(OBJ):
        eu = np.abs(Yte[:, j] - preds[oname]["UQ-Ensemble"])
        for name in BASELINES:
            eb = np.abs(Yte[:, j] - preds[oname][name])
            p = stats.wilcoxon(eu, eb).pvalue if np.any(eu != eb) else 1.0
            tests.append({"objective": oname, "baseline": LABELS[name], "n": len(eu),
                          "wins": int((eu < eb).sum()), "median_diff": float(np.median(eb - eu)), "p": p})
            pv.append(p)
        A = np.abs(np.array([Yte[:, j] for _ in MODEL_NAMES]) - np.array([preds[oname][n] for n in MODEL_NAMES]))
        fr = stats.friedmanchisquare(*A)
        fried.append({"objective": oname, "chi2": fr.statistic, "p": fr.pvalue, "k": len(MODEL_NAMES),
                      "N": A.shape[1]})
    T = pd.DataFrame(tests)
    T["p_holm"] = multipletests(T.p, method="holm")[1]
    T.to_csv(os.path.join(RES, "regression_paired_tests.csv"), index=False)
    pd.DataFrame(fried).to_csv(os.path.join(RES, "regression_friedman.csv"), index=False)
    print(T.round(4).to_string())
    print(pd.DataFrame(fried).round(4).to_string())

    # ---------------------------------------------------------------- permutation importance (Fig. 9)
    imp = []
    for j, oname in enumerate(OBJ):
        m = fits[(oname, "UQ-Ensemble")]
        for r in permutation_importance(m, Xte, Yte[:, j], seed=j):
            imp.append({"objective": oname, **r})
    pd.DataFrame(imp).to_csv(os.path.join(RES, "permutation_importance.csv"), index=False)

    with open(os.path.join(RES, "regression_payload.pkl"), "wb") as fh:
        pickle.dump({"preds": preds, "Yte": Yte, "Xte": Xte, "Ytr": Ytr, "Xtr": Xtr,
                     "iso_te": iso_te, "df": df, "obj_key": OBJ_KEY}, fh)
    print("done")


if __name__ == "__main__":
    main()
