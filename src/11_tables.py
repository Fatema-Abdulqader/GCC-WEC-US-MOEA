"""
11_tables.py
============
Convert experiment outputs into LaTeX tables and numeric macros used in the
manuscript text, so that every number in the paper traces back to a result file.

REVISION -- see CHANGES.md
  Table 4   paired Wilcoxon tests on the absolute errors of the 120 held-out
            designs, Holm-adjusted across the 21 comparisons (replaces Diebold-
            Mariano); regression table with GP (RBF) / GP (Matern) / LightGBM;
  Table 19  HV_rel@300, HV_rel, s.d., IGD+, GD, spacing, HF calls, convergence
            evaluations and feasible share, in the manuscript order;
  Table 20  paired comparisons US-MOEA vs eight baselines from 10_stats.py;
  Table 29  base learners / equal-weight average / NNLS stack at n = 80 and 300.
"""
import json
import os
import pickle
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from config import COUNTRIES as ISO, NAMES
from optimizers import TUNED, TABLE19_ORDER, nd_front

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
TAB = os.path.abspath(os.path.join(HERE, "..", "tables"))
PAPER = os.path.abspath(os.path.join(HERE, "..", "paper"))
os.makedirs(TAB, exist_ok=True)
os.makedirs(PAPER, exist_ok=True)
MACROS = {}
OBJ = ["Cost", "CO$_2$", "Water"]


def w(name, body):
    with open(os.path.join(TAB, name), "w") as fh:
        fh.write(body)


def fmt(x, n=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:.{n}f}"


def pfmt(p):
    if p < 1e-3:
        return r"\mbox{$<10^{-3}$}"
    if p < 0.001:
        return r"\mbox{$<10^{-3}$}"
    return fmt(p)


def bold(a):
    return r"\textbf{" + a + "}"


# ------------------------------------------------------------------ datasets
def tab_datasets():
    d1 = pd.read_csv(os.path.join(DATA, "D1_owid_gcc.csv"))
    d2 = pd.read_csv(os.path.join(DATA, "D2_wdi_gcc.csv"))
    d3 = pd.read_csv(os.path.join(DATA, "D3_nasa_power_gcc.csv"))
    d4 = pd.read_csv(os.path.join(DATA, "D4_wri_powerplants_gcc.csv"))
    rows = [("D1", "OWID energy panel", "country-year", "2000--2024", len(d1), d1.shape[1] - 3),
            ("D2", "World Bank WDI", "country-year", "2000--2024", len(d2), d2.shape[1] - 2),
            ("D3", "NASA POWER climate", "city-month", "2015--2024", len(d3), d3.shape[1] - 5),
            ("D4", "WRI power plants", "generating unit", "1972--2017", len(d4), d4.shape[1] - 2)]
    body = [r"\begin{table}[!t]", r"\centering",
            r"\caption{Public datasets harmonised in this study.}", r"\label{tab:datasets}", r"\small",
            r"\begin{tabular}{@{}llllrr@{}}", r"\toprule",
            r"ID & Source & Unit & Coverage & Records & Fields \\", r"\midrule"]
    body += [" & ".join(str(v) for v in r) + r" \\" for r in rows]
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    w("tab_datasets.tex", "\n".join(body))
    MACROS["NumRecords"] = str(len(d1) + len(d2) + len(d3) + len(d4))


# ------------------------------------------------------------------ country table
def tab_country():
    params = json.load(open(os.path.join(DATA, "country_params.json")))
    body = [r"\begin{table}[!t]", r"\centering",
            r"\caption{Calibrated 2023 baseline for the six GCC states.}", r"\label{tab:country}",
            r"\small", r"\setlength{\tabcolsep}{3.5pt}",
            r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
            r"State & Pop. & Gen. & CI & Stress & Desal. & GHI & CDD \\",
            r" & (M) & (TWh) & (g/kWh) & (ratio) & (Mm$^3$/d) & (kWh/m$^2$/d) & ($^\circ$C$\cdot$d) \\",
            r"\midrule"]
    for c in ISO:
        p = params[c]
        body.append(f"{NAMES[c]} & {p['population'] / 1e6:.1f} & {p['elec_gen_twh']:.0f} & "
                    f"{p['carbon_intensity_g_kwh']:.0f} & {p['water_stress_ratio']:.1f} & "
                    f"{p['desal_capacity_mm3d']:.1f} & {p['ghi_kwh_m2_day']:.2f} & {p['cdd']:.0f} \\\\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\begin{tablenotes}\footnotesize\item CI: power-sector carbon intensity; stress: freshwater "
             r"withdrawal over internal renewable resources; CDD: cooling-degree days at 18~$^\circ$C.\end{tablenotes}",
             r"\end{table}", ""]
    w("tab_country.tex", "\n".join(body))
    MACROS["NumPopulation"] = f"{sum(params[c]['population'] for c in ISO) / 1e6:.0f}"
    MACROS["NumGeneration"] = f"{sum(params[c]['elec_gen_twh'] for c in ISO):.0f}"


# ------------------------------------------------------------------ regression
def tab_regression():
    df = pd.read_csv(os.path.join(RES, "regression_metrics.csv"))
    body = [r"\begin{table*}[!t]", r"\centering",
            r"\caption{Surrogate regression performance on the held-out design set (120 designs, 20 per state).}",
            r"\label{tab:regression}", r"\small",
            r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
            r"Objective & Surrogate & $R^2$ & RMSE & MAE & MAPE (\%) & Train $R^2$ & Time (s) \\", r"\midrule"]
    for obj in OBJ:
        sub = df[df.objective == obj].sort_values("test_R2", ascending=False)
        for i, (_, r) in enumerate(sub.iterrows()):
            name = bold(r.label) if r.model == "UQ-Ensemble" else r.label
            body.append(f"{obj if i == 0 else ''} & {name} & {fmt(r.test_R2)} & {fmt(r.test_RMSE, 4)} & "
                        f"{fmt(r.test_MAE, 4)} & {fmt(r.test_MAPE, 2)} & {fmt(r.train_R2)} & "
                        f"{fmt(r.fit_time_s, 2)} \\\\")
        body.append(r"\midrule")
    body[-1] = r"\bottomrule"
    body += [r"\end{tabular}", r"\end{table*}", ""]
    w("tab_regression.tex", "\n".join(body))
    sub = df[df.model == "UQ-Ensemble"]
    MACROS["NumRtwoMean"] = f"{sub.test_R2.mean():.3f}"
    for obj, key in [("Cost", "NumRtwoCost"), ("CO$_2$", "NumRtwoCOtwo"), ("Water", "NumRtwoWater")]:
        MACROS[key] = f"{sub[sub.objective == obj].test_R2.values[0]:.3f}"
    MACROS["NumRMSEcost"] = f"{sub[sub.objective == 'Cost'].test_RMSE.values[0]:.4f}"
    best_other = df[(df.model != "UQ-Ensemble")].groupby("objective").test_RMSE.min()
    uq = sub.set_index("objective").test_RMSE
    MACROS["NumRMSEgain"] = f"{(1 - (uq / best_other).mean()) * 100:.0f}\\%"


def tab_diag():
    df = pd.read_csv(os.path.join(RES, "regression_diagnostics.csv"))
    body = [r"\begin{table}[!t]", r"\centering",
            r"\caption{Residual diagnostics for the proposed surrogate (held-out set).}",
            r"\label{tab:diag}", r"\small",
            r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
            r"Objective & DW & BP stat & BP $p$ & JB stat & JB $p$ & Skew \\", r"\midrule"]
    for _, r in df.iterrows():
        body.append(f"{r.objective} & {fmt(r.durbin_watson, 2)} & {fmt(r.bp_stat, 2)} & {fmt(r.bp_p)} & "
                    f"{fmt(r.jb_stat, 2)} & {fmt(r.jb_p)} & {fmt(r.skewness, 2)} \\\\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\begin{tablenotes}\footnotesize\item DW: Durbin--Watson (2 indicates no autocorrelation); "
             r"BP: Breusch--Pagan; JB: Jarque--Bera.\end{tablenotes}", r"\end{table}", ""]
    w("tab_diag.tex", "\n".join(body))
    MACROS["NumDW"] = f"{df.durbin_watson.mean():.2f}"


def tab_calibration():
    df = pd.read_csv(os.path.join(RES, "regression_calibration.csv"))
    body = [r"\begin{table}[!t]", r"\centering",
            r"\caption{Uncertainty calibration at the 90\% nominal level (mean over three objectives).}",
            r"\label{tab:calibration}", r"\small",
            r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
            r"Surrogate & PICP & MPIW & CRPS & NLL \\", r"\midrule"]
    for m in ["GP-RBF", "RF", "MLP", "UQ-Ensemble"]:
        s = df[(df.model == m) & (df.level == 0.9)]
        lab = s.label.values[0]
        name = bold(lab) if m == "UQ-Ensemble" else lab
        body.append(f"{name} & {fmt(s.PICP.mean())} & {fmt(s.MPIW.mean(), 4)} & {fmt(s.CRPS.mean(), 4)} & "
                    f"{fmt(s.NLL.mean(), 2)} \\\\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    w("tab_calibration.tex", "\n".join(body))
    u = df[(df.model == 'UQ-Ensemble') & (df.level == 0.9)].PICP.mean()
    MACROS["NumPICP"] = f"{u * 100:.1f}\\%"
    MACROS["NumPICPgap"] = f"{(u - 0.9) * 100:.1f}"


def tab_paired():
    """Table 4 of the revised manuscript: paired Wilcoxon on absolute errors + Holm."""
    df = pd.read_csv(os.path.join(RES, "regression_paired_tests.csv"))
    bases = list(dict.fromkeys(df.baseline))
    body = [r"\begin{table}[!t]", r"\centering",
            r"\caption{Paired Wilcoxon signed-rank tests of the proposed surrogate against each baseline on the "
            r"absolute errors of the 120 held-out designs (wins = designs on which the proposed model has the "
            r"lower error; Holm-adjusted $p$-values).}",
            r"\label{tab:dm}", r"\small",
            r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
            r"Baseline & \multicolumn{2}{c}{Cost} & \multicolumn{2}{c}{CO$_2$} & \multicolumn{2}{c}{Water} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
            r" & wins & $p_{\mathrm{Holm}}$ & wins & $p_{\mathrm{Holm}}$ & wins & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for b in bases:
        vals = []
        for obj in OBJ:
            r = df[(df.baseline == b) & (df.objective == obj)].iloc[0]
            vals += [str(int(r.wins)), pfmt(r.p_holm)]
        body.append(f"{b} & " + " & ".join(vals) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\begin{tablenotes}\footnotesize\item MLP: multi-layer perceptron; RF: random forest; $n=120$ "
             r"held-out designs per comparison, 21 comparisons in total.\end{tablenotes}", r"\end{table}", ""]
    w("tab_dm.tex", "\n".join(body))
    MACROS["NumPaired"] = str(len(df))


# ------------------------------------------------------------------ MOO
def tab_moo():
    """Table 19 of the revised manuscript."""
    df = pd.read_csv(os.path.join(RES, "moo_metrics.csv"))
    order = [a for a in TABLE19_ORDER if a in set(df.algo)]
    g = df.groupby("algo").agg(hv300=("hv300_rel", "mean"), hv=("hv_rel", "mean"), sd=("hv_rel", "std"),
                               igdp=("igdplus", "mean"), gd=("gd", "mean"), sp=("spacing", "mean"),
                               ev=("n_eval", "mean"), conv=("converged_at", "median"),
                               fr=("feas_rate", "mean")).loc[order]
    body = [r"\begin{table*}[!t]", r"\centering",
            r"\caption{Comparison with state-of-the-art multi-objective optimisers (six states, five seeds; "
            r"mean values; HV relative to the best front of each state).}",
            r"\label{tab:moo}", r"\small", r"\setlength{\tabcolsep}{3.2pt}",
            r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
            r"Algorithm & HV$_{\mathrm{rel}}$@300 & HV$_{\mathrm{rel}}$ & s.d. & IGD$^+$ & GD & Spacing & "
            r"HF calls & Conv.~evals & Feasible (\%) \\", r"\midrule"]
    for a in order:
        r = g.loc[a]
        name = bold(a) if a == "US-MOEA" else a
        body.append(f"{name} & {fmt(r.hv300)} & {fmt(r.hv)} & {fmt(r.sd)} & {fmt(r.igdp, 4)} & {fmt(r.gd)} & "
                    f"{fmt(r.sp) if np.isfinite(r.sp) else '--'} & {r.ev:.0f} & "
                    f"{'--' if not np.isfinite(r.conv) else f'{r.conv:.0f}'} & {r.fr * 100:.1f} \\\\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\begin{tablenotes}\footnotesize\item HV$_{\mathrm{rel}}$@300: hypervolume at an equal "
             r"300-evaluation budget read from the same run; Conv.~evals: median number of evaluations at which "
             r"the convergence criterion was met (HV gain $<0.5\%$ over 500 evaluations); indicators are "
             r"feasible-only and computed against the per-state reference front (non-dominated union of all runs)."
             r"\end{tablenotes}", r"\end{table*}", ""]
    w("tab_moo.tex", "\n".join(body))

    supp = [a for a in df.algo.unique() if a not in order]
    if supp:
        s = df[df.algo.isin(supp)].groupby("algo").agg(hv300=("hv300_rel", "mean"), hv=("hv_rel", "mean"),
                                                       sd=("hv_rel", "std"), igdp=("igdplus", "mean"),
                                                       gd=("gd", "mean"), sp=("spacing", "mean"),
                                                       fr=("feas_rate", "mean"))
        s.to_csv(os.path.join(TAB, "table19_supplementary_tuned_gp.csv"))

    best_direct = g.drop(index=[a for a in g.index if a not in ("NSGA-II", "MOEA/D", "SMS-EMOA", "RVEA")])["hv"].idxmax()
    MACROS["NumHVus300"] = f"{g.loc['US-MOEA', 'hv300']:.3f}"
    MACROS["NumHVus"] = f"{g.loc['US-MOEA', 'hv']:.3f}"
    MACROS["NumHVnsga300"] = f"{g.loc['NSGA-II', 'hv300']:.3f}"
    MACROS["NumHVsms300"] = f"{g.loc['SMS-EMOA', 'hv300']:.3f}"
    MACROS["NumHVnsga"] = f"{g.loc['NSGA-II', 'hv']:.3f}"
    MACROS["NumHVsms"] = f"{g.loc['SMS-EMOA', 'hv']:.3f}"
    MACROS["NumHVgain"] = f"{(g.loc['US-MOEA', 'hv300'] / g.loc['NSGA-II', 'hv300'] - 1) * 100:.1f}\\%"
    MACROS["NumConvNsga"] = f"{g.loc['NSGA-II', 'conv']:.0f}"
    MACROS["NumConvSms"] = f"{g.loc['SMS-EMOA', 'conv']:.0f}"
    MACROS["NumBudgetRatio"] = f"{g.loc['NSGA-II', 'ev'] / g.loc['US-MOEA', 'ev']:.1f}$\\times$"
    MACROS["NumIGDus"] = f"{g.loc['US-MOEA', 'igdp']:.4f}"
    for a, k in [("SAEA-RF", "NumIGDsaeaRF"), ("EHVI-BO", "NumIGDehvi"), ("MOEA/D", "NumIGDmoead")]:
        if a in g.index:
            MACROS[k] = f"{g.loc[a, 'igdp']:.4f}"
    MACROS["NumSpacingUs"] = f"{g.loc['US-MOEA', 'sp']:.3f}"
    MACROS["NumSpacingParego"] = f"{g.loc['ParEGO', 'sp']:.3f}"
    MACROS["NumFeasUs"] = f"{g.loc['US-MOEA', 'fr'] * 100:.1f}\\%"
    if "MOEA/D" in g.index:
        MACROS["NumFeasMoead"] = f"{g.loc['MOEA/D', 'fr'] * 100:.0f}\\%"
    MACROS["NumBestDirect"] = best_direct
    MACROS["NumCallsDirect"] = f"{g.loc['NSGA-II', 'ev']:.0f}"


def tab_paired_moo():
    """Table 20: US-MOEA vs eight baselines (10_stats.py)."""
    path = os.path.join(RES, "stats", "table20_paired_tests.csv")
    if not os.path.exists(path):
        print("10_stats.py has not been run; Table 20 skipped")
        return
    R = pd.read_csv(path)
    body = [r"\begin{table}[!t]", r"\centering",
            r"\caption{Paired comparisons of relative hypervolume between US-MOEA (300 calls) and the baselines. "
            r"The linear mixed-effects model accounts for the five seeds nested in each state; $\Delta$HV is the "
            r"mean paired difference (95\% CI, state-clustered); $p_{\mathrm{MM}}$ is the mixed-model Wald test; "
            r"$p_{\mathrm{perm}}$ is the cluster sign-flip permutation test; Holm-adjusted $p$-values across the "
            r"eight baselines. ParEGO, EHVI-BO and SAEA-GP use Mat\'ern 5/2 ARD kernels; NSGA-II and SMS-EMOA are "
            r"run to convergence.}",
            r"\label{tab:wilcoxon}", r"\small",
            r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
            r"Baseline & $\Delta$HV [95\% CI] & States won & $p_{\mathrm{MM}}$ & $p_{\mathrm{Holm}}$ & $p_{\mathrm{perm}}$ \\",
            r"\midrule"]
    for _, r in R.iterrows():
        body.append(f"{r.baseline} & {r.dHV:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & {int(r.states_won)}/6 & "
                    f"{pfmt(r.p_mixedWald)} & {pfmt(r.p_Holm)} & {pfmt(r.p_perm)} \\\\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    w("tab_wilcoxon.tex", "\n".join(body))
    sig = R[R.p_Holm < 0.05].baseline.tolist()
    MACROS["NumSigBaselines"] = str(len(sig))
    for _, r in R.iterrows():
        key = "NumPHolm" + r.baseline.replace("/", "").replace("-", "")
        MACROS[key] = pfmt(r.p_Holm)


def tab_runtime():
    df = pd.read_csv(os.path.join(RES, "moo_metrics.csv"))
    order = [a for a in TABLE19_ORDER if a in set(df.algo)]
    g = df.groupby("algo").agg(rt=("runtime", "mean"), ev=("n_eval", "mean")).loc[order].sort_values("rt")
    body = [r"\begin{table}[!t]", r"\centering",
            r"\caption{Execution time per run (six states, five seeds). ``Time per HF call'' is total run time "
            r"divided by the number of high-fidelity calls, so it includes algorithm and surrogate overhead.}",
            r"\label{tab:runtime}", r"\small",
            r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
            r"Algorithm & HF calls & Time (s) & Time per HF call incl.~overhead (ms) \\", r"\midrule"]
    for a, r in g.iterrows():
        name = bold(a) if a == "US-MOEA" else a
        body.append(f"{name} & {r.ev:.0f} & {r.rt:.1f} & {r.rt / r.ev * 1000:.2f} \\\\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    w("tab_runtime.tex", "\n".join(body))
    t_us, t_nd = g.loc["US-MOEA", "rt"], g.loc["NSGA-II", "rt"]
    n_us, n_nd = g.loc["US-MOEA", "ev"], g.loc["NSGA-II", "ev"]
    MACROS["NumRuntimeUs"] = f"{t_us:.1f}"
    MACROS["NumRuntimeNsga"] = f"{t_nd:.1f}"
    MACROS["NumBreakeven"] = f"{(t_us - t_nd) / max(n_nd - n_us, 1) * 1000:.0f}"
    MACROS["NumMsPerCall"] = f"{df.runtime.sum() / df.n_eval.sum() * 1000:.2f}"

    # refit statistics of the 300-call US-MOEA / UQ-Ensemble runs
    rp = os.path.join(RES, "moo", "refit_log.csv")
    if os.path.exists(rp):
        L = pd.read_csv(rp)
        L = L[L.algo == "US-MOEA"]
        wm = L[["w0", "w1", "w2"]].values
        top = np.argmax(wm, axis=1)
        MACROS["NumRefits"] = str(len(L) // 3)
        MACROS["NumTopXGB"] = f"{(top == 0).mean() * 100:.0f}\\%"
        MACROS["NumTopRF"] = f"{(top == 1).mean() * 100:.0f}\\%"
        MACROS["NumTopNN"] = f"{(top == 2).mean() * 100:.0f}\\%"
        mn = L.groupby("objective")[["w0", "w1", "w2"]].mean()
        MACROS["NumWmean"] = "/".join(f"{v:.2f}" for v in [mn.loc[0, "w2"], mn.loc[0, "w0"], mn.loc[0, "w1"],
                                                          mn.loc[1, "w2"], mn.loc[1, "w0"], mn.loc[1, "w1"],
                                                          mn.loc[2, "w2"], mn.loc[2, "w0"], mn.loc[2, "w1"]])


# ------------------------------------------------------------------ ablation
def tab_ablation():
    df = pd.read_csv(os.path.join(RES, "ablation_results.csv"))
    default = df[df.config == "default"].groupby("country").hv.mean()
    df["hv_rel"] = df.apply(lambda r: r.hv / default[r.country], axis=1)
    factors = {
        "Ensemble size M": "ensemble", "Infill batch q": "batch", "Retraining cadence": "retrain",
        "Uncertainty penalty lambda": "lambda", "Initial design n0": "init",
        "Surrogate family": "surrogate", "Conformal level alpha": "alpha"}
    best = {}
    noise = df[df.config == "default"].groupby("country").hv_rel.std().mean()
    for fname, key in factors.items():
        sub = df[df.config.str.startswith(fname)]
        agg = sub.groupby("config").agg(hv_rel=("hv_rel", "mean"), sd=("hv_rel", "std"),
                                        cov90=("coverage", "mean"), runtime=("runtime", "mean"),
                                        n_eval=("n_eval", "mean"), rmse_rel=("rmse_rel", "mean"),
                                        n_nd=("n_nd", "mean"))
        body = [r"\begin{table}[!t]", r"\centering",
                rf"\caption{{Ablation of {fname.lower()}: relative hypervolume (HV$_{{\mathrm{{rel}}}}$, ratio to "
                rf"the default setting, averaged over three seeds) in Saudi Arabia and Qatar, with surrogate "
                rf"calibration and cost.}}", rf"\label{{tab:{key}}}", r"\small",
                r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
                r"Setting & HV$_{\mathrm{rel}}$ & s.d. & Coverage & Rel.\ RMSE & $|P^*|$ & Time (s) \\", r"\midrule"]
        bv, bl = -1, None
        for cfg, r in agg.iterrows():
            lv = cfg.split("=")[-1]
            if r.hv_rel > bv:
                bv, bl = r.hv_rel, lv
            body.append(f"{lv} & {fmt(r.hv_rel)} & {fmt(r.sd)} & {fmt(r.cov90)} & {fmt(r.rmse_rel)} & "
                        f"{r.n_nd:.0f} & {r.runtime:.1f} \\\\")
        body += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        w(f"tab_{key}.tex", "\n".join(body))
        best[fname] = bl
    MACROS["NumAblNoise"] = f"{noise:.3f}"
    MACROS["NumAblLam"] = best.get("Uncertainty penalty lambda", "--")
    MACROS["NumAblM"] = best.get("Ensemble size M", "--")
    MACROS["NumAblQ"] = best.get("Infill batch q", "--")
    # best hypervolume by surrogate family (used in the discussion)
    sub = df[df.config.str.startswith("Surrogate family")]
    MACROS["NumAblFamily"] = ", ".join(
        f"{c.split('=')[1]} {sub[sub.config == c].hv_rel.mean():.3f}" for c in sorted(sub.config.unique()))


# ------------------------------------------------------------------ learners (Table 29)
def tab_learners():
    path = os.path.join(RES, "learners.csv")
    if not os.path.exists(path):
        print("05b_learners.py has not been run; Table 29 skipped")
        return
    d = pd.read_csv(path)
    g = d[~d.member.str.startswith("ERR")].groupby(["n", "member"])[["rel_rmse", "width90"]].mean()
    lab = {"RF": "Random forest", "XGB": "XGBoost", "NN": "Neural network",
           "AVG": "Equal-weight average", "STACK": "NNLS stack"}
    body = [r"\begin{table}[!t]", r"\centering",
            r"\caption{Base learners, an equal-weight average and the NNLS stack on the held-out designs "
            r"(relative RMSE; mean relative 90\% interval width).}", r"\label{tab:learners}", r"\small",
            r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
            r"Model & Rel.\ RMSE, $n=80$ & Rel.\ RMSE, $n=300$ & Rel.\ width, $n=80$ & Rel.\ width, $n=300$ \\",
            r"\midrule"]
    for m in ["RF", "XGB", "NN", "AVG", "STACK"]:
        vals = [f"{g.loc[(80, m), 'rel_rmse']:.3f}", f"{g.loc[(300, m), 'rel_rmse']:.3f}",
                f"{g.loc[(80, m), 'width90']:.2f}", f"{g.loc[(300, m), 'width90']:.2f}"]
        vals = [bold(v) for v in vals] if m == "STACK" else vals
        name = bold(lab[m]) if m == "STACK" else lab[m]
        body.append(f"{name} & " + " & ".join(vals) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    w("tab_learners.tex", "\n".join(body))
    best80 = g.loc[(80, "rel_rmse")].drop("STACK").idxmin()
    best300 = g.loc[(300, "rel_rmse")].drop("STACK").idxmin()
    for n, bm in [(80, best80), (300, best300)]:
        MACROS[f"NumStackGain{n}"] = f"{(g.loc[(n, 'STACK'), 'rel_rmse'] / g.loc[(n, bm), 'rel_rmse'] - 1) * 100:.0f}\\%"
        MACROS[f"NumStackGainAvg{n}"] = f"{(g.loc[(n, 'STACK'), 'rel_rmse'] / g.loc[(n, 'AVG'), 'rel_rmse'] - 1) * 100:.0f}\\%"
        MACROS[f"NumWidthStack{n}"] = f"{g.loc[(n, 'STACK'), 'width90']:.2f}"
        MACROS[f"NumWidthBest{n}"] = f"{g.loc[(n, 'width90')].drop('STACK').idxmin()}"


# ------------------------------------------------------------------ classification
def tab_classification():
    df = pd.read_csv(os.path.join(RES, "classification_metrics.csv"))
    tasks = list(dict.fromkeys(df.task))
    short = {t: t.split(" ", 1)[0] for t in tasks}
    models = list(dict.fromkeys(df.model))
    body = [r"\begin{table*}[!t]", r"\centering",
            r"\caption{Classification performance (pooled out-of-fold predictions, stratified 5-fold CV).}",
            r"\label{tab:classification}", r"\small",
            r"\begin{tabular}{@{}l" + "r" * (2 * len(tasks)) + r"@{}}", r"\toprule",
            r" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{short[t]}}}" for t in tasks) + r" \\",
            "".join(rf"\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(tasks))),
            r"Classifier & " + " & ".join(["Acc.", "F1"] * len(tasks)) + r" \\", r"\midrule"]
    for m in models:
        vals = []
        for t in tasks:
            r = df[(df.task == t) & (df.model == m)].iloc[0]
            vals += [f"{r.accuracy:.3f}", f"{r.f1_macro:.3f}"]
        name = bold("NexusStack") if "proposed" in m else m
        body.append(f"{name} & " + " & ".join(vals) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\begin{tablenotes}\footnotesize\item D1: OWID power-sector regime; D2: WDI water--carbon stress; "
             r"D3: NASA thermal--hydrological stress; D4: WRI asset archetype.\end{tablenotes}",
             r"\end{table*}", ""]
    w("tab_classification.tex", "\n".join(body))
    for t in tasks:
        sel = df[(df.task == t) & (df.model == 'NexusStack (proposed)')]
        MACROS["NumAcc" + short[t]] = f"{sel.accuracy.values[0] * 100:.1f}\\%"
        MACROS["NumFone" + short[t]] = f"{sel.f1_macro.values[0]:.3f}"
        MACROS["Acc" + short[t]] = MACROS["NumAcc" + short[t]]


def tab_confusion():
    with open(os.path.join(RES, "classification_payload.pkl"), "rb") as fh:
        P = pickle.load(fh)
    for k, (tname, d) in enumerate(P.items()):
        cm, labels = d["cm"], d["classes"]
        body = [r"\begin{table}[!t]", r"\centering",
                rf"\caption{{Confusion matrix for {tname} (proposed NexusStack, pooled out-of-fold).}}",
                rf"\label{{tab:cm{k + 1}}}", r"\small",
                r"\begin{tabular}{@{}l" + "r" * len(labels) + r"r@{}}", r"\toprule",
                r"True $\backslash$ Pred. & " + " & ".join(labels) + r" & Recall \\", r"\midrule"]
        for i, lab in enumerate(labels):
            body.append(f"{lab} & " + " & ".join(str(v) for v in cm[i]) +
                        f" & {cm[i, i] / max(cm[i].sum(), 1):.3f} \\\\")
        body.append(r"\midrule")
        body.append(r"Precision & " + " & ".join(
            f"{cm[j, j] / max(cm[:, j].sum(), 1):.3f}" for j in range(len(labels))) + r" & \\")
        body += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        w(f"tab_confusion_{tname.split()[0]}.tex", "\n".join(body))


# ------------------------------------------------------------------ designs
def knee(F):
    Fn = (F - F.min(0)) / np.maximum(F.max(0) - F.min(0), 1e-9)
    return int(np.argmin(np.linalg.norm(Fn, axis=1)))


def tab_designs():
    rows, co2_by_renew = [], {}
    for c in ISO:
        best = None
        for s in range(5):
            p = os.path.join(RES, "moo", f"{c}_US-MOEA_{s}.pkl")
            if not os.path.exists(p):
                continue
            with open(p, "rb") as fh:
                r = pickle.load(fh)
            b = np.asarray(r["baseline"])
            F = r["F"] / b
            feas = np.all(r["G"] <= 0, axis=1)
            if not feas.any():
                continue
            Ff, Xf = F[feas], r["X"][feas]
            nd = nd_front(Ff)
            cand = (Xf[nd][knee(Ff[nd])], Ff[nd][knee(Ff[nd])])
            if best is None or cand[1].sum() < best[1].sum():
                best = cand
            m = (r["X"][:, 0] * 0.60 + r["X"][:, 1] * 0.15) >= 0.50
            if m.any():
                co2_by_renew[c] = min(co2_by_renew.get(c, np.inf), F[m & feas][:, 1].min() if (m & feas).any() else np.inf)
        if best is None:
            continue
        rows.append((c, best[0], best[1]))
    body = [r"\begin{table*}[!t]", r"\centering",
            r"\caption{Knee-point designs from the US-MOEA Pareto set (normalised decision variables and "
            r"objective ratios to the 2023 baseline).}", r"\label{tab:designs}", r"\small",
            r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}", r"\toprule",
            r"State & $x_1$ & $x_2$ & $x_3$ & $x_4$ & $x_5$ & $x_6$ & $x_7$ & $x_8$ & Cost & CO$_2$ & Water \\",
            r"\midrule"]
    for c, x, f in rows:
        body.append(f"{NAMES[c]} & " + " & ".join(f"{v:.2f}" for v in x) +
                    f" & {f[0]:.3f} & {f[1]:.3f} & {f[2]:.3f} \\\\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\begin{tablenotes}\footnotesize\item Values are ratios to the 2023 baseline; $x_1$ solar, $x_2$ wind, "
             r"$x_3$ storage, $x_4$ RO share, $x_5$ desalination expansion, $x_6$ reuse, $x_7$ demand efficiency, "
             r"$x_8$ cooling retrofit.\end{tablenotes}", r"\end{table*}", ""]
    w("tab_designs.tex", "\n".join(body))
    co2_by_renew = {k: v for k, v in co2_by_renew.items() if np.isfinite(v)}
    if co2_by_renew:
        MACROS["NumCOtwoSpread"] = f"{max(co2_by_renew.values()) / max(min(co2_by_renew.values()), 1e-6):.1f}$\\times$"
        for c, v in co2_by_renew.items():
            MACROS[f"NumCOtwo{c}"] = f"{(1 - v) * 100:.0f}\\%"


def write_macros():
    with open(os.path.join(PAPER, "numbers.tex"), "w") as fh:
        fh.write("% Auto-generated by 11_tables.py -- do not edit by hand\n")
        for k, v in sorted(MACROS.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"wrote {len(MACROS)} macros")


if __name__ == "__main__":
    import traceback

    # every table needs some experiment output; one missing input must not stop the others
    for fn in [tab_datasets, tab_country, tab_regression, tab_diag, tab_calibration, tab_paired,
               tab_moo, tab_paired_moo, tab_runtime, tab_ablation, tab_learners,
               tab_designs]:
        try:
            fn()
        except Exception as exc:          # noqa: BLE001
            print(f"[skip] {fn.__name__}: {type(exc).__name__}: {exc}")
            if os.environ.get("DEBUG"):
                traceback.print_exc()
    write_macros()
    print("tables done")
