"""
09c_figures_moo.py
==================
Pareto fronts, convergence, indicator distributions, runtime, ablation and
classification figures.

REVISION -- see CHANGES.md
  Fig. 10/11  feasible-only Pareto fronts (baseline-normalised objectives);
  Fig. 12    feasible HV against the ACTUAL number of HF evaluations on a log
              scale (median and IQR over five seeds); markers at 300 evaluations
              (all algorithms) and at convergence (direct MOEAs) -- R1-C2;
  Fig. 13    final relative HV (ratio to the best front of each state) across the
              30 state-seed runs, in the order of Table 19; boxes IQR, whiskers
              5th-95th percentiles, outliers as circles;
  Fig. 14    IGD+ (additive), GD and spacing -- R1-C5;
  Fig. 15    runtime and HF calls with the break-even evaluator cost annotated
              (t_HF* = t_S / (N_direct - N_US)) -- R1-C2/R1-C5;
  Fig. 16    ablation heat map of the seven factors with HV_rel to the default
              configuration (colour normalised within each row).
All figures are saved at 600 dpi.
"""
import os
import pickle

import matplotlib
import matplotlib.colors
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from config import REF
from optimizers import TABLE19_ORDER

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
FIG = os.path.abspath(os.path.join(HERE, "..", "figures"))
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.labelsize": 8.5, "legend.fontsize": 6.6, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "savefig.dpi": 600, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linestyle": ":",
})
ISO_C = {"SAU": "#1b6a8a", "ARE": "#c8553d", "QAT": "#7b5e9e", "KWT": "#e0a458",
         "OMN": "#4c956c", "BHR": "#8d99ae"}
NAMES = {"SAU": "Saudi Arabia", "ARE": "UAE", "QAT": "Qatar", "KWT": "Kuwait",
         "OMN": "Oman", "BHR": "Bahrain"}
ALGO_C = {"NSGA-II": "#8d99ae", "MOEA/D": "#4c956c", "SMS-EMOA": "#e0a458", "RVEA": "#c9ada7",
          "SAEA-GP": "#7b5e9e", "SAEA-GP (Matérn)": "#b39ddb", "SAEA-RF": "#b5838d",
          "ParEGO": "#6d6875", "ParEGO (Matérn)": "#9e8fa8",
          "EHVI-BO": "#2a9d8f", "EHVI-BO (Matérn)": "#88c9c0", "qNEHVI": "#264653",
          "US-MOEA": "#c1121f"}
ALGO_M = {"US-MOEA": "s", "NSGA-II": "o", "SMS-EMOA": "D", "RVEA": "v", "MOEA/D": "P"}
DIRECT = ["NSGA-II", "SMS-EMOA", "RVEA", "MOEA/D"]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def load():
    with open(os.path.join(RES, "moo_fronts.pkl"), "rb") as fh:
        return pickle.load(fh)


def front(rec):
    F = rec["F"][rec["feas"]]
    if len(F) == 0:
        return F
    F = F[np.all(F < REF, axis=1)]
    if len(F) == 0:
        return F
    from optimizers import nd_front
    return F[nd_front(F)]


def fig_pareto2d():
    D = load()
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.55))
    pairs = [(0, 1), (0, 2), (1, 2)]
    labels = [("cost ratio", "CO$_2$ ratio"), ("cost ratio", "water ratio"), ("CO$_2$ ratio", "water ratio")]
    for ax, (i, j), lab in zip(axes, pairs, labels):
        for c in ISO_C:
            pts = [front(r)[:, [i, j]] for r in D["records"]
                   if r["country"] == c and r["algo"] == "US-MOEA" and len(front(r))]
            if pts:
                P = np.vstack(pts)
                ax.scatter(P[:, 0], P[:, 1], s=6, alpha=0.55, color=ISO_C[c], label=NAMES[c], lw=0)
        ax.set_xlabel(lab[0])
        ax.set_ylabel(lab[1])
    axes[0].legend(fontsize=5.6, ncol=2, loc="upper right", markerscale=1.8)
    for k, ax in enumerate(axes):
        ax.set_title(f"({chr(97 + k)})")
    fig.tight_layout()
    save(fig, "fig10_pareto_2d.png")


def fig_pareto3d():
    D = load()
    recs = [r for r in D["records"] if r["country"] == "SAU" and r["algo"] in ("NSGA-II", "US-MOEA")]
    fig = plt.figure(figsize=(3.6, 3.0))
    ax = fig.add_subplot(111, projection="3d")
    for algo, marker in [("NSGA-II", "o"), ("US-MOEA", "^")]:
        pts = [front(r) for r in recs if r["algo"] == algo and len(front(r))]
        if not pts:
            continue
        P = np.vstack(pts)
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=8, marker=marker, alpha=0.75,
                   color=ALGO_C[algo], label=algo, depthshade=False)
    ax.set_xlabel("cost", labelpad=-2)
    ax.set_ylabel("CO$_2$", labelpad=-2)
    ax.set_zlabel("water", labelpad=-2)
    ax.view_init(24, -58)
    ax.tick_params(labelsize=6, pad=0)
    ax.legend(fontsize=6, loc="upper left")
    ax.set_title("Saudi Arabia: feasible Pareto front", fontsize=8)
    fig.tight_layout()
    save(fig, "fig11_pareto_3d.png")


def _curve(hist, grid):
    """Interpolate the cumulative feasible-HV history onto the evaluation grid (log scale)."""
    if not hist:
        return None
    n = np.array([a for a, _ in hist], float)
    v = np.maximum.accumulate(np.array([b for _, b in hist], float))
    n = np.maximum(n, 1)
    return np.interp(np.log10(np.clip(grid, n.min(), n.max())), np.log10(n), v, left=np.nan)


def fig_convergence():
    """Feasible HV vs actual HF evaluations (log scale); 300-eval and convergence markers."""
    D = load()
    grid = np.unique(np.round(np.logspace(np.log10(80), np.log10(5000), 90)))
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.4), sharex=True, sharey=True)
    for ax, c in zip(axes.ravel(), ISO_C):
        for algo in TABLE19_ORDER:
            rs = [r for r in D["records"] if r["country"] == c and r["algo"] == algo]
            if not rs:
                continue
            Y = np.array([_curve(r["history"], grid) for r in rs if r.get("history")])
            Y = Y[~np.all(np.isnan(Y), axis=1)]
            if len(Y) == 0:
                continue
            med = np.nanmedian(Y, axis=0)
            q1, q3 = np.nanpercentile(Y, 25, axis=0), np.nanpercentile(Y, 75, axis=0)
            lw = 1.6 if algo == "US-MOEA" else 1.0
            ax.plot(grid, med, color=ALGO_C[algo], lw=lw, label=algo)
            ax.fill_between(grid, q1, q3, color=ALGO_C[algo], alpha=0.12, lw=0)
            if algo in DIRECT:   # marker at the median convergence budget
                cvals = [r["converged_at"] for r in rs if r.get("converged_at")]
                if cvals:
                    nc = int(np.median(cvals))
                    hc = np.nanmedian(np.interp(np.log10(nc), np.log10(grid), med))
                    ax.plot([nc], [hc], marker=ALGO_M[algo], ms=4.2, mfc="white",
                            mec=ALGO_C[algo], mew=1.0, ls="none", zorder=6)
            else:                # marker at exactly 300 evaluations
                h300 = np.nanmedian([r["hv300"] for r in rs if r.get("hv300") is not None])
                ax.plot([300], [h300], marker="o" if algo != "US-MOEA" else "s", ms=4.2,
                        mfc=ALGO_C[algo], mec="black", mew=0.4, ls="none", zorder=7)
        ax.axvline(300, color="grey", lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_title(NAMES[c])
    for ax in axes[1]:
        ax.set_xlabel("high-fidelity evaluations")
    for ax in axes[:, 0]:
        ax.set_ylabel("feasible hypervolume")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.2, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.text(0.5, -0.005, "markers: filled = HV at 300 evaluations; hollow = evaluation count at convergence "
             "(NSGA-II, SMS-EMOA, RVEA, MOEA/D); vertical dotted line = 300 evaluations", ha="center", fontsize=6)
    fig.tight_layout()
    save(fig, "fig12_convergence.png")


def fig_hv_box():
    df = pd.read_csv(os.path.join(RES, "moo_metrics.csv"))
    order = [a for a in TABLE19_ORDER if a in set(df.algo)]
    fig, ax = plt.subplots(figsize=(7.16, 2.6))
    data = [df[df.algo == a].hv_rel.values for a in order]
    bp = ax.boxplot(data, tick_labels=order, patch_artist=True, widths=0.6, whis=(5, 95),
                    medianprops=dict(color="black"),
                    flierprops=dict(marker="o", ms=3, mfc="none", mec="#555555", alpha=0.6))
    for patch, a in zip(bp["boxes"], order):
        patch.set_facecolor(ALGO_C[a])
        patch.set_alpha(0.85)
    ax.set_ylabel("HV$_{rel}$ (ratio to the best front)")
    nruns = int(df.groupby("algo").size().min())
    ax.set_title(f"Final relative hypervolume across the {nruns} state-seed runs "
                 "(boxes IQR, whiskers 5th-95th percentiles)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    save(fig, "fig13_hv_box.png")


def fig_indicators():
    df = pd.read_csv(os.path.join(RES, "moo_metrics.csv"))
    order = [a for a in TABLE19_ORDER if a in set(df.algo)]
    g = df.groupby("algo")[["igdplus", "gd", "spacing"]].mean().loc[order]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5))
    for ax, col, title in zip(axes, ["igdplus", "gd", "spacing"],
                              ["(a) IGD$^+$ (additive)", "(b) GD", "(c) Spacing"]):
        vals = g[col].values
        ax.bar(range(len(g)), vals, color=[ALGO_C[a] for a in g.index], alpha=0.9)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(g.index, rotation=55, ha="right", fontsize=6.4)
        ax.set_title(title)
        ax.set_yscale("log")
    axes[0].set_ylabel("indicator value (log scale)")
    fig.tight_layout()
    save(fig, "fig14_indicators.png")


def fig_runtime():
    df = pd.read_csv(os.path.join(RES, "moo_metrics.csv"))
    order = [a for a in TABLE19_ORDER if a in set(df.algo)]
    g = df.groupby("algo").agg(runtime=("runtime", "mean"), n_eval=("n_eval", "mean")).loc[order]
    t_us = df[df.algo == "US-MOEA"].runtime.mean()
    t_nd = df[df.algo == "NSGA-II"].runtime.mean()
    n_nd = df[df.algo == "NSGA-II"].n_eval.mean()
    n_us = df[df.algo == "US-MOEA"].n_eval.mean()
    breakeven_ms = 1000 * (t_us - t_nd) / max(n_nd - n_us, 1)
    fig, ax = plt.subplots(figsize=(7.16, 2.6))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g.runtime, 0.4, color=[ALGO_C[a] for a in g.index], alpha=0.9, label="wall-clock time")
    ax.set_ylabel("runtime per run (s)")
    ax.set_yscale("log")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, g.n_eval, 0.4, color="#444444", alpha=0.55, label="HF evaluations")
    ax2.set_ylabel("high-fidelity evaluations")
    ax2.set_yscale("log")
    ax2.grid(False)
    ax.set_xticks(x)
    ax.set_xticklabels(g.index, rotation=20)
    ax.set_title(f"Execution time and evaluation budget (break-even evaluator cost "
                 f"t* = t_S/(N_S - N_US) ≈ {breakeven_ms:.0f} ms per call)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    save(fig, "fig15_runtime.png")
    return breakeven_ms


def fig_ablation():
    """Heat map of the seven ablation factors: HV_rel to the default, colour normalised per row."""
    df = pd.read_csv(os.path.join(RES, "ablation_results.csv"))
    default = df[df.config == "default"].groupby("country").hv.mean()
    df["hv_rel"] = df.apply(lambda r: r.hv / default[r.country], axis=1)
    factors = [("Ensemble size M", "M", ["1", "3", "5", "7", "9"]),
               ("Infill batch q", "q", ["5", "10", "20", "40"]),
               ("Retraining cadence", "c", ["10", "20", "40", "60"]),
               ("Uncertainty penalty lambda", r"$\lambda$", ["0.0", "0.25", "0.5", "1.0", "1.5"]),
               ("Initial design n0", "n$_0$", ["20", "40", "60", "80", "100"]),
               ("Surrogate family", "surrogate", ["GP", "RF", "XGBoost", "MLP", "UQ-Ensemble"]),
               ("Conformal level alpha", r"$\alpha$", ["0.05", "0.1", "0.2"])]
    ncol = max(len(f[2]) for f in factors)
    fig, ax = plt.subplots(figsize=(7.16, 2.9))
    from matplotlib.colors import TwoSlopeNorm
    for i, (fname, short, levels) in enumerate(factors):
        sub = df[df.config.str.startswith(fname)]
        vals = [sub[sub.config == f"{fname}={lv}"].hv_rel.mean() for lv in levels]
        fin = [v for v in vals if np.isfinite(v)]
        if not fin:
            continue
        vmin, vmax = min(min(fin), 0.999), max(max(fin), 1.001)
        norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax) if vmin < 1.0 < vmax else \
            matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
        for j, v in enumerate(vals):
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=plt.cm.YlGnBu(norm(v)), ec="white"))
            if not np.isfinite(v):
                ax.text(j + 0.5, i + 0.5, "--", ha="center", va="center", fontsize=6.4, color="black")
                continue
            ax.text(j + 0.5, i + 0.5, f"{v:.3f}", ha="center", va="center", fontsize=6.4,
                    color="white" if norm(v) > 0.75 else "black")
        ax.text(-0.1, i + 0.5, f"L1-L{len(levels)}", ha="right", va="center", fontsize=6.2, color="#444444")
    ax.set_xlim(0, ncol)
    ax.set_ylim(len(factors), 0)
    ax.set_yticks(np.arange(len(factors)) + 0.5)
    ax.set_yticklabels([f"{f[0]}: {f[1]}" for f in factors], fontsize=7)
    ax.set_xticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Ablation: HV$_{rel}$ to the default configuration (Saudi Arabia + Qatar, three seeds)")
    fig.tight_layout()
    save(fig, "fig16_ablation_heatmap.png")


def fig_confusion():
    with open(os.path.join(RES, "classification_payload.pkl"), "rb") as fh:
        P = pickle.load(fh)
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.6))
    for ax, (tname, d) in zip(axes.ravel(), P.items()):
        cm, labels = d["cm"], d["classes"]
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, fontsize=7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() * 0.55 else "black")
        ax.set_title(f"{tname} (acc = {np.trace(cm) / cm.sum():.3f})", fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.grid(False)
    fig.tight_layout()
    save(fig, "fig17_confusion.png")


def fig_classification():
    df = pd.read_csv(os.path.join(RES, "classification_metrics.csv"))
    tasks, models = list(dict.fromkeys(df.task)), list(dict.fromkeys(df.model))
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9))
    width = 0.09
    cmap = plt.get_cmap("tab10")
    for k, m in enumerate(models):
        vals = [df[(df.task == t) & (df.model == m)].f1_macro.values[0] for t in tasks]
        axes[0].bar(np.arange(len(tasks)) + (k - (len(models) - 1) / 2) * width, vals, width, label=m,
                    color=cmap(k % 10), alpha=0.9)
    axes[0].set_xticks(np.arange(len(tasks)))
    axes[0].set_xticklabels([t.split(" ", 1)[0] for t in tasks])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("macro F1")
    axes[0].set_title("(a) Per-dataset performance")
    axes[0].legend(fontsize=5.2, ncol=2, loc="lower left")
    prop = df[df.model == "NexusStack (proposed)"]
    axes[1].bar(np.arange(len(tasks)), prop.accuracy.values, 0.5, color="#1b6a8a", alpha=0.9)
    for i, v in enumerate(prop.accuracy.values):
        axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
    axes[1].set_xticks(np.arange(len(tasks)))
    axes[1].set_xticklabels([t.split(" ", 1)[0] for t in tasks])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("(b) Proposed NexusStack")
    fig.tight_layout()
    save(fig, "fig18_classification.png")


def fig_samples():
    sdir = os.path.join(FIG, "samples")
    if not os.path.isdir(sdir):
        return
    files = sorted(f for f in os.listdir(sdir) if f.endswith(".npz"))
    with open(os.path.join(RES, "classification_payload.pkl"), "rb") as fh:
        P = pickle.load(fh)
    fig, axes = plt.subplots(len(files), 5, figsize=(7.16, 1.55 * len(files)))
    for i, f in enumerate(files):
        d = np.load(os.path.join(sdir, f), allow_pickle=True)
        tname = [k for k in P if k.startswith(f.replace("samples_", "").replace(".npz", ""))][0]
        labels = P[tname]["classes"]
        for j in range(5):
            ax = axes[i, j]
            ax.imshow(d["tiles"][j])
            t, p, c = int(d["true"][j]), int(d["pred"][j]), float(d["conf"][j])
            for s in ax.spines.values():
                s.set_edgecolor("#2a9d8f" if t == p else "#c1121f")
                s.set_linewidth(2)
                s.set_visible(True)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"{labels[p]} ({c:.2f})", fontsize=6)
            if j == 0:
                ax.set_ylabel(tname.split(" ", 1)[0], fontsize=8)
    fig.suptitle("Five sample records per dataset with predicted class and confidence "
                 "(border: green = correct, red = error)", fontsize=7.6, y=1.0)
    fig.tight_layout()
    save(fig, "fig19_samples.png")


if __name__ == "__main__":
    # each figure needs some experiment output; a missing input only skips that figure
    def _run(fn):
        try:
            return fn()
        except Exception as exc:          # noqa: BLE001
            print(f"[skip] {fn.__name__}: {type(exc).__name__}: {exc}")
            return None

    for fn in [fig_pareto2d, fig_pareto3d, fig_convergence, fig_hv_box, fig_indicators]:
        _run(fn)
    be = _run(fig_runtime)
    if be is not None:
        print(f"break-even evaluator cost: {be:.1f} ms per call")
    for fn in [fig_ablation]:
        _run(fn)
