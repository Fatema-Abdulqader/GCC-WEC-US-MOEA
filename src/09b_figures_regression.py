"""
09b_figures_regression.py
=========================
Surrogate accuracy, residual diagnostics, learning curves, uncertainty
calibration and permutation-importance figures.

REVISION -- see CHANGES.md
  Fig. 7  learning curves for all eight surrogates (GP RBF / GP Matern added);
  Fig. 8  calibration by model and objective at the 90 % nominal level with the
          nominal level as a dashed line and the conservatism of the stack
          annotated (R1-C7), plus the CRPS panel;
  Fig. 9  permutation importance (relative increase in RMSE) instead of SHAP.
All figures are saved at 600 dpi.
"""
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
FIG = os.path.abspath(os.path.join(HERE, "..", "figures"))
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.labelsize": 8.5, "legend.fontsize": 7, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "savefig.dpi": 600, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linestyle": ":",
})
ISO_C = {"SAU": "#1b6a8a", "ARE": "#c8553d", "QAT": "#7b5e9e", "KWT": "#e0a458",
         "OMN": "#4c956c", "BHR": "#8d99ae"}
NAMES = {"SAU": "Saudi Arabia", "ARE": "UAE", "QAT": "Qatar", "KWT": "Kuwait",
         "OMN": "Oman", "BHR": "Bahrain"}
OBJ = ["Cost (ratio to baseline)", "CO$_2$ (ratio to baseline)", "Water (ratio to baseline)"]
OBJ_KEY = ["Cost", "CO$_2$", "Water"]
MCOL = {"Ridge": "#8d99ae", "GP-RBF": "#9ecae1", "GP-Matern": "#1b6a8a", "LightGBM": "#e0a458",
        "MLP": "#7b5e9e", "RF": "#4c956c", "XGBoost": "#c8553d", "UQ-Ensemble": "#111111"}
MLAB = {"Ridge": "Ridge", "GP-RBF": "GP (RBF)", "GP-Matern": "GP (Matérn)", "LightGBM": "LightGBM",
        "MLP": "MLP", "RF": "RF", "XGBoost": "XGBoost", "UQ-Ensemble": "UQ-Ensemble"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def payload():
    with open(os.path.join(RES, "regression_payload.pkl"), "rb") as fh:
        return pickle.load(fh)


def fig_scatter():
    P = payload()
    Yte, preds, iso = P["Yte"], P["preds"], P["iso_te"]
    keys = P.get("obj_key", OBJ_KEY)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45))
    for j, ax in enumerate(axes):
        y = Yte[:, j]
        p = preds[keys[j]]["UQ-Ensemble"]
        for c in ISO_C:
            m = iso == c
            ax.scatter(y[m], p[m], s=11, alpha=0.75, color=ISO_C[c], label=NAMES[c], lw=0)
        lim = [min(y.min(), p.min()) * 0.97, max(y.max(), p.max()) * 1.02]
        ax.plot(lim, lim, "k--", lw=0.8)
        r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
        rmse = np.sqrt(np.mean((y - p) ** 2))
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(f"({chr(97 + j)}) {['Cost', 'CO$_2$', 'Water'][j]}")
        ax.set_xlabel("high-fidelity value")
        if j == 0:
            ax.set_ylabel("surrogate prediction")
        ax.text(0.05, 0.92, f"$R^2$ = {r2:.3f}\nRMSE = {rmse:.3f}", transform=ax.transAxes,
                fontsize=7, va="top", bbox=dict(fc="white", ec="#cccccc", lw=0.5, pad=2.5))
    axes[0].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    save(fig, "fig05_regression_scatter.png")


def fig_residuals():
    P = payload()
    keys = P.get("obj_key", OBJ_KEY)
    y, p, iso = P["Yte"][:, 0], P["preds"][keys[0]]["UQ-Ensemble"], P["iso_te"]
    r = y - p
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.4))
    axes[0, 0].hist(r, bins=22, color="#1b6a8a", alpha=0.8, density=True, edgecolor="white")
    xs = np.linspace(r.min(), r.max(), 200)
    axes[0, 0].plot(xs, stats.norm.pdf(xs, r.mean(), r.std()), "r-", lw=1.2)
    axes[0, 0].set_title("(a) Residual distribution")
    axes[0, 0].set_xlabel("residual")
    axes[0, 0].set_ylabel("density")
    axes[0, 1].scatter(p, r, s=11, color="#c8553d", alpha=0.7, lw=0)
    axes[0, 1].axhline(0, color="k", lw=0.8)
    axes[0, 1].set_title("(b) Residuals vs prediction")
    axes[0, 1].set_xlabel("predicted cost ratio")
    axes[0, 1].set_ylabel("residual")
    stats.probplot(r, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("(c) Normal Q-Q plot")
    axes[1, 0].get_lines()[0].set_markersize(3)
    axes[1, 0].get_lines()[0].set_color("#7b5e9e")
    data = [r[iso == c] for c in ISO_C]
    bp = axes[1, 1].boxplot(data, tick_labels=[NAMES[c] for c in ISO_C], patch_artist=True, widths=0.55)
    for patch, c in zip(bp["boxes"], ISO_C):
        patch.set_facecolor(ISO_C[c])
        patch.set_alpha(0.75)
    axes[1, 1].axhline(0, color="k", lw=0.8)
    axes[1, 1].set_title("(d) Residuals by country")
    axes[1, 1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    save(fig, "fig06_residuals.png")


def fig_learning():
    df = pd.read_csv(os.path.join(RES, "regression_learning_curve.csv"))
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for name, g in df.groupby("model"):
        s = g.groupby("n_train").R2.agg(["mean", "std"])
        ax.errorbar(s.index, s["mean"], yerr=s["std"], marker="o", ms=3, lw=1.2, capsize=2,
                    color=MCOL.get(name, "k"), label=MLAB.get(name, name),
                    zorder=5 if name == "UQ-Ensemble" else 3)
    ax.set_xscale("log")
    ax.set_xlabel("training designs")
    ax.set_ylabel("test $R^2$ (mean over objectives)")
    ax.set_title("Surrogate learning curves")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    save(fig, "fig07_learning_curves.png")


def fig_calibration():
    """(a) PICP by model and objective, nominal level dashed; (b) CRPS.  R1-C7."""
    df = pd.read_csv(os.path.join(RES, "regression_calibration.csv"))
    models = ["GP-RBF", "RF", "MLP", "UQ-Ensemble"]
    labels = [MLAB[m] for m in models]
    colors = [MCOL[m] for m in models]
    width = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6))
    sub90 = df[df.level == 0.9]
    for k, (m, c) in enumerate(zip(models, colors)):
        s = sub90[sub90.model == m]
        x = np.arange(3) + (k - 1.5) * width
        axes[0].bar(x, s.PICP.values, width, color=c, label=labels[k], alpha=0.9,
                    edgecolor="black", linewidth=0.6 if m == "UQ-Ensemble" else 0)
        axes[1].bar(x, s.CRPS.values, width, color=c, alpha=0.9,
                    edgecolor="black", linewidth=0.6 if m == "UQ-Ensemble" else 0)
    axes[0].axhline(0.90, color="r", ls="--", lw=1.1, label="nominal 90 %")
    for ax in axes:
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(["Cost", "CO$_2$", "Water"])
    axes[0].set_ylabel("empirical coverage (PICP)")
    axes[0].set_title("(a) Coverage at the 90 % nominal level")
    axes[0].set_ylim(0, 1.12)
    axes[0].legend(fontsize=5.8, ncol=2, loc="lower left")
    uq = sub90[sub90.model == "UQ-Ensemble"].PICP.mean()
    axes[0].annotate(f"stack: {uq * 100:.1f} %\n(+{(uq - 0.9) * 100:.1f} pp)",
                     xy=(1.3, uq), xytext=(1.45, 0.30), fontsize=6.5,
                     arrowprops=dict(arrowstyle="->", lw=0.6))
    axes[1].set_ylabel("CRPS (lower is better)")
    axes[1].set_title("(b) Continuous ranked probability score")
    fig.tight_layout()
    save(fig, "fig08_calibration.png")


def fig_importance():
    path = os.path.join(RES, "permutation_importance.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    order = df[df.objective == "Cost"].sort_values("rel_importance").feature.tolist()
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.9), sharey=True)
    cols = {"Cost": "#1b6a8a", "CO$_2$": "#c8553d", "Water": "#4c956c"}
    for ax, obj in zip(axes, ["Cost", "CO$_2$", "Water"]):
        s = df[df.objective == obj].set_index("feature").loc[order]
        ax.barh(s.index, s.rel_importance, color=cols[obj], alpha=0.85)
        ax.set_xlabel("relative importance")
        ax.set_title(f"({chr(97 + ['Cost', 'CO$_2$', 'Water'].index(obj))}) {obj}")
        ax.set_xlim(0, 1.05)
    fig.tight_layout()
    save(fig, "fig09_permutation_importance.png")


if __name__ == "__main__":
    for fn in [fig_scatter, fig_residuals, fig_learning, fig_calibration, fig_importance]:
        try:
            fn()
        except Exception as exc:      # noqa: BLE001
            print(f"[skip] {fn.__name__}: {type(exc).__name__}: {exc}")
