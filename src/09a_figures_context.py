"""
09a_figures_context.py
======================
Contextual figures: framework schematic, study area, dataset overview and
baseline nexus indicators.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
FIG = os.path.abspath(os.path.join(HERE, "..", "figures"))
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "figure.dpi": 120, "savefig.dpi": 600,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": ":",
})
C = {"saudi": "#1b6a8a", "uae": "#c8553d", "qatar": "#7b5e9e", "kuwait": "#e0a458",
     "oman": "#4c956c", "bahrain": "#8d99ae"}
ISO_C = {"SAU": C["saudi"], "ARE": C["uae"], "QAT": C["qatar"], "KWT": C["kuwait"],
         "OMN": C["oman"], "BHR": C["bahrain"]}
NAMES = {"SAU": "Saudi Arabia", "ARE": "UAE", "QAT": "Qatar", "KWT": "Kuwait",
         "OMN": "Oman", "BHR": "Bahrain"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ framework
def fig_framework():
    fig, ax = plt.subplots(figsize=(7.16, 4.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec):
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                           fc=fc, ec=ec, lw=1.1, zorder=2)
        ax.add_patch(b)
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=8.2,
                fontweight="bold", color="#1d1d1d", zorder=3)
        ax.text(x + w / 2, y + h / 2 - 0.18, body, ha="center", va="center", fontsize=6.9,
                color="#333333", zorder=3, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#444444"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                     lw=1.1, color=color, zorder=1))

    box(0.1, 4.55, 2.1, 1.45, "Public data (D1-D4)",
        "OWID energy; World Bank WDI;\nNASA POWER; WRI plants", "#eef4f8", "#1b6a8a")
    box(0.1, 2.55, 2.1, 1.45, "Harmonisation",
        "153 country-years, 720 city-months,\n161 generating units", "#eef4f8", "#1b6a8a")
    box(0.1, 0.55, 2.1, 1.45, "Uncertainty set",
        "8 main scenarios: solar, demand,\ngas price, RO SEC, recharge", "#fdf1e7", "#c8553d")
    box(2.65, 2.35, 2.25, 2.1, "High-fidelity WEC model",
        "hourly dispatch (8760 h)\n+ desalination energy\n+ water balance\n+ cost/CO$_2$ accounting",
        "#eaf3ee", "#4c956c")
    box(5.35, 3.75, 2.15, 1.55, "UQ surrogate",
        "RF + XGBoost + MLP\nvariance decomposition\n+ conformal calibration",
        "#f3eef8", "#7b5e9e")
    box(5.35, 1.65, 2.15, 1.75, "US-MOEA",
        "NSGA-II on $\\mu+\\lambda\\sigma$\nMC-EHVI batch infill\ntrust-region + screening",
        "#f3eef8", "#7b5e9e")
    box(7.95, 2.35, 1.95, 2.1, "Decision layer",
        "Pareto set, knee point,\ncountry comparison",
        "#fdf1e7", "#c8553d")
    box(7.95, 4.85, 1.95, 1.15, "Outputs", "designs, $\\Delta$CO$_2$,\n$\\Delta$water, runtime", "#ffffff", "#8d99ae")

    arrow(2.2, 5.2, 2.65, 4.2)
    arrow(2.2, 3.2, 2.65, 3.3)
    arrow(2.2, 1.3, 2.65, 2.6)
    arrow(4.9, 3.6, 5.35, 4.3)
    arrow(4.9, 3.0, 5.35, 2.6)
    arrow(7.5, 4.3, 5.35, 3.6)
    arrow(7.5, 2.4, 7.95, 3.0)
    arrow(8.9, 4.45, 8.9, 4.85)
    ax.text(5.0, 0.25, "Evaluation budget: 300 high-fidelity calls (proposed) vs up to 5,000 (direct MOEAs)",
            ha="center", fontsize=7.4, style="italic", color="#555555")
    save(fig, "fig01_framework.png")


# ------------------------------------------------------------------ study area
def fig_map():
    params = json.load(open(os.path.join(DATA, "country_params.json")))
    d3 = pd.read_csv(os.path.join(DATA, "D3_nasa_power_gcc.csv"))
    coords = {"SAU": (24.71, 46.68), "ARE": (24.45, 54.38), "QAT": (25.29, 51.53),
              "KWT": (29.38, 47.98), "OMN": (23.59, 58.38), "BHR": (26.23, 50.59)}
    fig, ax = plt.subplots(figsize=(7.16, 4.2))
    ax.add_patch(Rectangle((34, 15), 26, 17.5, fc="#f7f3ea", ec="#cfc6b5", lw=0.8, zorder=0))
    ax.add_patch(Rectangle((34, 15), 26, 4.2, fc="#e8f0f4", ec="none", zorder=0))
    sc = None
    for iso, (lat, lon) in coords.items():
        p = params[iso]
        ghi = d3[d3.iso_code == iso].ghi_kwh_m2_day.mean()
        sc = ax.scatter(lon, lat, s=p["elec_gen_twh"] * 9, c=[ghi], cmap="YlOrRd",
                        vmin=5.0, vmax=6.2, edgecolor="#333333", lw=1.1, zorder=3)
        ax.annotate(f"{NAMES[iso]}\n{p['elec_gen_twh']:.0f} TWh | {p['water_stress_ratio']:.0f}x",
                    (lon, lat), xytext=(0, -26), textcoords="offset points", ha="center",
                    fontsize=7.2, color="#222222")
    ax.set_xlim(34, 60)
    ax.set_ylim(15, 32.5)
    ax.set_xlabel("Longitude ($^\\circ$E)")
    ax.set_ylabel("Latitude ($^\\circ$N)")
    ax.set_title("GCC study area: bubble area $\\propto$ 2023 electricity generation; colour = mean GHI")
    cb = fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.03)
    cb.set_label("GHI (kWh m$^{-2}$ d$^{-1}$)")
    ax.text(34.6, 15.6, "Arabian Gulf", fontsize=7, style="italic", color="#4a7c94")
    ax.grid(alpha=0.2)
    save(fig, "fig02_study_area.png")


# ------------------------------------------------------------------ datasets
def fig_datasets():
    d1 = pd.read_csv(os.path.join(DATA, "D1_owid_gcc.csv"))
    d2 = pd.read_csv(os.path.join(DATA, "D2_wdi_gcc.csv"))
    d3 = pd.read_csv(os.path.join(DATA, "D3_nasa_power_gcc.csv"))
    d4 = pd.read_csv(os.path.join(DATA, "D4_wri_powerplants_gcc.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.0))
    for iso in ISO_C:
        s = d1[d1.iso_code == iso]
        axes[0, 0].plot(s.year, s.carbon_intensity_elec, color=ISO_C[iso], lw=1.3, label=NAMES[iso])
        s2 = d2[d2.iso_code == iso]
        axes[0, 1].plot(s2.year, s2.freshwater_withdrawal_pct_internal, color=ISO_C[iso], lw=1.3)
        s3 = d3[d3.iso_code == iso].groupby("year").t2m_max_c.mean()
        axes[1, 0].plot(s3.index, s3.values, color=ISO_C[iso], lw=1.3, marker="o", ms=2.5)
    axes[0, 0].set_title("(a) D1: electricity carbon intensity")
    axes[0, 0].set_ylabel("g CO$_2$ kWh$^{-1}$")
    axes[0, 0].legend(ncol=2, fontsize=6.5, loc="upper right")
    axes[0, 1].set_title("(b) D2: freshwater withdrawal / IRWR")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_ylabel("ratio (log scale)")
    axes[1, 0].set_title("(c) D3: mean daily maximum temperature")
    axes[1, 0].set_ylabel("$^\\circ$C")
    axes[1, 0].set_xlabel("year")
    g = d4.groupby(["country", "primary_fuel"]).capacity_mw.sum().unstack(fill_value=0)
    g = g.reindex([c for c in ["SAU", "ARE", "QAT", "KWT", "OMN", "BHR"] if c in g.index])
    bottom = np.zeros(len(g))
    for fuel, col in zip(g.columns, ["#8d99ae", "#c8553d", "#e0a458", "#4c956c", "#7b5e9e"]):
        axes[1, 1].bar([NAMES[i] for i in g.index], g[fuel].values, bottom=bottom, label=fuel, color=col)
        bottom += g[fuel].values
    axes[1, 1].set_title("(d) D4: installed capacity by fuel")
    axes[1, 1].set_ylabel("MW")
    axes[1, 1].tick_params(axis="x", rotation=30, labelsize=7)
    axes[1, 1].legend(fontsize=6.5)
    for ax in axes.ravel():
        ax.grid(alpha=0.25)
    fig.tight_layout()
    save(fig, "fig03_datasets.png")


# ------------------------------------------------------------------ baseline
def fig_baseline():
    params = json.load(open(os.path.join(DATA, "country_params.json")))
    isos = ["SAU", "ARE", "QAT", "KWT", "OMN", "BHR"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5))
    x = np.arange(len(isos))
    ws = [min(params[i]["water_stress_ratio"], 40) for i in isos]
    axes[0].bar(x, ws, color=[ISO_C[i] for i in isos])
    axes[0].set_yscale("log")
    axes[0].set_title("Water stress ratio")
    axes[0].set_ylabel("withdrawal / IRWR")
    ci = [params[i]["carbon_intensity_g_kwh"] for i in isos]
    axes[1].bar(x, ci, color=[ISO_C[i] for i in isos])
    axes[1].set_title("Power carbon intensity")
    axes[1].set_ylabel("g CO$_2$ kWh$^{-1}$")
    mix = np.array([[params[i]["fuel_shares"].get(f, 0) * 100 for f in ["gas", "oil", "solar", "wind"]]
                    for i in isos])
    bottom = np.zeros(len(isos))
    for k, (f, col) in enumerate(zip(["Gas", "Oil", "Solar", "Wind"],
                                     ["#8d99ae", "#c8553d", "#e0a458", "#4c956c"])):
        axes[2].bar(x, mix[:, k], bottom=bottom, label=f, color=col)
        bottom += mix[:, k]
    axes[2].set_title("Generation mix (2023)")
    axes[2].set_ylabel("%")
    axes[2].legend(fontsize=6, ncol=2)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([NAMES[i] for i in isos], rotation=40, ha="right", fontsize=6.8)
    fig.tight_layout()
    save(fig, "fig04_baseline.png")


if __name__ == "__main__":
    fig_framework()
    fig_map()
    fig_datasets()
    fig_baseline()
