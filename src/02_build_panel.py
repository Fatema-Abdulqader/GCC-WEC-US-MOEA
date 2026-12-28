"""
02_build_panel.py
=================
Harmonise D1-D4 into (i) a country-year panel and (ii) a set of calibrated
country parameters that drive the water-energy-carbon (WEC) planning model.

Outputs
-------
data/panel_gcc.csv          country-year panel (2000-2023) with derived features
data/country_params.json    baseline (2023) parameters for the six GCC states
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))

GCC = ["SAU", "ARE", "QAT", "KWT", "OMN", "BHR"]
NAMES = {"SAU": "Saudi Arabia", "ARE": "United Arab Emirates", "QAT": "Qatar",
         "KWT": "Kuwait", "OMN": "Oman", "BHR": "Bahrain"}

# Installed seawater desalination capacity (million m3/day), compiled from
# national utility statistics and the desalination literature. Used only as a
# baseline stock; the optimisation decides the 2040 expansion and technology mix.
DESAL_CAPACITY_MM3D = {"SAU": 8.0, "ARE": 5.0, "KWT": 2.6, "QAT": 1.6, "OMN": 1.5, "BHR": 0.6}

# Municipal water demand (m3/capita/year) - Gulf utilities report 250-500 l/c/d.
MUNICIPAL_DEMAND = {"SAU": 165, "ARE": 190, "QAT": 200, "KWT": 180, "OMN": 150, "BHR": 175}


def main():
    d1 = pd.read_csv(os.path.join(DATA, "D1_owid_gcc.csv"))
    d2 = pd.read_csv(os.path.join(DATA, "D2_wdi_gcc.csv"))
    d3 = pd.read_csv(os.path.join(DATA, "D3_nasa_power_gcc.csv"))
    d4 = pd.read_csv(os.path.join(DATA, "D4_wri_powerplants_gcc.csv"))

    # ---- D3 -> annual climate features ------------------------------------
    d3["days"] = d3["ym"].astype(str).str[4:6].astype(int).map(
        lambda m: [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1])
    d3["cdd"] = np.maximum(0.0, d3["t2m_c"] - 18.0) * d3["days"]
    clim = d3.groupby(["iso_code", "year"]).agg(
        ghi=("ghi_kwh_m2_day", "mean"), t2m=("t2m_c", "mean"),
        tmax=("t2m_max_c", "mean"), precip=("precip_mm_day", "mean"),
        rh=("rh_pct", "mean"), wind=("wind_ms", "mean"), cdd=("cdd", "sum")).reset_index()

    # ---- D4 -> fleet features ---------------------------------------------
    d4["commissioning_year"] = pd.to_numeric(d4["commissioning_year"], errors="coerce")
    d4["age"] = 2023 - d4["commissioning_year"]
    fleet = d4.groupby(["country", "primary_fuel"]).agg(
        n=("gppd_idnr", "count"), cap=("capacity_mw", "sum"), age=("age", "mean")).reset_index()
    fleet_wide = fleet.pivot_table(index="country", columns="primary_fuel",
                                   values="cap", aggfunc="sum").fillna(0.0)
    fleet_wide.columns = [f"cap_{c.lower()}" for c in fleet_wide.columns]
    fleet_wide["fleet_age"] = d4.groupby("country")["age"].mean()
    fleet_wide["n_plants"] = d4.groupby("country")["gppd_idnr"].count()
    fleet_wide = fleet_wide.reset_index().rename(columns={"country": "iso_code"})

    # ---- merge D1 + D2 -----------------------------------------------------
    d1 = d1.rename(columns={"country": "country_name"})
    panel = d1.merge(d2, on=["iso_code", "year"], how="outer")
    panel = panel.merge(clim, on=["iso_code", "year"], how="left")
    panel = panel.merge(fleet_wide, on="iso_code", how="left")
    panel["country_name"] = panel["iso_code"].map(NAMES)
    panel = panel.sort_values(["iso_code", "year"]).reset_index(drop=True)

    # within-country interpolation of slow-moving indicators, then edge fill
    num = panel.select_dtypes(include=[np.number]).columns
    panel[num] = panel.groupby("iso_code")[num].transform(
        lambda s: s.interpolate(limit_direction="both"))

    # derived nexus indicators
    panel["water_stress_ratio"] = panel["freshwater_withdrawal_km3"] / panel["internal_renewable_freshwater_km3"].replace(0, np.nan)
    panel["fossil_share_elec"] = panel["fossil_share_elec"].fillna(100 - panel["renewables_share_elec"])
    panel["renewable_share_elec"] = panel["renewables_share_elec"]
    panel["co2_intensity_elec"] = panel["carbon_intensity_elec"]
    panel["elec_per_capita_mwh"] = panel["per_capita_electricity"] / 1e3
    panel["water_per_capita_m3"] = panel["freshwater_withdrawal_km3"] * 1e9 / panel["population_wdi"]
    panel["decoupling_index"] = panel["gdp_per_capita_usd"] / panel["co2_per_capita_t"].replace(0, np.nan)
    panel.to_csv(os.path.join(DATA, "panel_gcc.csv"), index=False)
    print(f"panel: {panel.shape}")

    # ---- calibrated 2023 country parameters --------------------------------
    base_year = 2023
    params = {}
    for iso in GCC:
        sub = panel[(panel.iso_code == iso)]
        row = sub[sub.year == base_year]
        if row.empty or pd.isna(row["electricity_generation"].iloc[0]):
            row = sub.dropna(subset=["electricity_generation"]).tail(1)
        r = row.iloc[0]
        prev = sub[sub.year == base_year - 5].iloc[0] if len(sub[sub.year == base_year - 5]) else r

        gen = float(r["electricity_generation"])  # TWh
        growth = float(np.clip(((gen / max(prev["electricity_generation"], 1e-6)) ** (1 / 5) - 1), 0.005, 0.08))
        shares = {}
        for f in ["gas", "oil", "coal", "solar", "wind", "hydro", "nuclear"]:
            v = r.get(f"{f}_electricity", np.nan)
            shares[f] = float(0.0 if pd.isna(v) else v) / max(gen, 1e-6)
        tot = sum(shares.values())
        shares = {k: v / tot for k, v in shares.items()} if tot > 0 else {"gas": 0.7, "oil": 0.3}

        params[iso] = {
            "name": NAMES[iso],
            "year": int(r["year"]),
            "population": float(r["population_wdi"]),
            "gdp_per_capita": float(r["gdp_per_capita_usd"]),
            "elec_gen_twh": gen,
            "elec_growth": growth,
            "elec_per_capita_mwh": float(r["elec_per_capita_mwh"]),
            "carbon_intensity_g_kwh": float(r["carbon_intensity_elec"]),
            "fuel_shares": shares,
            "water_withdrawal_km3": float(r["freshwater_withdrawal_km3"]),
            "irwr_km3": float(r["internal_renewable_freshwater_km3"]),
            "water_stress_ratio": float(r["water_stress_ratio"]),
            "urban_pop_pct": float(r["urban_population_pct"]),
            "desal_capacity_mm3d": DESAL_CAPACITY_MM3D[iso],
            "municipal_demand_m3cap": MUNICIPAL_DEMAND[iso],
            "ghi_kwh_m2_day": float(r["ghi"]),
            "t2m_c": float(r["t2m"]),
            "cdd": float(r["cdd"]),
            "precip_mm_day": float(r["precip"]),
            "fleet_gas_mw": float(r.get("cap_gas", 0.0)),
            "fleet_oil_mw": float(r.get("cap_oil", 0.0)),
            "fleet_solar_mw": float(r.get("cap_solar", 0.0)),
            "fleet_age": float(r["fleet_age"]) if not pd.isna(r["fleet_age"]) else 15.0,
        }

    # derive peak demand (GW) and split water demand into municipal / agricultural
    for iso, p in params.items():
        annual_twh = p["elec_gen_twh"]
        peak_gw = annual_twh * 1e3 / (8760 * 0.55)  # 55% annual load factor
        p["peak_demand_gw"] = float(peak_gw)
        municipal = p["population"] * p["municipal_demand_m3cap"] / 1e9
        total = p["water_withdrawal_km3"]
        p["water_demand_km3"] = float(total)
        p["municipal_km3"] = float(min(municipal, total))
        p["agri_km3"] = float(max(total - municipal, 0.05 * total))
        if not np.isfinite(p["irwr_km3"]) or p["irwr_km3"] <= 0:
            p["irwr_km3"] = 0.02  # Kuwait: negligible internal renewable freshwater

    with open(os.path.join(DATA, "country_params.json"), "w") as fh:
        json.dump(params, fh, indent=2)

    show = pd.DataFrame(params).T[["elec_gen_twh", "carbon_intensity_g_kwh", "water_stress_ratio",
                                   "desal_capacity_mm3d", "ghi_kwh_m2_day", "peak_demand_gw"]]
    print(show.round(3).to_string())


if __name__ == "__main__":
    main()
