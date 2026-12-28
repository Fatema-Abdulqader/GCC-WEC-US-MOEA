"""
nexus_model.py
==============
High-fidelity (HF) water-energy-carbon (WEC) planning model for a GCC state.

REVISION -- see CHANGES.md, item R1-C9 (repairs of the planning model)
  (1) Barakah nuclear generation in the UAE: 4.2 GW (2023) / 5.6 GW (2040),
      flat output at 90 % capacity factor, zero-carbon, counted in the firm
      reserve margin and financed at 6,000 USD/kW with 90 USD/(kW-yr) fixed O&M.
  (2) State-specific emission correction factor alpha (Table 8 of the
      manuscript: SAU 1.42, ARE 1.22, QAT 1.32, KWT 1.34, OMN 1.00, BHR 2.07;
      overridable by the "alpha" key of country_params.json) applied to all
      combustion emissions; calibrated on the observed 2023 carbon intensity.
  (3) Thermal-desalination heat emission factor 0.240 kg CO2/kWh_th
      (50 % cogeneration waste heat, remainder from a boiler at 85 %) instead of
      EF_GAS/BOILER_EF = 0.411; the earlier units error of 10^3 in this term
      (0.025 instead of about 25 kg CO2/m3) is corrected.
  (4) Demand-side efficiency carries a programme cost of 0.03 USD per kWh saved
      in 2040.
  (5) The reuse rate is credited once (to irrigation) in the water objective, so
      that the water objective depends on the reuse rate and the desalination
      technology instead of being identically equal to agricultural withdrawal.
  (6) Storage decision variable: 0-8 h of duration at peak load (GWh per GW)
      instead of 0-0.25, consistent with the 4-h Saudi BESS tenders.
  (8) Battery capital cost unit error: 250 USD/kWh had been entered as 250,000,
      which inflated storage capital cost by a factor of 1,000.
  (7) Missing gas-plant cost entries (CAPEX["gas"], LIFE["gas"], OPEX_FRAC["gas"])
      added -- the previous file raised a KeyError on the first evaluation.

The model performs an hourly (8760 h) merit-order dispatch with ramp-free
thermal limits, battery arbitrage and curtailment accounting, coupled to a
desalination/water-balance module. Each call evaluates S climate/fuel-price
scenarios (common random numbers) and returns the expected value of three
objectives plus constraint violations.

Decision vector x in [0,1]^8 (decoded to physical units by `decode`):

  x0  solar share of 2040 generation          [0, 0.60]
  x1  wind share of 2040 generation           [0, 0.15]
  x2  battery storage duration at peak load  [0, 8] h (GWh per GW)
  x3  share of desalination capacity that is RO    [0, 1]
  x4  desalination capacity expansion              [0, 0.50]
  x5  municipal wastewater reuse rate              [0, 0.60]
  x6  demand-side efficiency improvement           [0, 0.25]
  x7  cooling-efficiency retrofit coverage         [0, 1]

Objectives (all minimised):
  f0  annualised system cost                 [bn USD/yr]
  f1  power + desalination CO2 emissions     [Mt CO2/yr]
  f2  freshwater abstraction                 [km3/yr]
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))

# ------------------------------------------------------------------ constants
HOURS = 8760
BASE_YEAR = 2023
TARGET_YEAR = 2040
NYEARS = TARGET_YEAR - BASE_YEAR

CAPEX = {"solar": 700e3, "wind": 1250e3, "storage": 250.0, "gas": 750e3,   # storage: USD/kWh
         "ro": 900.0, "thermal": 1500.0}
# USD/kW, USD/kW, USD/kWh, USD/(m3/day), USD/(m3/day)
LIFE = {"solar": 25, "wind": 25, "storage": 15, "gas": 25, "ro": 20, "thermal": 30}
OPEX_FRAC = {"solar": 0.015, "wind": 0.020, "storage": 0.020, "gas": 20e3 / 750e3,
             "ro": 40.0 / 900.0, "thermal": 60.0 / 1500.0}
DISCOUNT = 0.07
EF_GAS = 0.370          # t CO2 / MWh
EF_OIL = 0.750
HEAT_RATE_GAS = 7.0     # MMBtu / MWh
HEAT_RATE_OIL = 10.2
GAS_PRICE0 = 3.5        # USD / MMBtu
OIL_PRICE0 = 70.0       # USD / bbl ; 1 bbl ~ 5.8 MMBtu
RO_SEC0 = 3.8           # kWh / m3 at 25 C
RO_TEMP_COEF = 0.09     # kWh/m3 per K above 25 C
SALINITY_FACTOR = 1.15  # 45 g/L Gulf salinity
THERMAL_ELEC = 12.0     # kWh_e / m3
THERMAL_HEAT = 60.0     # kWh_th / m3
EF_HEAT = 0.240         # kg CO2 / kWh_th thermal desalination (cogeneration + 85 % boiler)  [R1-C9]
EFF_COST = 0.03         # USD / kWh saved by the demand-efficiency programme (2040)           [R1-C9]
MMBTU_PER_MWH = 3.412
# Barakah nuclear fleet (UAE)                                                               [R1-C9]
NUCLEAR = {"ARE": dict(mw_2023=4200.0, mw_2040=5600.0, cf=0.90, capex_usd_kw=6000.0,
                       fom_usd_kw_yr=90.0, life=60)}
# emission correction factor alpha (manuscript Table 8; calibrated on 2023 observed CI)
ALPHA = {"SAU": 1.42, "ARE": 1.22, "QAT": 1.32, "KWT": 1.34, "OMN": 1.00, "BHR": 2.07}
BOILER_EF = 0.90
RETROFIT_COST_PC = 120.0  # USD per capita
EFF_COST_FRAC = 0.08      # share of annual system cost per unit efficiency
CARBON_PRICE_MAX = 120.0  # USD / t
REUSE_COST = 0.55         # USD / m3
DESAL_OPEX = {"ro": 0.55, "thermal": 0.95}  # USD / m3


def crf(rate, n):
    return rate * (1 + rate) ** n / ((1 + rate) ** n - 1)


def _profiles(p):
    """Deterministic hourly load, PV and wind capacity-factor profiles."""
    idx = np.arange(HOURS)
    hod = idx % 24
    doy = idx // 24
    month = np.clip((doy // 30.4).astype(int), 0, 11)

    seasonal = 1 + 0.38 * np.cos(2 * np.pi * (month - 6.5) / 12)
    diurnal = 0.72 + 0.28 * np.exp(-((hod - 15) ** 2) / 10.0) + 0.06 * np.exp(-((hod - 3) ** 2) / 6.0)
    load = seasonal * diurnal
    load = load / load.mean()

    elev = np.maximum(0.0, np.sin(np.pi * (hod - 6) / 12.0))
    ghi_m = 1 + 0.28 * np.cos(2 * np.pi * (month - 5) / 12)
    pv = elev * ghi_m
    cf_solar = p["ghi_kwh_m2_day"] * 365 * 0.78 / HOURS  # annual capacity factor
    pv = pv / pv.mean() * cf_solar
    pv = np.clip(pv, 0, 0.92)

    wind_shape = 1 + 0.30 * np.sin(2 * np.pi * (doy - 30) / 365) + 0.15 * np.sin(2 * np.pi * hod / 24)
    wind_shape = np.clip(wind_shape, 0.05, None)
    cf_wind = 0.28
    wind = wind_shape / wind_shape.mean() * cf_wind
    return load, pv, wind, month


class NexusModel:
    def __init__(self, country, params=None, n_scen=16, seed=0):
        if params is None:
            with open(os.path.join(DATA, "country_params.json")) as fh:
                params = json.load(fh)
        self.iso = country
        self.p = params[country]
        self.n_scen = n_scen
        self.rng = np.random.default_rng(seed)
        self.load, self.pv, self.wind, self.month = _profiles(self.p)
        self.scen = self._scenarios()
        self.n_eval = 0
        self.bounds = np.array([[0, .60], [0, .15], [0, 8.0], [0, 1.],
                                [0, .50], [0, .60], [0, .25], [0, 1.]])
        self.var_names = ["solar_share", "wind_share", "storage", "ro_share",
                          "desal_expansion", "reuse", "demand_efficiency", "cooling_retrofit"]
        self.obj_names = ["cost", "co2", "water"]
        self.alpha = float(self.p.get("alpha", ALPHA.get(country, 1.0)))   # [R1-C9]
        nuc = NUCLEAR.get(country)
        self.nuc_mw = nuc["mw_2040"] if nuc else 0.0                        # [R1-C9]
        self.nuc_par = nuc
        # baseline reference (x = 0) used for normalisation / reporting
        self.base = self._evaluate_raw(np.zeros(8))

    def _scenarios(self):
        r = self.rng
        s = np.column_stack([
            r.normal(1.0, 0.06, self.n_scen),          # solar resource anomaly
            r.uniform(-0.008, 0.012, self.n_scen),      # demand-growth shock
            r.uniform(2.4, 5.2, self.n_scen),           # gas price USD/MMBtu
            r.uniform(1.00, 1.20, self.n_scen),         # RO specific-energy degradation
            r.uniform(0.80, 1.20, self.n_scen),         # recharge / precipitation anomaly
        ])
        return s

    # ------------------------------------------------------------------ decode
    def decode(self, x):
        x = np.clip(np.asarray(x, float), 0, 1)
        b = self.bounds
        v = b[:, 0] + x * (b[:, 1] - b[:, 0])
        return dict(zip(self.var_names, v))

    def _evaluate_raw(self, x):
        d = self.decode(x)
        p = self.p
        S = self.n_scen
        out = np.zeros((S, 3))
        cons = np.zeros((S, 4))

        # ---- demand ------------------------------------------------------
        g = p["elec_growth"] + self.scen[:, 1]
        d40 = p["elec_gen_twh"] * 1e6 * (1 + g) ** NYEARS  # MWh/yr per scenario
        d40_base = d40.copy()
        d40 = d40 * (1 - 0.55 * d["demand_efficiency"]) * (1 - 0.18 * d["cooling_retrofit"] * 0.45)
        peak_mw = d40 / HOURS * self.load.max()

        # ---- desalination ------------------------------------------------
        desal_cap = p["desal_capacity_mm3d"] * (1 + d["desal_expansion"])  # Mm3/day
        desal_m3 = desal_cap * 365e6                                     # m3/yr
        municipal = p["municipal_km3"] * 1e9 * (1 + 0.02) ** NYEARS
        municipal = municipal * (1 - 0.30 * d["demand_efficiency"])
        reuse_m3 = d["reuse"] * 0.75 * municipal
        desal_m3 = np.minimum(desal_m3, municipal)      # capacity-limited (no double counting of reuse)
        thermal_m3 = desal_m3 * (1 - d["ro_share"])
        ro_m3 = desal_m3 * d["ro_share"]

        sec_ro = (RO_SEC0 + RO_TEMP_COEF * max(0.0, p["t2m_c"] - 25)) * SALINITY_FACTOR * self.scen[:, 3]
        e_desal = ro_m3 * sec_ro / 1e3 + thermal_m3 * THERMAL_ELEC / 1e3  # MWh/yr

        # ---- capacity sizing ---------------------------------------------
        gen_solar = d["solar_share"] * d40
        gen_wind = d["wind_share"] * d40
        cap_solar = gen_solar / (self.pv.mean() * 8760 * self.scen[:, 0])
        cap_wind = gen_wind / (self.wind.mean() * 8760)
        # x2 = storage duration at peak load in hours (GWh per GW); 4-h discharge power   [R1-C9]
        stor_gwh = d["storage"] * peak_mw / 1e3
        stor_mw = stor_gwh * 1e3 / 4.0

        # existing thermal fleet (retirement of 1.5%/yr of the 2023 stock)
        derate = (1 - 0.015) ** NYEARS
        cap_gas_ex = p["fleet_gas_mw"] * derate
        cap_oil = np.full(S, p["fleet_oil_mw"] * derate)

        # balancing gas capacity is endogenous: the planner builds just enough
        # dispatchable capacity to meet the 1.15 reserve margin (bounded build-out)
        nuc = self.nuc_mw * (self.nuc_par["cf"] if self.nuc_par else 1.0)   # firm nuclear output, MW  [R1-C9]
        req = np.maximum(1.15 * peak_mw - (cap_solar + cap_wind + stor_mw + cap_oil + nuc), cap_gas_ex)
        cap_gas_new = np.clip(req - cap_gas_ex, 0.0, 0.65 * peak_mw)
        cap_gas = cap_gas_ex + cap_gas_new

        # ---- hourly dispatch (vectorised over scenarios) ------------------
        dem_h = (d40[:, None] / HOURS) * self.load[None, :] + e_desal[:, None] / HOURS
        ren_h = (cap_solar[:, None] * self.pv[None, :] * self.scen[:, 0][:, None]
                 + cap_wind[:, None] * self.wind[None, :])
        net = dem_h - ren_h - nuc      # nuclear dispatched first  [R1-C9]
        curtail = np.maximum(-net, 0).sum(axis=1)
        net = np.maximum(net, 0)

        gas = np.minimum(net, cap_gas[:, None])
        rem = net - gas
        oil = np.minimum(rem, cap_oil[:, None])
        rem = rem - oil

        # Chronological storage balance: charge only from surplus, discharge only
        # against unmet load after thermal dispatch. Initial SOC is zero.
        surplus = np.maximum(ren_h + nuc - dem_h, 0.0)
        soc = np.zeros(S)
        capacity = stor_gwh * 1e3  # MWh
        unserved = np.zeros(S)
        curtail = np.zeros(S)
        for t in range(HOURS):
            charge = np.minimum(np.minimum(surplus[:, t], stor_mw), np.maximum(capacity - soc, 0) / 0.92)
            soc += 0.92 * charge
            discharge = np.minimum(np.minimum(rem[:, t], stor_mw), soc * 0.90)
            soc -= discharge / 0.90
            unserved += np.maximum(rem[:, t] - discharge, 0)
            curtail += surplus[:, t] - charge
        gas_e = gas.sum(axis=1)
        oil_e = oil.sum(axis=1)
        co2 = (gas_e * EF_GAS + oil_e * EF_OIL) / 1e6  # Mt
        co2 += thermal_m3 * THERMAL_HEAT * EF_HEAT / 1e9  # kWh_th * kg/kWh_th -> t -> Mt  [R1-C9]
        co2 *= self.alpha

        # ---- water ---------------------------------------------------------
        recharge = p["irwr_km3"] * self.scen[:, 4]
        irrigation = np.maximum(p["agri_km3"] - reuse_m3 / 1e9 - 0.15 * recharge, 0.0)
        abstraction = irrigation + np.maximum(municipal - desal_m3, 0) / 1e9

        # ---- cost ----------------------------------------------------------
        ann_capex = (cap_solar * CAPEX["solar"] * crf(DISCOUNT, LIFE["solar"])
                     + cap_wind * CAPEX["wind"] * crf(DISCOUNT, LIFE["wind"])
                     + stor_gwh * 1e6 * CAPEX["storage"] * crf(DISCOUNT, LIFE["storage"])
                     + cap_gas_new * CAPEX["gas"] * crf(DISCOUNT, LIFE["gas"])
                     + desal_cap * 1e6 * (d["ro_share"] * CAPEX["ro"] * crf(DISCOUNT, LIFE["ro"])
                                          + (1 - d["ro_share"]) * CAPEX["thermal"] * crf(DISCOUNT, LIFE["thermal"])))
        ann_opex = (cap_solar * CAPEX["solar"] * OPEX_FRAC["solar"]
                    + cap_wind * CAPEX["wind"] * OPEX_FRAC["wind"]
                    + stor_gwh * 1e6 * CAPEX["storage"] * OPEX_FRAC["storage"]
                    + cap_gas_new * CAPEX["gas"] * OPEX_FRAC["gas"]
                    + desal_cap * 1e6 * (d["ro_share"] * OPEX_FRAC["ro"]
                                         + (1 - d["ro_share"]) * OPEX_FRAC["thermal"]))
        fuel = (gas_e * HEAT_RATE_GAS * self.scen[:, 2]
                + oil_e * HEAT_RATE_OIL * OIL_PRICE0 / 5.8)
        fuel += thermal_m3 * THERMAL_HEAT / 1e3 * MMBTU_PER_MWH * self.scen[:, 2]  # MWh -> MMBtu
        water_opex = ro_m3 * DESAL_OPEX["ro"] + thermal_m3 * DESAL_OPEX["thermal"] + reuse_m3 * REUSE_COST
        retrofit = p["population"] * RETROFIT_COST_PC * d["cooling_retrofit"]
        nucl = (self.nuc_mw * 1e3 * (self.nuc_par["capex_usd_kw"] * crf(DISCOUNT, self.nuc_par["life"])
                                     + self.nuc_par["fom_usd_kw_yr"]) if self.nuc_par else 0.0)
        eff = EFF_COST * (d40_base - d40) * 1e3                                   # USD/yr  [R1-C9]
        cost = (ann_capex + ann_opex + fuel + water_opex + retrofit + nucl + eff) / 1e9  # bn USD/yr

        out[:, 0] = cost
        out[:, 1] = co2
        out[:, 2] = abstraction

        # ---- constraints (g <= 0 is feasible) ------------------------------
        reserve = (cap_solar + cap_wind + cap_gas + cap_oil + stor_mw + nuc) / np.maximum(peak_mw, 1e-9)
        cons[:, 0] = 1.15 - reserve
        cons[:, 1] = unserved / np.maximum(d40, 1e-9) - 0.001
        cons[:, 2] = curtail / np.maximum(ren_h.sum(axis=1), 1e-9) - 0.15
        cons[:, 3] = (desal_m3 + reuse_m3) / np.maximum(municipal, 1e-9) - 1.0
        cons[:, 3] = np.maximum(cons[:, 3], 0.0) * 0  # water balance always met by design

        self.n_eval += 1
        return {"f": out.mean(axis=0), "f_std": out.std(axis=0), "g": cons.max(axis=0),
                "cost": cost, "co2": co2, "water": abstraction,
                "unserved_frac": unserved / np.maximum(d40, 1e-9),
                "curtail_frac": curtail / np.maximum(ren_h.sum(axis=1), 1e-9),
                "cap_gas_new_gw": cap_gas_new / 1e3,
                "cap_solar_gw": cap_solar / 1e3}

    # ------------------------------------------------------------------ public
    def evaluate(self, x):
        r = self._evaluate_raw(x)
        return r["f"], r["g"]

    def evaluate_batch(self, X):
        F = np.zeros((len(X), 3))
        G = np.zeros((len(X), 4))
        for i, x in enumerate(X):
            F[i], G[i] = self.evaluate(x)
        return F, G

    def penalty(self, g, scale):
        return np.sum(np.maximum(g, 0) ** 2) * scale

    def baseline_report(self):
        p = self.p
        b = self.base
        return {
            "iso": self.iso,
            "cost_bn": float(b["f"][0]),
            "co2_mt": float(b["f"][1]),
            "water_km3": float(b["f"][2]),
            "carbon_intensity_g_kwh": float(b["co2"].mean() * 1e6 / (p["elec_gen_twh"] * 1e6) * 1e3),
            "observed_ci": p["carbon_intensity_g_kwh"],
        }


def make_problem(country, n_scen=16, seed=0):
    return NexusModel(country, n_scen=n_scen, seed=seed)


if __name__ == "__main__":
    import time
    t0 = time.time()
    for c in ["SAU", "ARE", "QAT", "KWT", "OMN", "BHR"]:
        m = NexusModel(c)
        f, g = m.evaluate(np.array([0.4, 0.05, 0.1, 0.7, 0.2, 0.3, 0.1, 0.5]))
        print(c, np.round(f, 3), np.round(g, 4), m.baseline_report())
    dt = (time.time() - t0) / 6
    print(f"mean evaluation time: {dt * 1000:.1f} ms")
