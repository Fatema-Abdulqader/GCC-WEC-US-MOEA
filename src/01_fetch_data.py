"""
01_fetch_data.py
================
Acquire the four public datasets used in the study:

  D1  OWID Energy Dataset (Our World in Data / Ember / EI Statistical Review)
  D2  World Bank World Development Indicators (WDI) REST API
  D3  NASA POWER monthly climatology (MERRA-2 / CERES reanalysis) for six GCC capitals
  D4  WRI Global Power Plant Database (plant-level inventory)

All sources are open access. Raw files are cached in ../data so that the
pipeline is fully reproducible offline after the first run.
"""
import io
import json
import os
import time
import urllib.parse
import urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
os.makedirs(DATA, exist_ok=True)

GCC_ISO3 = ["SAU", "ARE", "QAT", "KWT", "OMN", "BHR"]
GCC_NAMES = {
    "SAU": "Saudi Arabia", "ARE": "United Arab Emirates", "QAT": "Qatar",
    "KWT": "Kuwait", "OMN": "Oman", "BHR": "Bahrain",
}
CAPITALS = {  # capital, lat, lon (NASA POWER point query)
    "SAU": ("Riyadh", 24.7136, 46.6753),
    "ARE": ("Abu Dhabi", 24.4539, 54.3773),
    "QAT": ("Doha", 25.2854, 51.5310),
    "KWT": ("Kuwait City", 29.3759, 47.9774),
    "OMN": ("Muscat", 23.5880, 58.3829),
    "BHR": ("Manama", 26.2285, 50.5860),
}


def _get(url, tries=4, timeout=120):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research-pipeline"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as exc:  # pragma: no cover - network retry
            print(f"  retry {k + 1}/{tries}: {exc}")
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"Failed to download {url}")


# --------------------------------------------------------------------------- D1
def fetch_owid():
    path = os.path.join(DATA, "owid-energy-data.csv")
    if not os.path.exists(path):
        url = "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"
        print("D1: downloading OWID energy dataset ...")
        with open(path, "wb") as fh:
            fh.write(_get(url))
    df = pd.read_csv(path)
    df = df[df["iso_code"].isin(GCC_ISO3)].copy()
    df = df[df["year"] >= 2000]
    keep = ["country", "year", "iso_code", "population", "gdp",
            "primary_energy_consumption", "energy_per_capita", "energy_per_gdp",
            "electricity_generation", "electricity_demand", "per_capita_electricity",
            "renewables_share_elec", "low_carbon_share_elec", "carbon_intensity_elec",
            "fossil_share_elec", "solar_share_elec", "wind_share_elec", "gas_share_elec",
            "oil_share_elec", "coal_share_elec", "nuclear_share_elec", "hydro_share_elec",
            "solar_electricity", "wind_electricity", "gas_electricity", "oil_electricity",
            "greenhouse_gas_emissions", "methane_emissions", "nitrous_oxide_emissions"]
    keep = [c for c in keep if c in df.columns]
    out = df[keep].sort_values(["iso_code", "year"]).reset_index(drop=True)
    out.to_csv(os.path.join(DATA, "D1_owid_gcc.csv"), index=False)
    print(f"D1: {out.shape[0]} country-year rows, {out.shape[1]} variables -> D1_owid_gcc.csv")
    return out


# --------------------------------------------------------------------------- D2
WDI_INDICATORS = {
    "ER.H2O.FWTL.ZS": "freshwater_withdrawal_pct_internal",
    "ER.H2O.FWTL.K3": "freshwater_withdrawal_km3",
    "ER.H2O.INTR.K3": "internal_renewable_freshwater_km3",
    "SP.POP.TOTL": "population_wdi",
    "SP.URB.TOTL.IN.ZS": "urban_population_pct",
    "NY.GDP.MKTP.CD": "gdp_usd",
    "NY.GDP.PCAP.CD": "gdp_per_capita_usd",
    "EG.ELC.RNEW.ZS": "renewable_elec_pct",
    "EG.FEC.RNEW.ZS": "renewable_energy_consumption_pct",
    "EG.USE.PCAP.KG.OE": "energy_use_per_capita_kgoe",
    "EN.GHG.CO2.PC.CE.AR5": "co2_per_capita_t",
    "EG.ELC.ACCS.ZS": "electricity_access_pct",
    "EG.IMP.CONS.ZS": "energy_imports_pct",
    "AG.LND.IRIG.AG.ZS": "irrigated_land_pct_cropland",
}


def fetch_wdi():
    path = os.path.join(DATA, "D2_wdi_gcc.csv")
    if os.path.exists(path):
        out = pd.read_csv(path)
        print(f"D2: cached {out.shape}")
        return out
    frames = []
    for code, name in WDI_INDICATORS.items():
        url = (f"https://api.worldbank.org/v2/country/{';'.join(GCC_ISO3)}/indicator/{code}"
               f"?format=json&per_page=2000&date=2000:2024")
        print(f"D2: {code} -> {name}")
        raw = json.loads(_get(url))
        rows = raw[1] if len(raw) > 1 and raw[1] else []
        for r in rows:
            if r["value"] is None:
                continue
            frames.append({"iso_code": r["countryiso3code"], "year": int(r["date"]),
                           "indicator": name, "value": float(r["value"])})
        time.sleep(0.4)
    long = pd.DataFrame(frames)
    long.to_csv(os.path.join(DATA, "D2_wdi_gcc_long.csv"), index=False)
    wide = long.pivot_table(index=["iso_code", "year"], columns="indicator",
                            values="value").reset_index()
    wide.columns.name = None
    wide.to_csv(path, index=False)
    print(f"D2: {wide.shape} -> D2_wdi_gcc.csv")
    return wide


# --------------------------------------------------------------------------- D3
POWER_PARAMS = ["T2M", "T2M_MAX", "PRECTOTCORR", "ALLSKY_SFC_SW_DWN", "RH2M", "WS2M"]


def fetch_power():
    path = os.path.join(DATA, "D3_nasa_power_gcc.csv")
    if os.path.exists(path):
        out = pd.read_csv(path)
        print(f"D3: cached {out.shape}")
        return out
    frames = []
    for iso, (city, lat, lon) in CAPITALS.items():
        url = ("https://power.larc.nasa.gov/api/temporal/monthly/point?"
               + urllib.parse.urlencode({
                   "parameters": ",".join(POWER_PARAMS), "community": "RE",
                   "longitude": lon, "latitude": lat, "start": 2015, "end": 2024,
                   "format": "JSON"}))
        print(f"D3: {city}")
        raw = json.loads(_get(url))
        par = raw["properties"]["parameter"]
        for ym, t in par["T2M"].items():
            if ym.endswith("13"):
                continue
            frames.append({"iso_code": iso, "city": city, "ym": ym,
                           "year": int(ym[:4]), "month": int(ym[4:6]),
                           "t2m_c": t, "t2m_max_c": par["T2M_MAX"][ym],
                           "precip_mm_day": par["PRECTOTCORR"][ym],
                           "ghi_kwh_m2_day": par["ALLSKY_SFC_SW_DWN"][ym],
                           "rh_pct": par["RH2M"][ym], "wind_ms": par["WS2M"][ym]})
        time.sleep(1.0)
    out = pd.DataFrame(frames)
    out.to_csv(path, index=False)
    print(f"D3: {out.shape} -> D3_nasa_power_gcc.csv")
    return out


# --------------------------------------------------------------------------- D4
def fetch_wri():
    path = os.path.join(DATA, "D4_wri_powerplants_gcc.csv")
    if os.path.exists(path):
        out = pd.read_csv(path)
        print(f"D4: cached {out.shape}")
        return out
    url = ("https://raw.githubusercontent.com/wri/global-power-plant-database/master/"
           "output_database/global_power_plant_database.csv")
    print("D4: downloading WRI Global Power Plant Database (~60 MB) ...")
    raw = _get(url, timeout=300)
    df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    df = df[df["country"].isin(GCC_ISO3)].copy()
    df.to_csv(path, index=False)
    print(f"D4: {df.shape} -> D4_wri_powerplants_gcc.csv")
    return df


if __name__ == "__main__":
    fetch_owid()
    fetch_wdi()
    fetch_power()
    try:
        fetch_wri()
    except Exception as exc:
        print(f"D4 unavailable: {exc}")
    print("Done.")
