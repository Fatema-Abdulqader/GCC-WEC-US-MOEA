"""
08_classification.py
====================
Nexus risk-stratification layer.

Four screening tasks are derived from the public datasets:

  T1  OWID energy panel   : country-year power-sector nexus regime (4 classes)
  T2  World Bank WDI      : country-year water-carbon stress regime (4 classes)
  T3  NASA POWER          : city-month thermal-hydrological stress regime (4 classes)
  T4  WRI power plants    : generating-asset archetype (4 classes)

Nine classifiers are compared under stratified 5-fold cross-validation. All
reported confusion matrices are pooled out-of-fold (OOF) predictions, i.e. every
record is predicted exactly once by a model that never saw it.
"""
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
FIG = os.path.abspath(os.path.join(HERE, "..", "figures", "samples"))
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

CLASS_NAMES = ["Low", "Moderate", "High", "Critical"]
SEED = 42


def quartile_labels(score, names=CLASS_NAMES):
    q = pd.qcut(score, 4, labels=False, duplicates="drop")
    return np.asarray(q, int), names


def _norm(s):
    s = np.asarray(s, float)
    lo, hi = np.nanpercentile(s, 2), np.nanpercentile(s, 98)
    return np.clip((s - lo) / max(hi - lo, 1e-9), 0, 1)


# ------------------------------------------------------------------ datasets
def task_owid():
    df = pd.read_csv(os.path.join(DATA, "D1_owid_gcc.csv"))
    df = df[df.year >= 2005].copy()
    cols = ["carbon_intensity_elec", "fossil_share_elec", "renewables_share_elec",
            "energy_per_capita", "energy_per_gdp", "per_capita_electricity",
            "low_carbon_share_elec", "year"]
    df = df.dropna(subset=cols)
    feats = df[cols].copy()
    feats["year"] = feats["year"] - 2000
    nsi = (0.35 * _norm(df.carbon_intensity_elec) + 0.25 * _norm(df.fossil_share_elec)
           + 0.25 * _norm(1 - df.renewables_share_elec / 100) + 0.15 * _norm(df.energy_per_capita))
    y, _ = quartile_labels(nsi)
    return feats.values, y, [c.replace("_", " ") for c in cols], df.reset_index(drop=True)


def task_wdi():
    df = pd.read_csv(os.path.join(DATA, "D2_wdi_gcc.csv"))
    df["log_stress"] = np.log1p(df["freshwater_withdrawal_pct_internal"].clip(lower=0))
    cols = ["log_stress", "freshwater_withdrawal_km3", "co2_per_capita_t",
            "energy_use_per_capita_kgoe", "gdp_per_capita_usd", "urban_population_pct",
            "renewable_energy_consumption_pct", "energy_imports_pct"]
    df = df.dropna(subset=["log_stress", "co2_per_capita_t", "energy_use_per_capita_kgoe"])
    feats = df[cols].copy()
    feats["renewable_energy_consumption_pct"] = feats["renewable_energy_consumption_pct"].fillna(0)
    feats["energy_imports_pct"] = feats["energy_imports_pct"].fillna(0)
    nsi = (0.35 * _norm(df.log_stress) + 0.30 * _norm(df.co2_per_capita_t)
           + 0.20 * _norm(df.energy_use_per_capita_kgoe)
           + 0.15 * _norm(1 - feats["renewable_energy_consumption_pct"] / 100))
    y, _ = quartile_labels(nsi)
    return feats.values, y, [c.replace("_", " ") for c in cols], df.reset_index(drop=True)


def task_power():
    df = pd.read_csv(os.path.join(DATA, "D3_nasa_power_gcc.csv"))
    cols = ["t2m_c", "t2m_max_c", "precip_mm_day", "ghi_kwh_m2_day", "rh_pct", "wind_ms"]
    feats = df[cols].copy()
    nsi = (0.40 * _norm(df.t2m_max_c) + 0.35 * _norm(1 - _norm(df.precip_mm_day))
           + 0.15 * _norm(df.ghi_kwh_m2_day) + 0.10 * _norm(1 - _norm(df.rh_pct)))
    y, _ = quartile_labels(nsi)
    return feats.values, y, [c.replace("_", " ") for c in cols], df


def task_plants():
    df = pd.read_csv(os.path.join(DATA, "D4_wri_powerplants_gcc.csv"))
    df["commissioning_year"] = pd.to_numeric(df["commissioning_year"], errors="coerce")
    df["age"] = (2023 - df["commissioning_year"]).clip(0, 60).fillna(20)
    df["gen"] = pd.to_numeric(df["estimated_generation_gwh_2017"], errors="coerce").fillna(0)
    df["gen_per_mw"] = df["gen"] / df["capacity_mw"].clip(lower=1)
    df["log_cap"] = np.log1p(df["capacity_mw"])
    df["fuel"] = df["primary_fuel"].where(df["primary_fuel"].isin(["Gas", "Oil", "Solar"]), "Other")
    keep = ["log_cap", "age", "latitude", "longitude", "gen_per_mw", "gen"]
    feats = df[keep].copy()
    feats["lat_norm"] = (df.latitude - 20) / 12
    feats["lon_norm"] = (df.longitude - 45) / 12
    X = feats.values
    classes = ["Gas", "Oil", "Solar", "Other"]
    y = df["fuel"].map({c: i for i, c in enumerate(classes)}).values
    return X, y, [c.replace("_", " ") for c in keep], df


TASKS = {"D1 OWID Energy": task_owid, "D2 World Bank WDI": task_wdi,
         "D3 NASA POWER": task_power, "D4 WRI Power Plants": task_plants}


# ------------------------------------------------------------------ models
def model_zoo(seed=SEED, n_class=4):
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
        "k-NN (k=7)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance")),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=seed)),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=1, random_state=seed, n_jobs=4),
        "Extra Trees": ExtraTreesClassifier(n_estimators=400, random_state=seed, n_jobs=4),
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.06, subsample=0.9,
                                 colsample_bytree=0.9, random_state=seed, n_jobs=4,
                                 objective="multi:softprob", num_class=n_class, verbosity=0),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4,
                                                             max_iter=2000, early_stopping=True,
                                                             random_state=seed)),
        "NexusStack (proposed)": StackingClassifier(
            estimators=[("rf", RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=4)),
                        ("xgb", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.06,
                                              random_state=seed, n_jobs=4, verbosity=0)),
                        ("mlp", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(96,),
                                                                              max_iter=1500,
                                                                              random_state=seed)))],
            final_estimator=LogisticRegression(max_iter=2000), cv=3, n_jobs=1),
    }


def evaluate(X, y, n_splits=5, seed=SEED):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    n_class = len(np.unique(y))
    rows, oof_store = [], {}
    for name, model in model_zoo(seed, n_class).items():
        oof = np.zeros(len(y), int)
        proba = np.zeros((len(y), n_class))
        t0 = time.time()
        for tr, te in skf.split(X, y):
            import copy
            m = copy.deepcopy(model)
            m.fit(X[tr], y[tr])
            oof[te] = m.predict(X[te])
            try:
                p = m.predict_proba(X[te])
                proba[te, : p.shape[1]] = p
            except Exception:
                pass
        dt = time.time() - t0
        cm = confusion_matrix(y, oof, labels=list(range(n_class)))
        try:
            auc = roc_auc_score(y, proba, multi_class="ovr", average="macro")
        except Exception:
            auc = np.nan
        rows.append({
            "task": None, "model": name,
            "accuracy": accuracy_score(y, oof),
            "precision_macro": precision_score(y, oof, average="macro", zero_division=0),
            "recall_macro": recall_score(y, oof, average="macro", zero_division=0),
            "f1_macro": f1_score(y, oof, average="macro", zero_division=0),
            "f1_weighted": f1_score(y, oof, average="weighted", zero_division=0),
            "kappa": cohen_kappa_score(y, oof),
            "auc_ovr": auc, "fit_time_s": dt,
        })
        oof_store[name] = {"oof": oof, "proba": proba, "cm": cm}
    return pd.DataFrame(rows), oof_store


# ------------------------------------------------------------------ sample tiles
def render_tile(vec, size=64):
    """Render a normalised feature vector as a square RGB tile (qualitative audit)."""
    v = _norm(vec)
    d = len(v)
    s = int(np.ceil(np.sqrt(d)))
    grid = np.zeros((s, s))
    grid.flat[:d] = v
    z = zoom(grid, size / s, order=1)
    z = (z - z.min()) / (z.max() - z.min() + 1e-9)
    import matplotlib.cm as cm
    rgb = cm.viridis(z)[..., :3]
    return (rgb * 255).astype(np.uint8)


def main():
    metrics_all, payload = [], {}
    for tname, fn in TASKS.items():
        X, y, feat_names, raw = fn()
        print(f"{tname}: X={X.shape} classes={np.bincount(y)}")
        m, oof = evaluate(X, y)
        m["task"] = tname
        metrics_all.append(m)
        best = oof["NexusStack (proposed)"]
        payload[tname] = {"X": X, "y": y, "features": feat_names, "cm": best["cm"],
                          "oof": best["oof"], "proba": best["proba"],
                          "classes": CLASS_NAMES if tname != "D4 WRI Power Plants"
                          else ["Gas", "Oil", "Solar", "Other"]}
        # five qualitative samples (one per class plus the most uncertain record)
        n_class = len(np.unique(y))
        picks = []
        for c in range(n_class):
            idx = np.where(y == c)[0]
            picks.append(int(idx[np.argmax(best["proba"][idx].max(axis=1))]))
        conf = best["proba"].max(axis=1)
        picks.append(int(np.argmin(conf)))
        picks = picks[:5]
        tiles = []
        for i in picks:
            tiles.append({"tile": render_tile(X[i]), "true": int(y[i]),
                          "pred": int(best["oof"][i]), "conf": float(conf[i]),
                          "features": X[i].tolist()})
        payload[tname]["samples"] = tiles
        np.savez_compressed(os.path.join(FIG, f"samples_{tname.split()[0]}.npz"),
                            tiles=np.array([t["tile"] for t in tiles]),
                            true=np.array([t["true"] for t in tiles]),
                            pred=np.array([t["pred"] for t in tiles]),
                            conf=np.array([t["conf"] for t in tiles]))
    df = pd.concat(metrics_all, ignore_index=True)
    df.to_csv(os.path.join(RES, "classification_metrics.csv"), index=False)
    with open(os.path.join(RES, "classification_payload.pkl"), "wb") as fh:
        import pickle
        pickle.dump(payload, fh)
    print(df.groupby("task")[["accuracy", "f1_macro", "auc_ovr"]].max().round(3))


if __name__ == "__main__":
    main()
