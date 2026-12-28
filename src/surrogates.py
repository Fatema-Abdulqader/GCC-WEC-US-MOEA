"""
surrogates.py
=============
Surrogate models for the WEC planning model, uncertainty quantification and
calibration utilities.

Design space: 8 continuous decision variables + 6 one-hot country indicators
(14 inputs). Objectives are expressed as ratios to the country baseline so that
a single pooled surrogate can serve all six GCC states.

REVISION -- see CHANGES.md, items R1-C3, R1-C7, R1-C8
  * GPSurrogate: two kernels are now available.  ``kernel="rbf"`` is the original
    default (fixed RBF, length scale 1, no marginal-likelihood tuning); this is the
    "GP (RBF)" row of the regression table and the default GP of SAEA-GP / EHVI-BO /
    ParEGO.  ``kernel="matern", tune=True`` is a Matern 5/2 ARD kernel plus a
    WhiteKernel whose hyperparameters are maximised by marginal likelihood at
    *every* fit (R1-C3); this is the "GP (Matérn)" row and the tuned BO baselines.
  * UQEnsemble: members and hyperparameters now match the manuscript (XGBoost 200
    trees/depth 6/lr 0.05/subsample 0.9, random forest 150 trees/max_features 0.5,
    neural network with two hidden layers 96-48 trained with early stopping,
    itself a 3-member ensemble).  Weights are estimated by NNLS on a held-out
    slice C1 (equal weights if |C1| < 30) and re-normalised to sum to one;
    in-sample weights (the offline regression experiment) are optional (R1-C8).
    The predictive standard deviation separates member disagreement from the
    approximation residual (Eq. 5 of the manuscript), and the stack is calibrated
    by split conformal prediction on the disjoint slice C2 (R1-C7).
  * permutation_importance(): permutation importance replacing SHAP (Fig. 9).
"""
import warnings

import numpy as np
from scipy import stats
from scipy.stats import norm, qmc
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

COUNTRIES = ["SAU", "ARE", "QAT", "KWT", "OMN", "BHR"]


# ------------------------------------------------------------------ sampling
def lhs(n, d, seed=0):
    return qmc.LatinHypercube(d=d, seed=seed).random(n)


def one_hot(iso):
    v = np.zeros(6)
    v[COUNTRIES.index(iso)] = 1.0
    return v


def design_matrix(X, iso):
    return np.hstack([X, np.tile(one_hot(iso), (len(X), 1))])


# ------------------------------------------------------------------ metrics
def regression_metrics(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    rmse = float(np.sqrt(mean_squared_error(y, yhat)))
    mae = float(mean_absolute_error(y, yhat))
    r2 = float(r2_score(y, yhat))
    mape = float(np.mean(np.abs((y - yhat) / np.clip(np.abs(y), 1e-8, None))) * 100)
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "MAPE": mape}


def durbin_watson(resid):
    r = np.asarray(resid, float)
    return float(np.sum(np.diff(r) ** 2) / np.sum(r ** 2))


def breusch_pagan(resid, X):
    """Lagrange-multiplier test for heteroscedasticity (returns statistic, p)."""
    from scipy.stats import chi2
    e2 = np.asarray(resid) ** 2
    A = np.column_stack([np.ones(len(e2)), np.asarray(X)])
    beta, *_ = np.linalg.lstsq(A, e2, rcond=None)
    fit = A @ beta
    ssr = np.sum((e2 - fit) ** 2)
    sst = np.sum((e2 - e2.mean()) ** 2)
    r2 = 1 - ssr / max(sst, 1e-12)
    lm = len(e2) * r2
    return float(lm), float(chi2.sf(lm, df=A.shape[1] - 1))


def jarque_bera(resid):
    from scipy.stats import chi2
    r = np.asarray(resid, float)
    n = len(r)
    s = float(np.mean((r - r.mean()) ** 3) / (np.std(r) ** 3 + 1e-12))
    k = float(np.mean((r - r.mean()) ** 4) / (np.std(r) ** 4 + 1e-12))
    jb = n / 6 * (s ** 2 + (k - 3) ** 2 / 4)
    return float(jb), float(chi2.sf(jb, df=2))


def picp(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)))


def mpiw(lo, hi):
    return float(np.mean(hi - lo))


def crps_normal(y, mu, sd):
    sd = np.clip(sd, 1e-8, None)
    z = (y - mu) / sd
    return float(np.mean(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))


def nnls_weights(P, y):
    """Convex NNLS stacking weights (non-negative, re-normalised to sum to one)."""
    from scipy.optimize import nnls
    w, _ = nnls(np.asarray(P), np.asarray(y))
    return w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))


def permutation_importance(model, X, y, names=None, n_rep=10, seed=0):
    """Relative increase in RMSE when each input is shuffled (Fig. 9, replaces SHAP).

    The six country dummies are permuted as one block so that every permuted row
    remains a valid one-hot vector.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    base = np.sqrt(np.mean((y - model.predict(X)) ** 2))
    names = names or ["solar", "wind", "storage", "RO share", "desal. exp.", "reuse",
                      "demand eff.", "cooling"] + COUNTRIES
    blocks = [[j] for j in range(8)] + [list(range(8, 14))]
    out = []
    for name, cols in zip(names, blocks):
        inc = []
        for _ in range(n_rep):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
            inc.append(np.sqrt(np.mean((y - model.predict(Xp)) ** 2)) / base - 1)
        out.append((name, float(np.mean(inc))))
    mx = max(v for _, v in out)
    return [{"feature": n, "rel_rmse_increase": v, "rel_importance": v / max(mx, 1e-9)}
            for n, v in out]


# ------------------------------------------------------------------ models
class BaseSurrogate:
    name = "base"
    supports_uq = False

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X, return_std=False):
        raise NotImplementedError


class GPSurrogate(BaseSurrogate):
    """Gaussian-process surrogate.

    kernel="rbf"    : ConstantKernel * RBF(length_scale=1, fixed)   [original default]
    kernel="matern" : ConstantKernel * Matern(nu=2.5, ARD) + WhiteKernel
    tune=True       : hyperparameters maximised by marginal likelihood at every
                      fit (n_restarts_optimizer restarts); tune=False keeps the
                      fixed initial values (no marginal-likelihood tuning).
    """
    name = "GP"
    supports_uq = True

    def __init__(self, seed=0, kernel="rbf", tune=False, n_restarts=1):
        self.seed, self.kernel, self.tune, self.n_restarts = seed, kernel, tune, n_restarts
        self.name = f"GP-{kernel.upper()}" + ("-tuned" if tune else "")

    def fit(self, X, y):
        d = X.shape[1]
        if self.kernel == "rbf":
            k = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds="fixed")
        else:
            k = (ConstantKernel(1.0, (1e-2, 1e2))
                 * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e2), nu=2.5)
                 + WhiteKernel(1e-3, (1e-6, 1e-1)))
        self.xs = StandardScaler().fit(X)
        self.m = GaussianProcessRegressor(
            kernel=k, normalize_y=True, alpha=1e-8,
            optimizer="fmin_l_bfgs_b" if self.tune else None,
            n_restarts_optimizer=self.n_restarts if self.tune else 0,
            random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.m.fit(self.xs.transform(X), np.asarray(y, float))
        self.length_scales = self.m.kernel_.get_params().get("k2__length_scale", None) if self.tune else None
        return self

    def predict(self, X, return_std=False):
        mu, sd = self.m.predict(self.xs.transform(X), return_std=True)
        return (mu, sd + 1e-9) if return_std else mu


class RFSurrogate(BaseSurrogate):
    """Random forest (150 trees, max_features 0.5); spread = tree-to-tree s.d."""
    name = "RF"
    supports_uq = True

    def __init__(self, seed=0, n_estimators=150, max_features=0.5):
        self.seed, self.n_estimators, self.max_features = seed, n_estimators, max_features

    def fit(self, X, y):
        self.m = RandomForestRegressor(n_estimators=self.n_estimators, max_features=self.max_features,
                                       random_state=self.seed, n_jobs=-1).fit(X, y)
        self.resid_std = float(np.std(y - self.m.predict(X)))
        return self

    def predict(self, X, return_std=False):
        preds = np.stack([t.predict(X) for t in self.m.estimators_])
        mu = preds.mean(axis=0)
        sd = preds.std(axis=0) + 1e-6
        return (mu, sd) if return_std else mu


class XGBSurrogate(BaseSurrogate):
    """Gradient-boosted tree (XGBoost; 200 trees, depth 6, lr 0.05, subsample 0.9)."""
    name = "XGBoost"
    supports_uq = False

    def __init__(self, seed=0, **kw):
        self.seed = seed
        self.kw = dict(n_estimators=200, max_depth=6, learning_rate=0.05,
                       subsample=0.9, reg_lambda=1.0)
        self.kw.update(kw)

    def fit(self, X, y):
        from xgboost import XGBRegressor
        self.m = XGBRegressor(random_state=self.seed, n_jobs=4, tree_method="hist", **self.kw).fit(X, y)
        self.resid_std = float(np.std(y - self.m.predict(X)))
        return self

    def predict(self, X, return_std=False):
        mu = self.m.predict(X)
        return (mu, np.full(len(X), self.resid_std)) if return_std else mu


class LGBMSurrogate(XGBSurrogate):
    """LightGBM (added as a Table 4 baseline, R1-C3 / R1-C8)."""
    name = "LightGBM"

    def fit(self, X, y):
        from lightgbm import LGBMRegressor
        self.m = LGBMRegressor(random_state=self.seed, n_jobs=4, verbose=-1,
                               n_estimators=300, learning_rate=0.05, num_leaves=31).fit(X, y)
        self.resid_std = float(np.std(y - self.m.predict(X)))
        return self


class MLPSurrogate(BaseSurrogate):
    """Neural network: two hidden layers (96, 48), early stopping; 3-member ensemble."""
    name = "MLP"
    supports_uq = True

    def __init__(self, seed=0, members=3):
        self.seed, self.members = seed, members

    def fit(self, X, y):
        self.xs = StandardScaler().fit(X)
        self.ys = StandardScaler().fit(np.asarray(y).reshape(-1, 1))
        Xs = self.xs.transform(X)
        ys = self.ys.transform(np.asarray(y).reshape(-1, 1)).ravel()
        self.models = []
        for k in range(self.members):
            m = MLPRegressor(hidden_layer_sizes=(96, 48), activation="relu", alpha=1e-4,
                             learning_rate_init=1e-3, max_iter=500, early_stopping=True,
                             validation_fraction=0.15, n_iter_no_change=30, random_state=self.seed + k)
            m.fit(Xs, ys)
            self.models.append(m)
        return self

    def predict(self, X, return_std=False):
        Xs = self.xs.transform(X)
        P = np.stack([m.predict(Xs) for m in self.models])  # members x n
        mu = self.ys.inverse_transform(P.mean(axis=0).reshape(-1, 1)).ravel()
        sd = P.std(axis=0) * self.ys.scale_[0]
        return (mu, sd + 1e-6) if return_std else mu


class RidgeSurrogate(BaseSurrogate):
    name = "Ridge"

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        self.m = Ridge(alpha=1.0).fit(X, y)
        self.resid_std = float(np.std(y - self.m.predict(X)))
        return self

    def predict(self, X, return_std=False):
        mu = self.m.predict(X)
        return (mu, np.full(len(X), self.resid_std)) if return_std else mu


# ------------------------------------------------------------------ ensemble
class UQEnsemble(BaseSurrogate):
    """Heterogeneous NNLS-stacked ensemble surrogate (proposed).

    Split of the data at fit time (fractions of the archive):
        train        : members (XGB, RF, NN) are trained here
        C1 (weights): first half of the calibration indices -> NNLS weights w_k
                      (equal weights when |C1| < 30, as in the first optimiser
                      iterations); in-sample weights optional (offline regression)
        C2 (conformal): second half, disjoint from C1 -> residual s.d. sigma_res
                      and the split-conformal quantile q-hat at level 1 - alpha

    mu(z)    = sum_m w_m mu_m(z)
    sigma^2  = sum_m w_m (mu_m - mu)^2 + sigma_res^2                 (Eq. 5)
    sd(z)    = max(q-hat, 1) * sigma(z)                              (Eq. 6)
    interval : mu +/- q-hat * sigma(z)  (marginal coverage >= 1 - alpha)

    The calibration experiment (05_regression.py) additionally forms the
    normal-theory interval mu +/- z_{1-alpha/2} sd on top of the conformal scale;
    this over-covers, which is the 8.1-percentage-point conservatism reported in
    the manuscript (R1-C7).
    """
    name = "UQ-Ensemble"
    supports_uq = True

    def __init__(self, seed=0, conformal_alpha=0.10, calib_frac=0.3, members=None,
                 in_sample_weights=False, min_c1=30):
        self.seed = seed
        self.alpha = conformal_alpha
        self.calib_frac = calib_frac
        self.members_spec = members  # e.g. ["XGB", "RF", "NN"] (ablation factor M)
        self.in_sample_weights = in_sample_weights
        self.min_c1 = min_c1
        self.fit_log = None

    def _make_members(self):
        spec = self.members_spec or ["XGB", "RF", "NN"]
        out = []
        for k, s in enumerate(spec):
            if s == "GP":
                out.append(GPSurrogate(self.seed + k, kernel="matern", tune=True))
            elif s == "RF":
                out.append(RFSurrogate(self.seed + k))
            elif s == "XGB":
                out.append(XGBSurrogate(self.seed + k))
            elif s == "LGBM":
                out.append(LGBMSurrogate(self.seed + k))
            elif s == "NN":
                out.append(MLPSurrogate(self.seed + k))
            else:
                raise ValueError(s)
        return out

    def fit(self, X, y):
        y = np.asarray(y, float)
        n = len(X)
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(n)
        ncal = max(4, int(self.calib_frac * n))
        cal, tr = idx[:ncal], idx[ncal:]
        half = max(1, len(cal) // 2)
        c1, c2 = (tr if self.in_sample_weights else cal[:half]), cal[half:]
        self.members = [m.fit(X[tr], y[tr]) for m in self._make_members()]
        if len(c1) >= self.min_c1:
            P1 = np.array([m.predict(X[c1]) for m in self.members])
            self.w = nnls_weights(P1.T, y[c1])
        else:
            self.w = np.full(len(self.members), 1.0 / len(self.members))
        mu2, epi2 = self._raw(X[c2])
        self.resid_std = float(np.std(y[c2] - mu2)) if len(c2) > 2 else float(np.std(y[tr] - y[tr].mean()))
        sig2 = np.sqrt(epi2 ** 2 + self.resid_std ** 2)
        r = np.abs(y[c2] - mu2) / np.clip(sig2, 1e-6, None)
        level = min(1.0, (1 - self.alpha) * (1 + 1 / max(len(c2), 1)))
        self.q = float(np.quantile(r, level)) if len(r) else 1.0
        self.fit_log = {"weights": self.w.tolist(), "q": self.q, "resid_std": self.resid_std,
                        "n_train": int(len(tr)), "n_c1": int(len(c1)), "n_c2": int(len(c2))}
        return self

    def _raw(self, X):
        mus, sds = [], []
        for m in self.members:
            mu, sd = m.predict(X, return_std=True)
            mus.append(mu)
            sds.append(np.clip(sd, 1e-6, None))
        mus = np.array(mus)
        mu = self.w @ mus
        epi = np.sqrt(np.sum(self.w[:, None] * (mus - mu) ** 2, axis=0))
        return mu, epi

    def _sigma(self, X):
        mu, epi = self._raw(X)
        return mu, np.sqrt(epi ** 2 + self.resid_std ** 2)

    def predict(self, X, return_std=False):
        mu, sig = self._sigma(X)
        sd = max(self.q, 1.0) * sig
        return (mu, sd) if return_std else mu

    NORMAL_THEORY_Q = False   # True -> z_{1-alpha/2} * sigma (narrower, no finite-sample guarantee)

    def interval(self, X, alpha=None):
        """Split-conformal interval mu +/- q-hat * sigma (marginal coverage >= 1 - alpha).

        q-hat is the (1-alpha)(1+1/m) empirical quantile of |y - mu| / sigma on the
        second half of the calibration set.  On small calibration sets q-hat exceeds
        the normal quantile, so the interval is mildly conservative (8.1 pp at the
        90 % level).  Set NORMAL_THEORY_Q = True to use z_{1-alpha/2} * sigma.
        """
        mu, sig = self._sigma(X)
        alpha = 0.10 if alpha is None else alpha
        q = float(stats.norm.ppf(1 - alpha / 2)) if self.NORMAL_THEORY_Q else self.q
        return mu, mu - q * sig, mu + q * sig


MODELS = {
    "Ridge": lambda seed: RidgeSurrogate(seed),
    "GP": lambda seed: GPSurrogate(seed, kernel="rbf", tune=False),           # default RBF
    "GP-RBF": lambda seed: GPSurrogate(seed, kernel="rbf", tune=False),
    "GP-Matern": lambda seed: GPSurrogate(seed, kernel="matern", tune=True),  # tuned (R1-C3)
    "RF": lambda seed: RFSurrogate(seed),
    "XGBoost": lambda seed: XGBSurrogate(seed),
    "LightGBM": lambda seed: LGBMSurrogate(seed),
    "MLP": lambda seed: MLPSurrogate(seed),
    "UQ-Ensemble": lambda seed: UQEnsemble(seed),
}

# Row order of the regression table (Table 4 of the revised manuscript)
MODEL_NAMES = ["Ridge", "GP-RBF", "GP-Matern", "LightGBM", "MLP", "RF", "XGBoost", "UQ-Ensemble"]
LABELS = {"GP-RBF": "GP (RBF)", "GP-Matern": "GP (Mat\\'ern)", "UQ-Ensemble": "UQ-Ensemble",
          "LightGBM": "LightGBM", "Ridge": "Ridge", "RF": "RF", "MLP": "MLP", "XGBoost": "XGBoost"}


def get_model(name, seed=0, **kw):
    if name == "UQ-Ensemble":
        return UQEnsemble(seed, **kw)
    if name == "GP-Matern":
        return GPSurrogate(seed, kernel="matern", tune=True, **kw)
    return MODELS[name](seed)


if __name__ == "__main__":
    import time
    from nexus_model import NexusModel

    models = {c: NexusModel(c, n_scen=8) for c in COUNTRIES}
    X, Y = [], []
    t0 = time.time()
    for c in COUNTRIES:
        Xc = lhs(30, 8, seed=101 + 17 * COUNTRIES.index(c))   # deterministic (no salted hash())
        F, _ = models[c].evaluate_batch(Xc)
        b = models[c].base["f"]
        X.append(design_matrix(Xc, c))
        Y.append(F / b)
    X, Y = np.vstack(X), np.vstack(Y)
    print("dataset", X.shape, f"{time.time() - t0:.1f}s")
    for name in MODEL_NAMES:
        t = time.time()
        m = get_model(name).fit(X, Y[:, 1])
        p = m.predict(X)
        print(f"{name:12s} R2={r2_score(Y[:,1], p):.3f} t={time.time()-t:.2f}s")
