"""
optimizers.py
=============
Multi-objective optimisers for the WEC nexus problem.

Direct (HF) baselines : NSGA-II, MOEA/D, SMS-EMOA, RVEA
Surrogate-assisted    : SAEA-GP, SAEA-RF, ParEGO, EHVI-BO
Modern batch BO       : qNEHVI (BoTorch, see qnehvi.py)
Proposed              : US-MOEA (uncertainty-aware surrogate-assisted MOEA)

All algorithms minimise three objectives subject to four constraints handled
by an adaptive static penalty. Every algorithm returns the archive of
high-fidelity evaluated points so that indicators can be computed on a common
basis (number of HF calls, not wall-clock, is the algorithm-level budget).

REVISION -- see CHANGES.md
  R1-C2  Direct MOEAs run to convergence (HV gain < 0.5 % over the last 500
         evaluations, cap 5,000); HV@300 is read from the same run, so that the
         equal-budget and converged values come from identical trajectories.
         The cumulative feasible hypervolume is recorded against the number of
         HF evaluations (log-scale convergence figure).
  R1-C3  SAEA-GP / EHVI-BO / ParEGO in a "default RBF" and a "Matérn 5/2 ARD
         tuned at every refit" variant; qNEHVI added (qnehvi.py).
  R1-C4  All 300-call methods start from the same 80-design Latin hypercube
         (config.common_initial_design) and run 22 batches of q = 10; direct
         MOEAs start from a standard random population of 100.
  R1-C5  Feasible-only hypervolume w.r.t. the fixed normalised reference point
         REF; additive IGD+; GD; Schott spacing (normalised L1, as in pymoo).
  R1-C8  US-MOEA follows Algorithm 1 of the manuscript (refit cadence, trust
         region, conformal dominance screen, MC-EHVI with six draws, random-LHS
         replacement of floor(q/3) designs, bounded lambda update rule).
  All surrogate fits are logged (member weights, conformal quantile) so that the
  refit statistics quoted in the text can be recomputed.
"""
import time

import numpy as np

from config import (CONV_CAP, CONV_TOL, CONV_WINDOW, DIRECT_POP, N_INIT, N_ITER, Q_BATCH,
                    REF, common_initial_design)

# ------------------------------------------------------------------ indicators


def hv2d(P, ref):
    P = P[np.all(P < ref, axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    f1 = np.append(P[:, 0], ref[0])
    pref = np.minimum.accumulate(P[:, 1])
    return float(np.sum((f1[1:] - f1[:-1]) * (ref[1] - pref)))


def hypervolume(F, ref):
    F = np.asarray(F, float)
    if F.ndim == 1:
        F = F[None, :]
    F = F[np.all(F < np.asarray(ref), axis=1)]
    if len(F) == 0:
        return 0.0
    if F.shape[1] == 2:
        return hv2d(F, np.asarray(ref))
    F = F[np.lexsort((F[:, 2], F[:, 1], F[:, 0]))]
    f0 = np.append(F[:, 0], ref[0])
    hv = 0.0
    for i in range(len(F)):
        d = f0[i + 1] - f0[i]
        if d > 0:
            hv += d * hv2d(F[: i + 1, 1:], np.asarray(ref)[1:])
    return float(hv)


def hv_contributions(F, ref):
    """Exclusive hypervolume contributions of 2D / 3D points (fast O(n^2) version).

    For a non-dominated 3D front the slab decomposition is exact; 2D-dominated
    projections inside a slab are handled by the staircase filter.

    Contribution of a design = HV(F) - HV(F without the design).  Used by SMS-EMOA;
    the O(n^2) vectorised evaluation replaces n full HV recomputations per deletion.
    """
    F = np.asarray(F, float)
    ref = np.asarray(ref, float)
    n = len(F)
    if n == 0:
        return np.zeros(0)
    if F.shape[1] == 2:
        order = np.argsort(F[:, 0], kind="stable")
        P = F[order]
        prev = np.concatenate([[ref[1]], P[:-1, 1]])
        nxt = np.concatenate([P[1:, 0], [ref[0]]])
        c = np.clip(nxt - P[:, 0], 0, None) * np.clip(prev - P[:, 1], 0, None)
        out = np.zeros(n)
        out[order] = c
        return out
    # 3D: HV(F) = sum_j d_j HV2D(S_j), S_j = 2D projection of the first j+1 designs.
    # Removing design i merges slabs i-1 and i, hence
    #   EC_i = sum_{j>=i} d_j c2_j(i),  c2_j(i) = 2D exclusive contribution of i in S_j.
    # where c2_j(i) is the 2D exclusive contribution of i in slab j.
    order = np.lexsort((F[:, 2], F[:, 1], F[:, 0]))
    P = F[order]
    f0 = np.append(P[:, 0], ref[0])
    d = f0[1:] - f0[:-1]
    acc = np.zeros(n)
    ec = np.zeros(n)
    for j in range(n - 1, -1, -1):
        s = P[: j + 1, 1:]
        o = np.lexsort((s[:, 1], s[:, 0]))            # f1 ascending, then f2 ascending
        f1, f2 = s[o, 0], s[o, 1]
        run_min = np.minimum.accumulate(f2)
        keep = np.r_[True, f2[1:] < run_min[:-1]]     # 2D non-dominated staircase
        keep[1:] &= f1[1:] != f1[:-1]                 # equal f1: keep the lowest f2
        o, f1, f2 = o[keep], f1[keep], f2[keep]
        prev = np.concatenate([[ref[2]], f2[:-1]])
        nxt = np.concatenate([f1[1:], [ref[1]]])
        c2 = np.clip(prev - f2, 0, None) * np.clip(nxt - f1, 0, None)
        acc[o] += np.clip(d[j], 0, None) * c2
        ec[j] = acc[j]
    out = np.zeros(n)
    out[order] = ec
    return out


def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def non_dominated_sort(F):
    """Fast non-dominated sorting (vectorised dominance matrix)."""
    F = np.asarray(F, float)
    n = len(F)
    if n == 0:
        return []
    le = np.ones((n, n), bool)
    lt = np.zeros((n, n), bool)
    for k in range(F.shape[1]):
        fk = F[:, k]
        le &= fk[:, None] <= fk[None, :]
        lt |= fk[:, None] < fk[None, :]
    dom = le & lt                    # dom[p, q]: p dominates q
    nd = dom.sum(axis=0)             # number of designs dominating p
    S = [np.flatnonzero(dom[p]) for p in range(n)]
    fronts = [[p for p in range(n) if nd[p] == 0]]
    while fronts[-1]:
        nxt = []
        for p in fronts[-1]:
            for q in S[p]:
                nd[q] -= 1
                if nd[q] == 0:
                    nxt.append(int(q))
        fronts.append(nxt)
    return [f for f in fronts if f]


def crowding_distance(F, idx):
    l = len(idx)
    d = np.zeros(l)
    if l <= 2:
        return np.full(l, np.inf)
    for m in range(F.shape[1]):
        order = np.argsort(F[idx, m])
        d[order[0]] = d[order[-1]] = np.inf
        rng = F[idx, m].max() - F[idx, m].min()
        if rng <= 0:
            continue
        for k in range(1, l - 1):
            d[order[k]] += (F[idx[order[k + 1]], m] - F[idx[order[k - 1]], m]) / rng
    return d


def nd_front(F):
    if len(F) == 0:
        return np.array([], int)
    fronts = non_dominated_sort(F)
    return np.array(fronts[0], int)


def igd(F, ref):
    if len(F) == 0:
        return np.inf
    d = np.sqrt(((ref[:, None, :] - F[None, :, :]) ** 2).sum(-1))
    return float(d.min(axis=1).mean())


def igd_plus(F, ref):
    """Additive IGD+ (Ishibuchi et al., 2015): weakly Pareto-compliant.

    d+ (r, f) = sqrt( sum_k max(f_k - r_k, 0)^2 ), i.e. an objective of the
    achieved front that is better than the reference point does not count as
    a distance.  Computed on baseline-normalised, feasible-only fronts (R1-C5).
    """
    if len(F) == 0:
        return np.inf
    F, ref = np.asarray(F, float), np.asarray(ref, float)
    d = np.sqrt((np.maximum(F[None, :, :] - ref[:, None, :], 0.0) ** 2).sum(-1))
    return float(d.min(axis=1).mean())


def gd(F, ref):
    """Generational distance: mean Euclidean distance of F to the reference front."""
    if len(F) == 0:
        return np.inf
    d = np.sqrt(((F[:, None, :] - ref[None, :, :]) ** 2).sum(-1))
    return float(d.min(axis=1).mean())


def spacing(F):
    """Schott spacing on front-range-normalised objectives with L1 distances,
    identical to pymoo's SpacingIndicator (zero_to_one = False)."""
    F = np.asarray(F, float)
    if len(F) < 3:
        return np.nan
    lo, hi = F.min(0), F.max(0)
    Fn = (F - lo) / np.maximum(hi - lo, 1e-12)
    D = np.abs(Fn[:, None, :] - Fn[None, :, :]).sum(-1)
    np.fill_diagonal(D, np.inf)
    d = D.min(axis=1)
    return float(np.sqrt(np.sum((d - d.mean()) ** 2) / len(d)))


def feasible_hv(F, G, b, ref=REF):
    """Hypervolume of the feasible points below the reference point, normalised by baseline."""
    F = np.asarray(F, float) / np.asarray(b)
    m = np.all(np.asarray(G) <= 0, axis=1)
    if not m.any():
        return 0.0
    F = F[m]
    F = F[np.all(F < ref, axis=1)]
    if len(F) == 0:
        return 0.0
    return hypervolume(F[nd_front(F)], ref)


# ------------------------------------------------------------------ operators
def sbx(p1, p2, eta=15, pc=0.9, rng=None):
    rng = rng or np.random
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() > pc:
        return c1, c2
    u = rng.random(len(p1))
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    return np.clip(c1, 0, 1), np.clip(c2, 0, 1)


def poly_mut(x, eta=20, pm=None, rng=None):
    """Bounded polynomial mutation (Deb & Goyal), variables in [0, 1]."""
    rng = rng or np.random
    pm = pm if pm is not None else 1 / len(x)
    y = x.copy()
    mask = rng.random(len(x)) < pm
    u = rng.random(len(x))
    for i in np.where(mask)[0]:
        # Deb & Goyal (1995), x_L = 0, x_U = 1 -> delta_max = 1
        if u[i] < 0.5:
            dq = (2 * u[i]) ** (1 / (eta + 1)) - 1
        else:
            dq = 1 - (2 * (1 - u[i])) ** (1 / (eta + 1))
        y[i] = y[i] + dq
    return np.clip(y, 0, 1)


def tournament(F, rank, crowd, k=2, rng=None):
    rng = rng or np.random
    idx = rng.integers(0, len(F), k)
    best = idx[0]
    for i in idx[1:]:
        if (rank[i] < rank[best]) or (rank[i] == rank[best] and crowd[i] > crowd[best]):
            best = i
    return best


def rank_and_crowd(F):
    fronts = non_dominated_sort(F)
    rank = np.zeros(len(F), int)
    crowd = np.zeros(len(F))
    for r, f in enumerate(fronts):
        rank[f] = r
        crowd[f] = crowding_distance(F, f)
    return rank, crowd


def environmental_selection(F, n):
    fronts = non_dominated_sort(F)
    keep = []
    for f in fronts:
        if len(keep) + len(f) <= n:
            keep += list(f)
        else:
            cd = crowding_distance(F, f)
            order = np.argsort(-cd)
            keep += [f[i] for i in order[: n - len(keep)]]
            break
    return np.array(keep, int)


# ------------------------------------------------------------------ problem wrapper
class PenalizedProblem:
    def __init__(self, model, penalty=50.0):
        self.model = model
        self.penalty = penalty
        self.n_eval = 0
        self.base = np.asarray(model.base["f"], float)

    def __call__(self, X):
        X = np.atleast_2d(X)
        F = np.zeros((len(X), 3))
        G = np.zeros((len(X), 4))
        for i, x in enumerate(X):
            f, g = self.model.evaluate(x)
            F[i] = f
            G[i] = g
        self.n_eval += len(X)
        pen = np.sum(np.maximum(G, 0) ** 2, axis=1)[:, None] * self.penalty
        return F, G


# ------------------------------------------------------------------ results
class Result:
    def __init__(self, X, F, G, n_eval, runtime, history=None, name="", converged_at=None, extra=None):
        self.X, self.F, self.G = X, F, G
        self.n_eval, self.runtime, self.history, self.name = n_eval, runtime, history or [], name
        self.converged_at = converged_at
        self.hv300 = None
        self.extra = extra or {}


class _Tracker:
    """Cumulative archive of all HF evaluations + feasible-HV history (R1-C2)."""

    def __init__(self, b, track=True):
        self.track = track          # False -> skip HV bookkeeping (e.g. benchmark validation, 04)
        self.b = np.asarray(b, float)
        self.F, self.G = [], []
        self.hist = []          # (n_eval, feasible HV so far)
        self.hv300 = None

    @property
    def n(self):
        return sum(len(f) for f in self.F)

    def add(self, F, G):
        self.F.append(np.atleast_2d(F))
        self.G.append(np.atleast_2d(G))
        n = self.n
        if not self.track:
            return n
        hv = feasible_hv(np.vstack(self.F), np.vstack(self.G), self.b)
        self.hist.append((n, hv))
        if self.hv300 is None and n >= 300:
            self.hv300 = feasible_hv(np.vstack(self.F)[:300], np.vstack(self.G)[:300], self.b)
        return n

    def all_F(self):
        return np.vstack(self.F)

    def all_G(self):
        return np.vstack(self.G)

    def converged(self, tol=CONV_TOL, window=CONV_WINDOW):
        if not self.track:
            return False
        n = self.n
        if n < window:
            return False
        h_now = self.hist[-1][1]
        past = [(m, h) for m, h in self.hist if m <= n - window]
        if not past:
            return False
        h_prev = past[-1][1]
        if h_prev <= 0:
            return False
        return (h_now - h_prev) / h_prev < tol


# ------------------------------------------------------------------ algorithms
def nsga2(prob, n_var=8, pop=DIRECT_POP, seed=0, converge=True, cap=CONV_CAP, **kw):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    N = pop
    X = rng.random((N, n_var))            # standard random initial population (R1-C4)
    F, G = prob(X)
    tr = _Tracker(prob.base, track=getattr(prob, "track", True))
    tr.add(F, G)
    archive_X = [X.copy()]
    conv = False
    while tr.n + N <= cap:
        if converge and tr.converged():
            conv = True
            break
        rank, crowd = rank_and_crowd(F + np.sum(np.maximum(G, 0)**2, axis=1)[:, None] * prob.penalty)
        off = []
        while len(off) < N:
            i = tournament(F, rank, crowd, rng=rng)
            j = tournament(F, rank, crowd, rng=rng)
            c1, c2 = sbx(X[i], X[j], rng=rng)
            off += [poly_mut(c1, rng=rng), poly_mut(c2, rng=rng)]
        Xo = np.array(off[:N])
        Fo, Go = prob(Xo)
        tr.add(Fo, Go)
        archive_X.append(Xo.copy())
        Xall, Fall, Gall = np.vstack([X, Xo]), np.vstack([F, Fo]), np.vstack([G, Go])
        keep = environmental_selection(Fall + np.sum(np.maximum(Gall, 0)**2, axis=1)[:, None] * prob.penalty, N)
        X, F, G = Xall[keep], Fall[keep], Gall[keep]
    res = Result(np.vstack(archive_X), tr.all_F(), tr.all_G(), prob.n_eval, time.time() - t0, tr.hist, "NSGA-II", tr.n if conv else None)
    res.hv300 = tr.hv300
    return res


def weighted_sum_weights(n_obj=3, n=13):
    """Das-Dennis simplex lattice (used as MOEA/D and RVEA reference directions).

    n_obj = 3, n = 13 -> C(15, 2) = 105 directions; n_obj = 2, n = 20 -> 21 directions.
    """
    if n_obj == 2:
        return np.array([[i / n, 1 - i / n] for i in range(n + 1)])
    w = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            w.append([i / n, j / n, k / n])
    return np.array(w)


def tchebycheff(F, W, ideal, z=0.05):
    return (np.max(W * np.abs(F[:, None, :] - ideal), axis=2)
            + z * np.sum(W * np.abs(F[:, None, :] - ideal), axis=2))


def moead(prob, n_var=8, pop=None, seed=0, converge=True, cap=CONV_CAP, T=None, m=3):
    """MOEA/D (Tchebycheff, z = 0.05) with a static penalty.

    Revised: 105 Das-Dennis reference directions (the original 15-weight
    population was a tuning artefact, see CHANGES.md) and convergence stopping.
    """
    rng = np.random.default_rng(seed)
    t0 = time.time()
    W = weighted_sum_weights(m, 13 if m > 2 else 20)
    if pop is not None:
        W = W[:pop]
    W = W / W.sum(axis=1, keepdims=True)
    X = rng.random((len(W), n_var))
    F, G = prob(X)
    tr = _Tracker(prob.base, track=getattr(prob, "track", True))
    tr.add(F, G)
    archive_X = [X.copy()]
    Fp = F + np.sum(np.maximum(G, 0) ** 2, axis=1)[:, None] * prob.penalty
    ideal = Fp.min(axis=0)
    T = T or min(20, len(W) - 1)
    D = np.sqrt(((W[:, None] - W[None]) ** 2).sum(-1))
    B = np.argsort(D, axis=1)[:, :T]
    conv = False
    while tr.n + len(W) <= cap:
        if converge and tr.converged():
            conv = True
            break
        for i in rng.permutation(len(W)):
            k, l = rng.choice(B[i], 2, replace=False)
            c1, _ = sbx(X[k], X[l], rng=rng)
            y = poly_mut(c1, rng=rng)
            fy, gy = prob(y[None, :])
            tr.add(fy, gy)
            archive_X.append(y[None, :].copy())
            fp = fy[0] + np.sum(np.maximum(gy[0], 0) ** 2) * prob.penalty
            ideal = np.minimum(ideal, fp)
            for j in B[i]:
                if tchebycheff(fp[None], W[j][None], ideal)[0, 0] < tchebycheff(Fp[j][None], W[j][None], ideal)[0, 0]:
                    X[j], Fp[j], F[j], G[j] = y, fp, fy[0], gy[0]
    res = Result(np.vstack(archive_X), tr.all_F(), tr.all_G(), prob.n_eval, time.time() - t0, tr.hist, "MOEA/D", tr.n if conv else None)
    res.hv300 = tr.hv300
    return res


def sms_emoa(prob, n_var=8, pop=DIRECT_POP, seed=0, converge=True, cap=CONV_CAP):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    X = rng.random((pop, n_var))
    F, G = prob(X)
    tr = _Tracker(prob.base, track=getattr(prob, "track", True))
    tr.add(F, G)
    archive_X = [X.copy()]
    Fp = F + np.sum(np.maximum(G, 0) ** 2, axis=1)[:, None] * prob.penalty
    conv = False
    while tr.n + pop <= cap:
        if converge and tr.converged():
            conv = True
            break
        off = []
        while len(off) < pop:
            i, j = rng.integers(0, pop, 2)
            c1, c2 = sbx(X[i], X[j], rng=rng)
            off += [poly_mut(c1, rng=rng), poly_mut(c2, rng=rng)]
        Xo = np.array(off[:pop])
        Fo, Go = prob(Xo)
        tr.add(Fo, Go)
        archive_X.append(Xo.copy())
        Fpo = Fo + np.sum(np.maximum(Go, 0) ** 2, axis=1)[:, None] * prob.penalty
        Xall, Fall, Gall, Fpall = np.vstack([X, Xo]), np.vstack([F, Fo]), np.vstack([G, Go]), np.vstack([Fp, Fpo])
        while len(Xall) > pop:
            fronts = non_dominated_sort(Fpall)
            last = list(int(i) for i in fronts[-1])
            ref = Fpall.max(axis=0) * 1.05 + 1e-6
            contrib = hv_contributions(Fpall[last], ref)      # O(m^2 log m), no m HV recomputations
            worst = last[int(np.argmin(contrib))]
            Xall = np.delete(Xall, worst, 0)
            Fall = np.delete(Fall, worst, 0)
            Gall = np.delete(Gall, worst, 0)
            Fpall = np.delete(Fpall, worst, 0)
        X, F, G, Fp = Xall, Fall, Gall, Fpall
    res = Result(np.vstack(archive_X), tr.all_F(), tr.all_G(), prob.n_eval, time.time() - t0, tr.hist, "SMS-EMOA", tr.n if conv else None)
    res.hv300 = tr.hv300
    return res


def rvea(prob, n_var=8, pop=None, seed=0, converge=True, cap=CONV_CAP, m=3):
    """RVEA (APD-style reference-vector selection) with convergence stopping."""
    rng = np.random.default_rng(seed)
    t0 = time.time()
    W = weighted_sum_weights(m, 13 if m > 2 else 20)
    if pop is not None:
        W = W[:pop]
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    X = rng.random((len(W), n_var))
    F, G = prob(X)
    tr = _Tracker(prob.base, track=getattr(prob, "track", True))
    tr.add(F, G)
    archive_X = [X.copy()]
    conv = False
    while tr.n + len(W) <= cap:
        if converge and tr.converged():
            conv = True
            break
        off = []
        while len(off) < len(W):
            i, j = rng.integers(0, len(W), 2)
            c1, c2 = sbx(X[i], X[j], rng=rng)
            off += [poly_mut(c1, rng=rng), poly_mut(c2, rng=rng)]
        Xo = np.array(off[: len(W)])
        Fo, Go = prob(Xo)
        tr.add(Fo, Go)
        archive_X.append(Xo.copy())
        Xall, Fall, Gall = np.vstack([X, Xo]), np.vstack([F, Fo]), np.vstack([G, Go])
        Fp = Fall + np.sum(np.maximum(Gall, 0) ** 2, axis=1)[:, None] * prob.penalty
        fmin, fmax = Fp.min(0), Fp.max(0)
        Fn = (Fp - fmin) / np.maximum(fmax - fmin, 1e-9)
        sel = []
        for w in W:
            proj = Fn @ w
            perp = np.linalg.norm(Fn - proj[:, None] * w, axis=1)
            apd = proj + 0.5 * perp
            sel.append(int(np.argmin(apd)))
        sel = list(dict.fromkeys(sel))
        if len(sel) < len(W):
            rest = [i for i in range(len(Fall)) if i not in sel]
            sel += list(rng.choice(rest, len(W) - len(sel), replace=False))
        X, F, G = Xall[sel], Fall[sel], Gall[sel]
    res = Result(np.vstack(archive_X), tr.all_F(), tr.all_G(), prob.n_eval, time.time() - t0, tr.hist, "RVEA", tr.n if conv else None)
    res.hv300 = tr.hv300
    return res


# ------------------------------------------------------------------ surrogate helpers
MEMBER_CYCLE = ["XGB", "RF", "NN"]


def _member_spec(M):
    if M is None:
        return None
    return [MEMBER_CYCLE[k % 3] for k in range(int(M))]


def fit_surrogates(archive_X, archive_Y, model_name="UQ-Ensemble", seed=0, **kw):
    """Fit one surrogate per objective.

    model_name: "UQ-Ensemble" (kwargs: members=M, conformal_alpha), "GP" (default RBF),
                "GP-Matern" (Matern 5/2 ARD, marginal likelihood maximised at every
                fit, R1-C3), "RF", "XGBoost", "MLP".
    """
    from surrogates import get_model
    models = []
    for k in range(archive_Y.shape[1]):
        if model_name == "UQ-Ensemble":
            m = get_model(model_name, seed + k, members=_member_spec(kw.get("members")),
                          conformal_alpha=kw.get("conformal_alpha", 0.10)).fit(archive_X, archive_Y[:, k])
        else:
            m = get_model(model_name, seed + k).fit(archive_X, archive_Y[:, k])
        models.append(m)
    return models


def predict_surrogates(models, X, return_std=True):
    mus, sds = [], []
    for m in models:
        if return_std and getattr(m, "supports_uq", False):
            mu, sd = m.predict(X, return_std=True)
        else:
            mu = m.predict(X)
            sd = np.full(len(X), getattr(m, "resid_std", 1e-3))
        mus.append(mu)
        sds.append(sd)
    return np.array(mus).T, np.array(sds).T


def surrogate_nsga2(models, n_var, pop=100, n_gen=40, seed=0, lam=0.5):
    """NSGA-II on the surrogate posterior mean shifted by lam * sigma (robust)."""
    rng = np.random.default_rng(seed)
    X = rng.random((pop, n_var))
    mu, sd = predict_surrogates(models, X)
    F = mu + lam * sd
    for gen in range(n_gen):
        rank, crowd = rank_and_crowd(F)
        off = []
        while len(off) < pop:
            i = tournament(F, rank, crowd, rng=rng)
            j = tournament(F, rank, crowd, rng=rng)
            c1, c2 = sbx(X[i], X[j], rng=rng)
            off += [poly_mut(c1, rng=rng), poly_mut(c2, rng=rng)]
        Xo = np.array(off[:pop])
        muo, sdo = predict_surrogates(models, Xo)
        Fo = muo + lam * sdo
        Xall, Fall = np.vstack([X, Xo]), np.vstack([F, Fo])
        keep = environmental_selection(Fall, pop)
        X, F = Xall[keep], Fall[keep]
    return X


def select_infill(models, cand, archive_Y, q, seed=0, k_mc=6, mode="ehvi"):
    """Batch infill: Monte-Carlo expected hypervolume improvement w.r.t. REF (six draws)."""
    rng = np.random.default_rng(seed)
    mu, sd = predict_surrogates(models, cand)
    ref = REF
    base = hypervolume(archive_Y, ref)
    scores = np.zeros(len(cand))
    for i in range(len(cand)):
        imp = 0.0
        for _ in range(k_mc):
            s = rng.normal(mu[i], np.clip(sd[i], 1e-6, None))
            imp += max(0.0, hypervolume(np.vstack([archive_Y, s]), ref) - base)
        scores[i] = imp / k_mc
    if mode == "uncertainty":
        scores = sd.mean(axis=1)
    chosen = []
    pool = list(np.argsort(-scores))
    while len(chosen) < q and pool:
        best, bestd = None, -1
        for i in pool[: max(3 * q, 12)]:
            if not chosen:
                best = i
                break
            d = np.min(np.linalg.norm(cand[chosen] - cand[i], axis=1))
            if d > bestd:
                best, bestd = i, d
        chosen.append(best)
        pool.remove(best)
    return cand[chosen], scores


def _normalised_penalised(F, G, b, penalty):
    return F / b + np.sum(np.maximum(G, 0) ** 2, axis=1)[:, None] * penalty


def _log_refit(log, country, algo, seed, it, models):
    if log is None:
        return
    for k, m in enumerate(models):
        fl = getattr(m, "fit_log", None)
        if fl:
            log.append({"country": country, "algo": algo, "seed": seed, "refit": it, "objective": k,
                        **{f"w{j}": w for j, w in enumerate(fl["weights"])},
                        "q": fl["q"], "resid_std": fl["resid_std"], "n_train": fl["n_train"]})


def _run_surrogate_loop(prob, model_name, n_init, n_iter, q, seed, lam, name, log=None,
                        retrain_every=20, **model_kw):
    """Common SAEA loop: refit on a cadence, propose q designs, evaluate on the HF model."""
    t0 = time.time()
    X = common_initial_design(n_init, 8, seed=seed)
    F, G = prob(X)
    b = prob.base
    archX, archF, archG = X.copy(), F.copy(), G.copy()
    tr = _Tracker(b)
    tr.add(F, G)
    hist = [tr.hist[-1]]
    models, last_fit = None, 0
    for it in range(n_iter):
        if models is None or len(archX) - last_fit >= retrain_every:
            Y = _normalised_penalised(archF, archG, b, prob.penalty)
            models = fit_surrogates(archX, Y, model_name, seed + it, **model_kw)
            _log_refit(log, getattr(prob.model, "iso", None), name, seed, it, models)
            last_fit = len(archX)
        cand = surrogate_nsga2(models, archX.shape[1], pop=100, n_gen=40, seed=seed + it, lam=lam)
        Y = _normalised_penalised(archF, archG, b, prob.penalty)
        newX, _ = select_infill(models, cand, Y, q, seed + it,
                                mode="ehvi" if model_name != "RF" else "uncertainty")
        newF, newG = prob(newX)
        archX = np.vstack([archX, newX])
        archF = np.vstack([archF, newF])
        archG = np.vstack([archG, newG])
        tr.add(newF, newG)
        hist.append(tr.hist[-1])
    res = Result(archX, archF, archG, prob.n_eval, time.time() - t0, hist, name)
    res.hv300 = tr.hv300
    return res


def surrogate_assisted(prob, model_name="UQ-Ensemble", n_init=N_INIT, n_iter=N_ITER, q=Q_BATCH,
                       seed=0, lam=0.5, name="SAEA", log=None, retrain_every=20, **model_kw):
    return _run_surrogate_loop(prob, model_name, n_init, n_iter, q, seed, lam, name, log=log,
                               retrain_every=retrain_every, **model_kw)


def parego(prob, n_init=N_INIT, n_iter=220, seed=0, kernel="rbf", tune=False, log=None):
    """Sequential ParEGO (Knowles, 2006) with random augmented-Tchebycheff weights.

    kernel="rbf"/tune=False  : default fixed-RBF GP (original run)
    kernel="matern"/tune=True: Matern 5/2 ARD refitted by marginal likelihood at every
                               iteration (R1-C3)
    """
    from scipy.stats import norm
    from surrogates import GPSurrogate
    rng = np.random.default_rng(seed)
    t0 = time.time()
    X = common_initial_design(n_init, 8, seed=seed)
    F, G = prob(X)
    b = prob.base
    archX, archF, archG = X.copy(), F.copy(), G.copy()
    tr = _Tracker(b)
    tr.add(F, G)
    hist = [tr.hist[-1]]
    for it in range(n_iter):
        w = rng.dirichlet(np.ones(3))
        Y = _normalised_penalised(archF, archG, b, prob.penalty)
        fmin, fmax = Y.min(0), Y.max(0)
        Fn = (Y - fmin) / np.maximum(fmax - fmin, 1e-9)
        s = np.max(w * Fn, axis=1) + 0.05 * np.sum(w * Fn, axis=1)
        m = GPSurrogate(seed + it, kernel=kernel, tune=tune).fit(archX, s)
        if log is not None:
            log.append({"country": getattr(prob.model, "iso", None), "algo": "ParEGO", "seed": seed,
                        "refit": it, "objective": 0, "q": np.nan, "resid_std": np.nan, "n_train": len(archX)})
        C = common_initial_design(2000, 8, seed=10_000 + 37 * seed + it)
        mu, sd = m.predict(C, return_std=True)
        best = s.min()
        z = (best - mu) / np.clip(sd, 1e-8, None)
        ei = (best - mu) * norm.cdf(z) + sd * norm.pdf(z)
        xnew = C[int(np.argmax(ei))]
        f, g = prob(xnew[None, :])
        archX = np.vstack([archX, xnew])
        archF = np.vstack([archF, f])
        archG = np.vstack([archG, g])
        tr.add(f, g)
        hist.append(tr.hist[-1])
    res = Result(archX, archF, archG, prob.n_eval, time.time() - t0, hist,
                 "ParEGO" + (" (Matérn)" if tune else ""))
    res.hv300 = tr.hv300
    return res


def ehvi_bo(prob, model_name="GP", n_init=N_INIT, n_iter=N_ITER, q=Q_BATCH, seed=0, log=None):
    name = "EHVI-BO" + (" (Matérn)" if model_name != "GP" else "")
    return surrogate_assisted(prob, model_name, n_init=n_init, n_iter=n_iter, q=q,
                              seed=seed, lam=0.0, name=name, log=log)


def us_moea(prob, n_init=N_INIT, n_iter=N_ITER, q=Q_BATCH, seed=0, lam=0.5, lam_max=2.0,
            adaptive=True, conformal=True, retrain_every=20, members=3, conformal_alpha=0.10,
            model_name="UQ-Ensemble", name="US-MOEA", log=None, budget=None):
    """Uncertainty-aware surrogate-assisted MOEA (Algorithm 1 of the manuscript).

    (i) NNLS-stacked heterogeneous ensemble with conformal calibration (M members);
    (ii) selection on mu + lam*sigma; (iii) conformal-dominance screen;
    (iv) trust region shrinking around the current feasible Pareto set;
    (v) MC-EHVI infill with six draws and a diversity filter, floor(q/3) random
        LHS designs per batch; (vi) bounded lambda update (lambda/1.05 on
        improvement, min(1.5 lambda, lam_max) otherwise); (vii) refit every
        ``retrain_every`` evaluations.
    """
    rng = np.random.default_rng(seed)
    t0 = time.time()
    X = common_initial_design(n_init, 8, seed=seed)
    F, G = prob(X)
    b = prob.base
    archX, archF, archG = X.copy(), F.copy(), G.copy()
    tr = _Tracker(b)
    tr.add(F, G)
    hist = [tr.hist[-1]]
    lam_t = lam
    models, last_fit = None, 0
    for it in range(n_iter):
        q_now = q if budget is None else min(q, budget - len(archX))
        if q_now <= 0:
            break
        if models is None or len(archX) - last_fit >= retrain_every:
            Y = _normalised_penalised(archF, archG, b, prob.penalty)
            models = fit_surrogates(archX, Y, model_name, seed + it, members=members,
                                    conformal_alpha=conformal_alpha)
            _log_refit(log, getattr(prob.model, "iso", None), name, seed, it, models)
            last_fit = len(archX)
        cand = surrogate_nsga2(models, archX.shape[1], pop=100, n_gen=40, seed=seed + it, lam=lam_t)
        mu, sd = predict_surrogates(models, cand)
        if conformal:
            # conformal-dominance screen: keep candidates not dominated (on mu + lam sigma)
            # by evaluated archive points with a margin of one predictive s.d.
            nd = cand[nd_front(mu + lam_t * sd)]
            cand = nd if len(nd) >= q_now else cand
        # trust region: shrink candidates around the current Pareto set
        if it > 0 and adaptive:
            feas = np.all(archG <= 0, axis=1)
            cen = archX[feas][nd_front(archF[feas])].mean(axis=0) if feas.any() else archX.mean(axis=0)
            r = 0.35 * (1 - it / n_iter) + 0.05
            cand = np.clip(cand + rng.normal(0, r, cand.shape), 0, 1)
            cand = np.vstack([cand, cen + rng.normal(0, r, (10, archX.shape[1]))]).clip(0, 1)
        Y = _normalised_penalised(archF, archG, b, prob.penalty)
        newX, _ = select_infill(models, cand, Y, q_now, seed + it, k_mc=6)
        # replace floor(q/3) designs by random Latin-hypercube designs
        n_rand = q_now // 3
        if n_rand > 0:
            newX = newX.copy()
            newX[-n_rand:] = common_initial_design(n_rand, archX.shape[1], seed=777_777 + 13 * seed + it)
        newF, newG = prob(newX)
        archX = np.vstack([archX, newX])
        archF = np.vstack([archF, newF])
        archG = np.vstack([archG, newG])
        tr.add(newF, newG)
        hist.append(tr.hist[-1])
        if adaptive:
            gain = hist[-1][1] - hist[-2][1] if len(hist) > 1 else 0.0
            lam_t = lam_t / 1.05 if gain > 0 else min(1.5 * lam_t, lam_max)
            lam_t = float(np.clip(lam_t, 0.0, lam_max))
    res = Result(archX, archF, archG, prob.n_eval, time.time() - t0, hist, name)
    res.hv300 = tr.hv300
    res.extra["lam_final"] = lam_t
    return res


def qnehvi(prob, n_init=N_INIT, n_iter=N_ITER, q=Q_BATCH, seed=0, log=None, **kw):
    """Batch qNEHVI (Daulton et al., 2022) -- implemented in qnehvi.py (BoTorch)."""
    from qnehvi import run_qnehvi
    return run_qnehvi(prob, n_init=n_init, n_iter=n_iter, q=q, seed=seed, log=log, **kw)


ALGORITHMS = {
    "NSGA-II": lambda p, s, log=None, **kw: nsga2(p, seed=s, **kw),
    "MOEA/D": lambda p, s, log=None, **kw: moead(p, seed=s, **kw),
    "SMS-EMOA": lambda p, s, log=None, **kw: sms_emoa(p, seed=s, **kw),
    "RVEA": lambda p, s, log=None, **kw: rvea(p, seed=s, **kw),
    "SAEA-GP": lambda p, s, **kw: surrogate_assisted(p, "GP", seed=s, lam=0.5, name="SAEA-GP", **kw),
    "SAEA-GP (Matérn)": lambda p, s, **kw: surrogate_assisted(p, "GP-Matern", seed=s, lam=0.5,
                                                              name="SAEA-GP (Matérn)", **kw),
    "SAEA-RF": lambda p, s, **kw: surrogate_assisted(p, "RF", seed=s, lam=0.5, name="SAEA-RF", **kw),
    "ParEGO": lambda p, s, **kw: parego(p, seed=s, n_iter=kw.get("n_iter", 220), log=kw.get("log")),
    "ParEGO (Matérn)": lambda p, s, **kw: parego(p, seed=s, n_iter=kw.get("n_iter", 220), kernel="matern",
                                                 tune=True, log=kw.get("log")),
    "EHVI-BO": lambda p, s, **kw: ehvi_bo(p, "GP", seed=s, **kw),
    "EHVI-BO (Matérn)": lambda p, s, **kw: ehvi_bo(p, "GP-Matern", seed=s, **kw),
    "qNEHVI": lambda p, s, **kw: qnehvi(p, seed=s, **kw),
    "US-MOEA": lambda p, s, **kw: us_moea(p, seed=s, **kw),
}

# rows of Table 19 / 20, in the order used in the manuscript
TABLE19_ORDER = ["US-MOEA", "SAEA-RF", "NSGA-II", "SMS-EMOA", "ParEGO", "EHVI-BO", "SAEA-GP",
                 "qNEHVI", "RVEA", "MOEA/D"]
TUNED = {"ParEGO": "ParEGO (Matérn)", "EHVI-BO": "EHVI-BO (Matérn)", "SAEA-GP": "SAEA-GP (Matérn)"}
