"""
qnehvi.py
=========
Batch qNEHVI baseline (R1-C3): Daulton, Eriksson, Balandat & Bakshoian, "Parallel
Bayesian optimization of multiple noisy objectives with expected hypervolume
improvement", NeurIPS 2022.

Protocol (identical budget to the other surrogate-assisted methods, R1-C4):
  * 80-design common Latin hypercube (config.common_initial_design) + 22 batches of q = 10;
  * one SingleTaskGP per objective (Matern 5/2 ARD posterior on standardised
    outputs, hyperparameters maximised by marginal likelihood at every batch);
  * qLogNoisyExpectedHypervolumeImprovement w.r.t. the same normalised reference
    point REF used for every indicator;
  * constraints are not handled by the acquisition function (BoTorch's logNEHVI has
    no constraint support; a constrained variant such as qNEHVI with feasibility
    weighting is not used), so the archive may contain infeasible designs -- this is
    reported as such in the manuscript (42 % feasible in the re-run).

Requires: torch >= 2.0 and botorch >= 0.11 (CPU is sufficient).
"""
import time

import numpy as np

from config import REF, common_initial_design
from optimizers import Result, _Tracker


def run_qnehvi(prob, n_init=80, n_iter=22, q=10, seed=0, log=None):
    import torch
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.optim import optimize_acqf
    from botorch.optim.fit import fit_gpytorch_mll_torch
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    t0 = time.time()
    X = common_initial_design(n_init, 8, seed=seed)
    F, G = prob(X)                                     # penalised F is discarded: qNEHVI sees raw normalised F
    b = prob.base
    Y = -F / b
    tr = _Tracker(b)
    tr.add(F, G)
    hist = [tr.hist[-1]]
    bounds = torch.tensor([[0.0] * 8, [1.0] * 8], dtype=torch.double)
    ref = torch.tensor((-REF).tolist(), dtype=torch.double)
    for rnd in range(n_iter):
        Xt = torch.tensor(X, dtype=torch.double)
        Yt = torch.tensor(Y, dtype=torch.double)
        model = SingleTaskGP(Xt, Yt, outcome_transform=Standardize(m=3))
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll, optimizer=lambda m, closure=None: fit_gpytorch_mll_torch(m, closure, step_limit=30))
        model.eval()
        acq = qLogNoisyExpectedHypervolumeImprovement(model, ref_point=ref, X_baseline=Xt,
                                                      prune_baseline=True, cache_pending=False)
        acq.set_X_pending(None)
        cand, _ = optimize_acqf(acq, bounds=bounds, q=q, num_restarts=2, raw_samples=64,
                                sequential=False, options={"batch_limit": 10, "maxiter": 30})
        Xn = np.clip(cand.detach().numpy(), 0, 1)
        Fn, Gn = prob(Xn)
        X = np.vstack([X, Xn])
        Y = np.vstack([Y, -Fn / b])
        F = np.vstack([F, Fn])
        G = np.vstack([G, Gn])
        tr.add(Fn, Gn)
        hist.append(tr.hist[-1])
    res = Result(X, F, G, prob.n_eval, time.time() - t0, hist, "qNEHVI")
    res.hv300 = tr.hv300
    return res
