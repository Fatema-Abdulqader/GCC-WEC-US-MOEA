# Code review changes (candidate, not validated release)
- Corrected kWh-to-MWh, kg-to-Mt and efficiency cost conversions; selected 2040 nuclear capacity for planning; fixed battery power scaling and implemented chronological storage accounting. The zero-design reference remains a 2040 scenario baseline, not a historical validation.
- Corrected IGD+ direction and Euclidean norm; retained raw objectives, applied explicit NSGA-II selection penalty; direct methods now return cumulative evaluation archives; exact HV at 300 extracted from first 300 calls.
- Capped proposed ablation final batch; updated held-out penalized target; Holm now uses country sign-flip tests.
- Negated minimization objectives and reference point for BoTorch acquisition (unconstrained baseline).
- Persisted metrics CSV and front archive; excluded classification calls from figures/tables, moved legacy script; updated framework labels.
- Created reproducibility structure and dependency list. Exact environment and input snapshots still required.

## Outstanding checks before public release
1. Verify nuclear CAPEX treatment, historical versus 2040 calibration, source parameters and power/heat cost assumptions. Gross abstraction versus net recharge and disabled fourth water constraint need a documented modeling decision. Storage is a simplified surplus-to-unserved-load dispatch, not economic arbitrage; terminal SOC and curtailment attribution require sensitivity. Renewable target is nominal, not realized. Recheck all units and baseline carbon intensity report.
2. Compare HV, exclusive contributions, IGD+, spacing and optimizer outputs against pymoo; direct methods use different initial populations. MOEA/D and RVEA are custom variants. Benchmark seed budgets may differ by population remainder; report actual counts.
3. Conformal scale is estimated on the same calibration subset as the quantile, and quantile interpolation may invalidate finite-sample guarantees; do not claim formal coverage. 05b also shares stacking and calibration samples. Regression still uses design-level tests and Durbin-Watson; distinguish exploratory results from country-level inference. Mixed model/CI in 10_stats require independent statistical review. Equal-budget tests remain exploratory.
4. qNEHVI API/kernel/constraint behavior requires testing with actual installed BoTorch. Timing break-even remains a total-time difference, not isolated overhead; do not present it as a standalone evaluator threshold.
5. Run full pipeline with actual data, inspect every output, regenerate manuscript results and response letter; record dependency versions, seeds, exact scenario draws and profiles. No numerical findings are certified by this package.
