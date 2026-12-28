# GCC WEC US-MOEA
Research code for uncertainty-aware surrogate-assisted multi-objective optimization of the water-energy-carbon nexus across six GCC countries.

**Status:** private revision candidate. Source corrections are not a replacement for experimental validation. See CHANGES.md for unresolved scientific issues. Do not cite as a validated release yet.

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip freeze > requirements-lock.txt
```
Run commands from repository root, using the environment Python (or activate the environment). Actual data are not included; preserve the exact study snapshot separately and document licenses.

## Pipeline
```powershell
.venv\Scripts\python.exe src/01_fetch_data.py
.venv\Scripts\python.exe src/02_build_panel.py
.venv\Scripts\python.exe src/nexus_model.py
.venv\Scripts\python.exe src/04_validate_optimisers.py
.venv\Scripts\python.exe src/05_regression.py
.venv\Scripts\python.exe src/05b_learners.py
.venv\Scripts\python.exe src/06_run_moo.py
.venv\Scripts\python.exe src/06b_metrics.py
.venv\Scripts\python.exe src/07_ablation.py
.venv\Scripts\python.exe src/07b_ablation_metrics.py
.venv\Scripts\python.exe src/10_stats.py
.venv\Scripts\python.exe src/09a_figures_context.py
.venv\Scripts\python.exe src/09b_figures_regression.py
.venv\Scripts\python.exe src/09c_figures_moo.py
.venv\Scripts\python.exe src/11_tables.py
```
Full runs can be lengthy. Use a separate checkout for quick tests, e.g. set `$env:N_STATES="1"`, `$env:N_SEEDS="1"`, `$env:NJOBS="1"` and run `06_run_moo.py US-MOEA`. Do not mix test and publication outputs. Some scripts require complete country/algorithm results. Inspect any skipped figures/tables. Classification excluded. Before release, add exact inputs, result CSVs, parameter provenance and environment lockfile; select license with coauthor approval.
