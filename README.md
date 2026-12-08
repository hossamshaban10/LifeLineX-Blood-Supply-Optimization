# LifeLine X — reproducible project

Multi-period, lexicographic MILP for a perishable blood-supply network (3 banks, 6 hospitals, 8 groups, 7 days) with five decision systems
(A independent, B greedy redistribution, C daily MIP, D stochastic rolling horizon, E clairvoyant bound), an independent verifier, and experiments.
**All operational data are synthetic** (anchors: Egyptian ABO/Rh shares, Assiut population, ~1 % donation rate; everything else assumed, see `config.py: SOURCES`).

| File | Role |
|---|---|
| `FORMULATION.md` | the mathematics (matches `model.py`) |
| `config.py`, `generator.py`, `problem.py` | parameters, instance generator with true remaining life, window data |
| `model.py` | core MILP (HiGHS via SciPy), stochastic stacked model with non-anticipativity |
| `verifier.py` | independent event-simulator verifier (does not import `model.py`) |
| `sim.py` | true-age simulator and systems A–E |
| `run_experiments.py`, `run_extra.py` | main / ablation / sensitivity suites (resumable) |
| `diagnostics.py` | EVPI, LP relaxation + strengthening, epsilon-constraint Pareto |
| `analyze.py`, `analyze_extra.py` | paired statistics and figures |
| `calibration/` | pre-registration, grid on development seeds, decision |
| `results/`, `report/` | raw CSVs, tables, figures, final report (`REPORT.md`) |

Reproduce: `python -m pytest -q` (26 tests) → `python run_experiments.py main` → `python run_experiments.py sensitivity` → `python run_experiments.py ablation`
→ `python diagnostics.py evpi|evpi_audit|milp|pareto` → `python analyze.py && python analyze_extra.py`. Needs numpy, scipy ≥ 1.9 (HiGHS), pandas, matplotlib. About 6 hours on 2 CPUs.
Seeds: development 100–129, validation 200–229, test 5000–5099 (test seeds never used to choose any parameter).
