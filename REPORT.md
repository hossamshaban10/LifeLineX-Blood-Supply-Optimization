# LifeLine X — Stochastic Multi-Period Blood Supply Network: Final Report (post-audit)

**Scope.** A synthetic perishable-blood network (3 banks, 6 hospitals, 8 ABO/Rh groups, 7 days, true remaining shelf life 1–42 days) is planned by five decision systems and compared in controlled, paired experiments.
**Data status.** All operational data are *generated*. Real anchors: Egyptian ABO/Rh shares, Assiut population (~5.06 M), ~1 % annual donation rate. Everything else is assumed (`config.py: SOURCES`). Results describe the *model and policies*, **not** real blood-bank performance.

**Completion status (read first).** A, B, C: 100 test seeds (5000–5099) in the base and stress regimes. **D and E: 20 of the planned 100 seeds** (5000–5019; 19 for E in one scenario), not 100. The remaining 80 seeds × 4 scenarios × 2 systems (≈ 640 jobs, ≈ 9 hours on 2 CPUs) were *not* run because of computational limits; the extension is resumable (`./resume_de_ext.sh`, details in §8). Every D/E statement below is based on 20 seeds and carries the wider confidence intervals that implies.

## 1. What was built
1. **Core MILP** (`FORMULATION.md`): exact expiry classes, 27-pair compatibility, shipments with fixed charges and capacities, hospital transfers (surplus-only, no two-way), supplier limit, storage, reserve-bank location with shortfall, fairness θ (worst hospital shortage share), binaries, optional exact FIFO. Lexicographic objective: unmet → fairness → reserve → waste → substitution → transport.
2. **Independent verifier** (`verifier.py`): replays every plan as an event simulator and recomputes constraints/objectives without importing the solver. **It confirms validity (feasibility and objective values), not optimality.** Every window plan of C, D, E passed it.
3. **Systems on identical instances:** A independent catchments; B greedy redistribution (same physical rules as the MILP); C daily MIP; D stochastic rolling horizon (S = 3 sampled scenarios, 2-day window, day-0 decisions shared across scenarios = non-anticipativity, re-plan from the true state); E clairvoyant weekly solve (a bound only if solved to optimality, see §7). All are executed by one true-age simulator; metrics come from the executed ledger, not solver claims.
4. **Tests** (26, all passing, `results/test_results.txt`): brute-force enumeration vs MILP, 8 verifier mutations, small stressed instances, generator checks, simulator rejects impossible actions, **no future leakage** into D, forecast unbiasedness (this test found and fixed a real bias), and two new EVPI tests (§6).

## 2. Calibration (development seeds only)
At the pre-registered operating point (supply = demand, 2 days of bank stock) even perfect information leaves only 0.2–0.6 % unmet demand, so decisions barely matter. Both regimes are reported: **base** (pre-registered) and **stress** (supply 0.9 × demand, 1 day of bank stock), a pre-declared cell of the same grid, not tuned to favour any system. Test seeds were never used to choose parameters. See `calibration/CALIBRATION.md`.

## 3. Main results — stress regime (mean unmet units per week)
| scenario | A (n=100) | B (n=100) | C (n=100) | D (n=20) | E (n=20; 19 in last row) |
|---|---|---|---|---|---|
| normal | 70.5 | 12.6 | 3.1 | 1.5 | 1.5 |
| surge | 187.6 | 68.1 | 37.8 | 29.0 | 27.9 |
| supply disruption | 253.4 | 173.8 | 163.4 | 112.1 | 91.7 |
| multi-hospital emergency | 130.5 | 44.0 | 18.4 | 11.6 | 10.7 |

D and E are on different seeds from the full-100 C mean; the paired comparison below uses only seeds both systems share. Full tables, including waste, transport, θ, Jain, runtime and MIP gaps, are in `report/main_tables.md`; base-regime results (A, B, C) are there too.

## 4. Statistical analysis
Paired by seed (identical instance for every system), difference of unmet units, 95 % t-interval on the mean difference, Wilcoxon signed-rank p-value, Holm-adjusted across the whole table, and standardised effect d_z (`results/paired_unmet.csv`). No run was dropped or imputed (0 errors in all files); time-limited runs are included as executed outcomes.

| stress regime | pair | n | mean diff [95 % CI] | d_z | Holm p |
|---|---|---|---|---|---|
| all four scenarios | B−A | 100 | −57.9 … −119.5 (all CIs exclude 0) | −3.0 … −5.7 | < 0.001 |
| all four scenarios | C−B | 100 | −9.5 … −30.3 (all CIs exclude 0) | −1.6 … −3.1 | < 0.001 |
| supply disruption | **D−C** | 20 | **−46.4 [−52.5, −40.2]** | −3.5 | 0.001 |
| supply disruption | E−D | 20 | −20.4 [−28.0, −12.7] | −1.2 | 0.001 |
| surge | D−C | 20 | +0.7 [−0.4, 1.8] | 0.29 | 1.0 |
| surge | E−D | 20 | −1.1 [−2.5, 0.3] | −0.38 | 0.67 |
| normal | D−C | 20 | +0.05 [−0.06, 0.16] | 0.22 | 1.0 |
| multi-hospital | D−C | 20 | +0.10 [−0.54, 0.74] | 0.07 | 1.0 |

**Conclusions supported by the data.** (i) Coordination and optimisation (A→B→C) give large, robust gains in every scenario. (ii) D improves on C **only under supply disruption** (about 29 % fewer unmet units on the shared seeds); in the other three scenarios D and C are statistically indistinguishable (and E, a perfect-information benchmark, is not distinguishable from D or C either, so there is no headroom there). (iii) Under disruption E is further ahead of D (≈ 20 units), so D does not capture everything foresight could. Gap closure (B−D)/(B−E) on shared seeds is 0.74 under disruption (C: 0.14); it is ≈ 1 in the other scenarios only because B−E is tiny there. Many comparisons were tested; Holm adjustment is applied; the headline effects survive it.
Fairness: C improves θ over B in every scenario; E reaches θ ≈ 0.11 under disruption vs 0.32 (D) and 0.38 (C), see §5.

## 5. Sensitivity, ablation, Pareto (12 seeds each; stress regime; reference runs are the main-suite runs on the same seeds)
**Sensitivity** (B vs C; 9 settings × 4 scenarios = **36 cells**; demand ±20 %, supply 0.8/0.9/1.0, transport cost ×3, bank capacity 600, reserve ×2 and 0): C is better than B in **all 36 cells** with CIs excluding 0 (C−B between −38.9 and −3.7 units). Three settings did not change results, for stated reasons: bank capacity 600 never binds (identical numbers); reserve ×2/0 changes unmet by < 0.4; and transport-cost ×3 only scales the *transport* metric, because transport is last in the lexicographic order and therefore cannot trade against patients. Sensitivity to transport price in the sense of *changing the plans* is thus structurally null here. Details: `results/sensitivity_summary.csv`.

**Ablation** (C variants vs full C; D with one mean scenario vs full D; paired, `results/ablation_summary.csv`):
* Expiry/waste stage: removing it adds ≈ 3.5 wasted units/week (CI excludes 0 in all scenarios) and 2.3 unmet units under disruption.
* Future scenarios: D with one mean scenario is worse by 10.3 unmet units under disruption [4.5, 16.0] and 1.6 in multi-hospital [0.1, 3.1]; no effect in normal. Because the *announced outage* is deterministic and visible to both versions, this gap measures the value of scenario sampling on top of lookahead, not of the lookahead itself.
* Transfers: removing them changes unmet by ≤ 0.4 units, not significant. We do not claim a transfer benefit.
* Reserve: removing it raises reserve shortfall (surge, multi-hospital) with no effect on unmet.
* Fairness: the stage costs transport (up to 71 units) and, in the *daily* windows of C and D, **did not reduce the weekly worst-hospital share**; under disruption removing it even lowered θ by 0.08 [0.03, 0.14]. It equalises within each day rather than over the week; only E (week-long window) controls θ. This is a limitation of daily fairness, not evidence about fairness in general.

**Pareto** (ε-constraint on the clairvoyant week, 4 instances): minimise *transport cost* subject to *unmet ≤ u\* + k*, k ∈ {0, 5, 10, 20, 40}, where u\* is the minimum unmet; fairness, reserve, waste and substitution stages are **not** part of this front. Each extra allowed unmet unit saves 1.7–10.8 cost units (instance-dependent). Transport MIP gaps were 7–20 % at the 40 s limit, so this is an approximate front, not an optimal one (`results/pareto.csv`, `report/figs/pareto.png`).

## 6. EVPI audit
Setting: 2 banks × 3 hospitals, 3-day window, 8 SAA scenarios, first stage = day-0 decisions (shared), recourse later; RP = expected unmet of the stochastic model, WS = mean of scenario-wise optima, EVPI = RP − WS.
Result: EVPI = 0 in all 12 original instances **and in 24 re-run audit instances** (stress and a much scarcer configuration; RP optimal in all 24; `results/evpi.csv`, `results/evpi_audit.csv`).
Audit:
* *Formulation check.* The same stacked model produces EVPI = 0.5 on a hand-built example where day-0 choice must hedge (unit a serves {a,c}, unit b serves {b,c}; tomorrow's patient is a or b), and EVPI = 0 when scenarios are identical (`test_evpi.py`). So the model can express positive EVPI and RP ≥ WS holds.
* *Objective/horizon consistency.* RP and WS use the same stage ("unmet"), window and data; scenario weights are equal; day-0 demand is known and identical.
* *Why zero here.* With same-day delivery (no lead time) day-0 decisions are only the use of stock to serve a day-0 demand that is already known; nothing has to be pre-positioned, and later-day recourse (shipments, transfers, substitution among compatible groups) can correct any difference. In the audit the scenario-wise optima chose *different* day-0 usage in every scenario (8 distinct usages in 8 scenarios) with identical objective values, i.e. day-0 choices were not binding. Under scarcity unmet units are large (RP ≈ 64–83) but are caused by absent supply, which no day-0 hedge changes.
**Interpretation.** EVPI = 0 is mathematically consistent with this model class (no lead time, flexible recourse) and is not an implementation error. It is an in-sample SAA estimate on a small instance; it does *not* contradict the disruption result of §4, whose gain comes from foreseeing a *known* outage (deterministic information visible to D's window), not from hedging uncertain demand. Models with delivery lead times or irreversible commitments would be expected to show EVPI > 0.

## 7. Solver termination audit (never treat limits as optimality)
Run-level classes: *Optimal* (all stages proven optimal), *Feasible with time limit* (a stage stopped by a limit with an incumbent), *Carried* (a stage returned no incumbent; the previous stage's feasible solution is reused, gap recorded as 1 = unknown), *Infeasible*/*Failed* (none occurred). "Optimal" for a stage means within the requested relative MIP gap (C transport 1 %, D transport 5 %, E transport 2 %, all other stages 0 %).
* **Every D and E run (159 runs: 48 D + 48 E original, 32 D + 31 E extension) contains at least one stage that was not proven optimal.** None is "Optimal" at run level. C: 0 runs non-optimal (max gap 1 % on transport).
* Stage-logged runs (extension, `report/status_audit.md`, `results/status_by_stage.csv`): D — unmet optimal in 222 of 224 windows (2 time-limited with poor incumbents, both seed 5015 surge), waste optimal 221/224, reserve 209/224, transport only 52/224 optimal (146 time-limited with mean gap 11.7 %, 26 carried). E — unmet optimal in 27 of 31 runs; **4 E runs (normal 5017; surge 5015, 5017, 5019) were stopped on the unmet stage with gaps 0.04–0.96, so they are not valid lower bounds.** Excluding flagged runs changes no conclusion (E−D, surge: −1.35 [−2.94, 0.23] vs −1.10 [−2.46, 0.26]; disruption and multi-hospital unaffected).
* The first 12 seeds (96 D/E runs) were produced before stage-level logging existed. Only run-level facts are known (all 96 contain a non-optimal stage; 30/48 D runs and 7/48 E runs contain a carried stage). Which stage was non-optimal in those runs is **unknown and not reconstructed**.
* Trustworthiness: executed outcomes (unmet, waste, cost, θ) are verified valid; D's unmet outcomes are near-optimal in practice because the unmet stage was almost always optimal, but late stages (transport, substitution) are often only feasible. Transport cost comparisons between D/E and C/B must be read with gaps of 10–40 % in mind; E's transport is lower mainly because of perfect information plus a longer window.

## 8. What remains and how to finish it
Remaining: D and E for seeds 5020–5099 (all four scenarios) plus 5019 multi-hospital (E). Command: `./resume_de_ext.sh` (≈ 70 jobs/hour on 2 CPUs; resumable; results append to `results/de_ext.csv`; the original `results/main.csv` is never modified, checksum in `results/main.csv.md5`). `analyze.py` pools both files automatically and recomputes all tables with the common seeds. Configurations are unchanged (`run_experiments.py` constants).

## 9. Limitations
* Synthetic data; no real-world claim. Same-day delivery, one product, one reserve bank, no donor model.
* D and E have 20 of 100 seeds; D uses a 2-day window and 3 scenarios because larger stochastic windows did not reach useful incumbents in the available time; D is given an announced-event forecast (type and timing, not size).
* Time limits (§7): D/E transport (and some other late stages) are not optimal; E is only a bound when its unmet stage is optimal (not so in 4 flagged runs).
* B and C use hospital storage only as planned; the greedy rules A and B do not enforce storage caps (never binding in these instances).
* The fairness stage in daily windows is myopic (§5). Ablation/sensitivity/Pareto use 12 seeds (4 instances for Pareto).
* Many paired tests; Holm-adjusted p-values are reported, but exploratory sub-analyses (ablation, sensitivity) are not corrected.

## 10. Conclusion
A verified, reproducible multi-period blood-network model with exact shelf-life tracking and a non-anticipative rolling-horizon policy. Coordination and exact optimisation clearly beat independent and greedy operation. Anticipation adds value in this synthetic setting only when a supply outage is announced; for demand surges alone a daily optimiser is as good as the stochastic policy, and the data show no value of perfect information at day 0 (EVPI = 0). Transfers, the reserve and daily fairness did not change patient outcomes here. Statistical power for D/E is limited (20 seeds) and several solver stages were not proven optimal; both are documented rather than hidden.
