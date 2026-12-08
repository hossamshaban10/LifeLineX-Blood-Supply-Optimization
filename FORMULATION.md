# LifeLine X — Mathematical Formulation

This document is the specification of `model.py` (core MILP), `verifier.py` (independent check) and `sim.py` (systems A–E).
Every symbol below exists in the code. All operational data are **synthetic** (see `config.py: SOURCES`).

## 1. Sets and indices
| Symbol | Meaning | Value |
|---|---|---|
| b ∈ 𝔅 | blood banks | 3 |
| h, h′ ∈ ℋ | hospitals | 6 |
| g ∈ 𝒢 | ABO/Rh group of a **unit** (A+, O+, B+, AB+, A−, O−, B−, AB−) | 8 |
| d ∈ 𝒢 | ABO/Rh group of a **patient** | 8 |
| s ∈ {0,…,W−1} | day inside the planning window (W = remaining days for system E, 1 for C, 2 for D) | ≤ 7 |
| c ∈ 𝒞 = {0,…,W+E−1} ∪ {INF} | expiry class (see §3) | |

## 2. Parameters
| Symbol | Meaning |
|---|---|
| D[h,d,s] ∈ ℤ₊ | patient demand (units) |
| A[b,g,s] ∈ ℤ₊ | donations arriving at bank b on day s (always enter class INF) |
| O^B[b,g,c], O^H[h,g,c] | opening stock by class |
| κ[g,d] ∈ {0,1} | compatibility (27 allowed pairs; Rh+ never to an Rh− patient) |
| p[b,h], f[b,h] | per-unit and fixed cost of route b→h (distance-based) |
| p′[h,h′], f′[h,h′] | same for hospital transfers |
| K[b,h], K′[h,h′] | route capacities per day (60 / 30) |
| up[b,h,s], upB[b,s] ∈ {0,1} | route / bank available (outages) |
| Cap^B[b], Cap^H[h] | storage capacity on closing stock |
| R[b,g] | reserve target (nonzero only for g ∈ {O−, O+}) ; K_R = 1 reserve bank |
| k_sup = 2 | at most 2 banks may supply one hospital on one day |
| D_min = 10 | hospitals with window demand below D_min are excluded from the fairness measure |
| σ[g,d] | substitution cost: 0 same group; 1 other compatible group; +2 when the donor is O− |

## 3. Shelf life: exact tracking with expiry classes
True remaining life r ∈ {1,…,42} is stored in the generator and in the simulator (`sim.World`).
Inside a window of W days a unit with remaining life r is mapped to class c = r−1 if r−1 < W+E, otherwise to class INF.
A unit of class c can be used on window days s ≤ c (usable(c,s)); if unused it is **wasted at the end of day s = c**.
INF units cannot expire inside the window, so the aggregation is exact, not an approximation. New donations arrive with 35–42 days left
(≥ W+E, asserted), hence always in INF. E = 0 in all experiments (the optional at-risk look-ahead with weights φ is implemented and tested but unused).

## 4. Timing within a day s
arrivals → shipments (bank→hospital) and transfers (hospital→hospital, only from the **opening** stock) → clinical usage → end-of-day expiry → closing stock.
Same-day delivery (no transit time) is an explicit assumption.

## 5. Decision variables
| Variable | Domain | Meaning |
|---|---|---|
| x[b,h,g,c,s] | ℤ, 0 ≤ x ≤ min(K, stock bound) | units shipped from b to h |
| y[b,h,s] | {0,1} | route b→h used |
| m[h,h′,g,c,s] | ℤ, 0 ≤ m ≤ K′ | units transferred |
| q[h,h′,s] | {0,1} | transfer route used |
| v[h,g,d,c,s] | ℤ, 0 ≤ v ≤ D[h,d,s] | units of group g (class c) given to patients of group d (only if κ[g,d]=1) |
| u[h,d,s] | ℝ₊, ≤ D | unmet demand (integral at optimality) |
| I^B[b,g,c,s], I^H[h,g,c,s] | ℝ₊ | closing stock (class c); the class that expires on day s is the waste variable w^B, w^H |
| σ_G[h,g,s] | {0,1} | hospital h acts as **sender** (1) / **receiver** (0) of group g on day s |
| z[b] | {0,1} | bank b is the reserve bank (exactly K_R of them) |
| ρ[b,g,s] | ℝ₊ | reserve shortfall |
| θ | [0,1] | worst hospital unmet share (only when the fairness stage is active) |

## 6. Constraints
1. **Bank balance** (per b,g,usable c,s): Σ_h x + I^B[b,g,c,s] = I^B[b,g,c,s−1] (or O^B at s=0) + A·1[c=INF].
2. **Hospital balance**: I^H[h,g,c,s] + Σ_d v + Σ_{h′} m[h,h′] = I^H[h,g,c,s−1] (or O^H) + Σ_b x[b,h] + Σ_{h′} m[h′,h].
3. **Transfers only from opening stock**: Σ_{h′} m[h,h′,g,c,s] ≤ I^H[h,g,c,s−1] (or O^H at s=0).
4. **Demand equality**: Σ_{g,c} v[h,g,d,c,s] + u[h,d,s] = D[h,d,s].
5. **Route capacity with if-A-then-B linking**: Σ_{g,c} x[b,h,g,c,s] ≤ M_{bh}·y[b,h,s] with M = min(K, Σ individual bounds); strengthened by x ≤ ub_x·y per variable (valid, tested: same optimum, smaller LP gap). Routes that are down get no variables.
6. **Supplier limit**: Σ_b y[b,h,s] ≤ k_sup.
7. **Transfers**: Σ m ≤ K′·q; q[h,h′,s] + q[h′,h,s] ≤ 1 (no two-way flow).
8. **Sender/receiver exclusivity (surplus-only)** for each (h,g,s): Σ_{h′} m[h,h′,g] ≤ M·σ_G; Σ_{h′} m[h′,h,g] ≤ M(1−σ_G); and if h sends group g, it has no unmet demand it could cover with g: u[h,d,s] ≤ D[h,d,s]·(1−σ_G[h,g,s]) for every d with κ[g,d]=1. This prevents cross-hauling and exporting stock while patients wait.
9. **Storage** (closing stock): Σ I^B[b,·,·,s] ≤ Cap^B[b]; Σ I^H[h,·,·,s] ≤ Cap^H[h].
10. **Reserve**: Σ_b z[b] = K_R; ρ[b,g,s] ≥ R[b,g]·z[b] − Σ_c I^B[b,g,c,s] for g ∈ critical groups.
11. **Fairness** (when active): Σ_{d,s} u[h,d,s] ≤ θ · Σ_{d,s} D[h,d,s] for every h with window demand ≥ D_min.
12. **Exact FIFO** (optional, `enforce_fifo`): chain binaries force a younger class to be used only when every older class of that group at that location is exhausted.
   The default plans use class-level FIFO inside the solver and **oldest-first inside a class** when converted to true-age actions (`sim.realize`);
   FIFO post-processing of arbitrary plans is **not** assumed safe (history swaps cascade through shipments and transfers); the verifier counts FIFO violations.

## 7. Objective — lexicographic (stage k is minimised, its optimum is then fixed by a constraint before stage k+1)
1. **Unmet**: Σ u (patients first).
2. **Fairness θ** (system C, D, E “full”; removed in the “No Fairness” ablation): minimise the worst hospital share among minimum-unmet solutions.
3. **Reserve**: Σ ρ.
4. **Waste**: Σ expired units (+ Σ φ_k·at-risk stock after the window, unused since E = 0).
5. **Substitution**: Σ σ[g,d]·v (keep O− for those who need it).
6. **Transport**: Σ p·x + Σ f·y + Σ p′·m + Σ f′·q.

Lexicographic order is used instead of a weighted sum so that no weight can trade a patient’s unit for money, and no tuning weights exist.
Integral stages are rounded before being fixed (removes big-M noise); fixing uses slack 10⁻³ + 10⁻⁶|value|, far below one unit.
A stage with value 0 fixes all its variables to 0 (smaller subsequent models).
**Honesty rule**: a stage stopped by a time limit is reported as *non-optimal* with its MIP gap. If the solver returns no incumbent for a stage, the previous stage’s solution (feasible for all stage constraints) is carried and the stage is flagged `carried`, gap = 1 (unknown). Later stages may only improve earlier non-optimal incumbents; the verifier checks this one-sided.

## 8. Systems (all executed by `sim.World` on the **true** state; metrics come from the executed ledger, never from a solver claim)
| | System | Information | Decision rule |
|---|---|---|---|
| A | Independent inventory | today’s demand | each hospital uses own stock then its nearest bank only; no transfers; FIFO |
| B | Greedy redistribution | today’s demand | own stock → nearest compatible bank stock → nearest surplus hospitals (sender has no unmet demand for that group) |
| C | Daily MIP | today’s demand (W = 1) | full lexicographic MILP on the true state, executed, repeat |
| D | Stochastic rolling horizon | today’s demand + forecast for the next day(s) as S sampled scenarios | one MILP per day with W = 2, S = 3 scenario copies; day-0 variables x,y,m,q,v,z **shared** across scenarios (non-anticipativity), later days scenario-specific; only day 0 is executed, then re-plan from the true state |
| E | Clairvoyant | the whole realized week | one MILP for the week; a **bound**, not an implementable policy |

Forecast for D (`generator.forecast`): baseline expectation with the *announced* scenario effect (type and timing known, realized size not). It never reads realized draws (tested: changing realized future data does not change D’s earlier decisions; forecast mean tested against 40 simulated instances).
Scenarios for future days are Poisson draws with common random numbers per (seed, day, scenario index), so every comparison is paired.

## 9. Limits and assumptions
* Synthetic data; real anchors only for group shares, population and donation rate. No real-data claims are made.
* Same-day delivery, one product (RBC), exact integer units, one reserve bank, no donor-side model.
* HiGHS on 2 CPUs: week-long MILP ≈ 12k variables; time limits per stage are in `run_experiments.py` and every run reports its MIP gap and the number of non-optimal stages.
* D uses a 2-day window and 3 scenarios because larger stochastic windows could not be solved to a useful incumbent on this hardware; this is a computational limit, not a modelling claim.
