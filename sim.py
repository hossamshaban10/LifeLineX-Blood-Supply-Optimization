"""True-age simulator and the experimental systems.

World keeps stock by TRUE remaining life r=1..42. Systems return DayActions in true-age terms:
  ship  [(bank, hosp, group, r, qty)]   trans [(hosp_from, hosp_to, group, r, qty)]   use [(hosp, unit_group, patient_group, r, qty)]
The simulator applies them in the order transfers (from opening stock) -> shipments -> usage, checks every
operation, and computes all metrics from the executed ledger (never from a solver's claims).
"""
from __future__ import annotations
import time
import numpy as np
from config import GROUPS
from problem import from_instance, sub_cost_matrix


class World:
    def __init__(self, inst):
        self.inst, self.cfg = inst, inst.cfg
        self.bank = inst.init_bank.copy(); self.hosp = inst.init_hosp.copy()
        c = self.cfg
        self.m = dict(demand=0, unmet=0, waste=0.0, transport=0.0, subst=0.0)
        self.unmet_h = np.zeros(c.H); self.demand_h = np.zeros(c.H)
        self.closeB = np.zeros((c.B, c.G, c.T))            # closing bank stock by group per day
        self.sub = sub_cost_matrix(inst.compat)
        self.daily = []; self.actions = []

    def start_day(self, t):
        self.bank += self.inst.supply_life[:, :, t, :]

    def _take(self, arr, idx, r, q):
        if q < 0 or arr[idx + (r - 1,)] < q:
            raise RuntimeError(f"invalid take {q} of r={r} at {idx} (have {arr[idx + (r - 1,)]})")
        arr[idx + (r - 1,)] -= q

    def apply(self, t, act):
        inst, c = self.inst, self.cfg
        self.actions.append({k: sorted(map(tuple, v)) for k, v in act.items()})
        D = inst.demand[:, :, t]
        opening = self.hosp.copy()
        sent = np.zeros_like(self.hosp)
        flow_bh = np.zeros((c.B, c.H)); flow_hh = np.zeros((c.H, c.H))
        for (h, h2, g, r, q) in act.get("trans", []):
            if q <= 0: continue
            sent[h, g, r - 1] += q
            if sent[h, g, r - 1] > opening[h, g, r - 1]: raise RuntimeError("transfer beyond opening stock")
            self._take(self.hosp, (h, g), r, q); self.hosp[h2, g, r - 1] += q
            flow_hh[h, h2] += q; self.m["transport"] += c.unit_cost_per_km * inst.hdist[h, h2] * q
        for (b, h, g, r, q) in act.get("ship", []):
            if q <= 0: continue
            if not inst.route_up[b, h, t] or not inst.bank_up[b, t]: raise RuntimeError("route/bank down")
            self._take(self.bank, (b, g), r, q); self.hosp[h, g, r - 1] += q
            flow_bh[b, h] += q; self.m["transport"] += inst.unit_cost[b, h] * q
        if (flow_bh > c.route_cap + 1e-9).any() or (flow_hh > c.transfer_cap + 1e-9).any(): raise RuntimeError("capacity")
        self.m["transport"] += float((inst.fixed_cost * (flow_bh > 0)).sum())
        fixed_t = c.fixed_cost_base + c.fixed_cost_per_km * inst.hdist
        self.m["transport"] += float((fixed_t * (flow_hh > 0)).sum())
        served = np.zeros((c.H, c.G), int)
        for (h, g, d, r, q) in act.get("use", []):
            if q <= 0: continue
            if not inst.compat[g, d]: raise RuntimeError("incompatible usage")
            self._take(self.hosp, (h, g), r, q); served[h, d] += q
            self.m["subst"] += self.sub[g, d] * q
        if (served > D).any(): raise RuntimeError("served more than demand")
        un = D - served
        self.m["demand"] += int(D.sum()); self.m["unmet"] += int(un.sum())
        self.unmet_h += un.sum(axis=1); self.demand_h += D.sum(axis=1)
        self.m["waste"] += float(self.bank[:, :, 0].sum() + self.hosp[:, :, 0].sum())
        for A in (self.bank, self.hosp):                      # end of day: r=1 expires, everything else ages
            A[:, :, :-1] = A[:, :, 1:]; A[:, :, -1] = 0
        self.closeB[:, :, t] = self.bank.sum(axis=2)
        self.daily.append(dict(day=t, demand=int(D.sum()), unmet=int(un.sum())))
        return un

    def metrics(self, reserve_target):
        c, m = self.cfg, dict(self.m)
        m["service_level"] = 1 - m["unmet"] / max(1, m["demand"])
        ok = self.demand_h >= c.d_min
        m["theta"] = float((self.unmet_h[ok] / self.demand_h[ok]).max()) if ok.any() else 0.0
        x = 1 - self.unmet_h[self.demand_h > 0] / self.demand_h[self.demand_h > 0]
        m["jain"] = float(x.sum() ** 2 / (len(x) * (x ** 2).sum())) if (x ** 2).sum() > 0 else 1.0
        crit = [GROUPS.index(g) for g in c.crit_groups]
        best = None
        for b in range(c.B):                                  # reserve shortfall against the best single reserve bank
            v = sum(max(0.0, reserve_target[b, g] - self.closeB[b, g, s]) for g in crit for s in range(c.T))
            best = v if best is None else min(best, v)
        m["reserve_gap"] = float(best)
        m["atrisk_end"] = int(self.bank[:, :, :7].sum() + self.hosp[:, :, :7].sum())   # units with <= 7 days left after day T
        return m


def reserve_target(inst):
    from config import GROUPS as G_
    crit = np.array([g in inst.cfg.crit_groups for g in G_])
    return np.round(inst.cfg.reserve_target * inst.lam_supply[:, :, 0]).astype(int) * crit[None, :]


# ------------------------------------------------------------------ A and B (rule-based)
def greedy_day(world, inst, t, pooled: bool, transfers: bool):
    c = inst.cfg; G = c.G
    D = inst.demand[:, :, t].copy()
    bank, hosp = world.bank.copy(), world.hosp.copy()
    sub = world.sub
    subs = {d: [d] + sorted([g for g in range(G) if g != d and inst.compat[g, d]], key=lambda g: sub[g, d]) for d in range(G)}
    order = sorted(range(c.H), key=lambda h: (-c.hospital_priority[h], h))
    cap = np.full((c.B, c.H), c.route_cap, float)
    suppliers = [set() for _ in range(c.H)]
    ship, trans, use = [], [], []
    need = D.copy()
    for h in order:                                           # 1) own stock, oldest first
        for d in range(G):
            for g in subs[d]:
                for r in range(1, c.R_life + 1):
                    if need[h, d] == 0: break
                    q = int(min(need[h, d], hosp[h, g, r - 1]))
                    if q: hosp[h, g, r - 1] -= q; need[h, d] -= q; use.append((h, g, d, r, q))
    catch = np.argmin(inst.dist, axis=0)                      # nearest bank per hospital (catchment for system A)
    for h in order:                                           # 2) banks, nearest first
        banks = sorted(range(c.B), key=lambda b: inst.dist[b, h]) if pooled else [int(catch[h])]
        for d in range(G):
            for b in banks:
                if need[h, d] == 0: break
                if not inst.route_up[b, h, t] or not inst.bank_up[b, t] or cap[b, h] <= 0: continue
                if b not in suppliers[h] and len(suppliers[h]) >= c.k_sup: continue
                for g in subs[d]:
                    for r in range(1, c.R_life + 1):
                        q = int(min(need[h, d], bank[b, g, r - 1], cap[b, h]))
                        if q:
                            bank[b, g, r - 1] -= q; need[h, d] -= q; cap[b, h] -= q; suppliers[h].add(b)
                            ship.append((b, h, g, r, q)); use.append((h, g, d, r, q))
                    if need[h, d] == 0: break
    if transfers:                                             # 3) surplus transfers, nearest first (opening stock left after own use)
        sent_g = np.zeros((c.H, G)); recv_g = np.zeros((c.H, G)); tcap = np.full((c.H, c.H), c.transfer_cap, float)
        for h in order:
            for d in range(G):
                if need[h, d] == 0: continue
                for h2 in sorted([x for x in range(c.H) if x != h], key=lambda x: inst.hdist[h, x]):
                    if need[h, d] == 0: break
                    for g in subs[d]:
                        if sent_g[h, g] > 0 or recv_g[h2, g] > 0: continue
                        if any(inst.compat[g, dd] and need[h2, dd] > 0 for dd in range(G)): continue   # sender must have no unmet demand
                        if tcap[h2, h] <= 0 or tcap[h, h2] < c.transfer_cap: continue                   # no two-way flow
                        for r in range(1, c.R_life + 1):
                            q = int(min(need[h, d], hosp[h2, g, r - 1], tcap[h2, h]))
                            if q:
                                hosp[h2, g, r - 1] -= q; need[h, d] -= q; tcap[h2, h] -= q; sent_g[h2, g] += q; recv_g[h, g] += q
                                trans.append((h2, h, g, r, q)); use.append((h, g, d, r, q))
                        if need[h, d] == 0: break
    return dict(ship=ship, trans=trans, use=use)


def run_rule(inst, pooled: bool, transfers: bool):
    w = World(inst); t0 = time.time()
    for t in range(inst.cfg.T):
        w.start_day(t)
        w.apply(t, greedy_day(w, inst, t, pooled, transfers))
    m = w.metrics(reserve_target(inst)); m["runtime"] = time.time() - t0; m["max_gap"] = 0.0; m["non_optimal"] = 0
    return m, w


def run_A(inst): return run_rule(inst, pooled=False, transfers=False)    # independent catchments
def run_B(inst): return run_rule(inst, pooled=True, transfers=True)      # greedy redistribution


# ------------------------------------------------------------------ plan -> true-age actions (oldest first inside a class)
def realize(world, plan, W, E):
    """Convert day-0 records of a window plan (aggregated classes) into true-age actions.
    Classes c < W+E map to r=c+1 exactly; the INF class (r >= W+E+1) is served oldest-first."""
    inst, c = world.inst, world.cfg
    lo_inf = W + E + 1
    hosp, bank = world.hosp.copy(), world.bank.copy()
    def take(arr, idx, cls, q):
        out = []
        rs = [cls + 1] if cls < W + E else range(lo_inf, c.R_life + 1)
        for r in rs:
            if q == 0: break
            k = int(min(q, arr[idx + (r - 1,)]))
            if k: arr[idx + (r - 1,)] -= k; out.append((r, k)); q -= k
        if q: raise RuntimeError("realize: class stock short")
        return out
    act = dict(ship=[], trans=[], use=[])
    for (_, h, h2, g, cl, q) in plan["trans"]:
        if _ != 0: continue
        for r, k in take(hosp, (h, g), cl, q): hosp[h2, g, r - 1] += k; act["trans"].append((h, h2, g, r, k))
    for (d0, b, h, g, cl, q) in plan["ship"]:
        if d0 != 0: continue
        for r, k in take(bank, (b, g), cl, q): hosp[h, g, r - 1] += k; act["ship"].append((b, h, g, r, k))
    for (d0, h, g, d, cl, q) in plan["use"]:
        if d0 != 0: continue
        for r, k in take(hosp, (h, g), cl, q): act["use"].append((h, g, d, r, k))
    return act


def run_C(inst, tl=20.0, gap=0.0, stages=("unmet", "reserve", "waste", "subst", "transport"), no_transfers=False):
    """Daily MIP: every day solve the W=1 MILP on the TRUE state with that day's demand known."""
    w = World(inst); t0 = time.time(); gaps = []; nonopt = 0
    for t in range(inst.cfg.T):
        w.start_day(t)
        # state passed to from_instance is taken AFTER arrivals; arrivals are therefore removed from the window data
        P, plan, log, rep = _solve_window_noarr(inst, w, t, 1, 0, None, list(stages), tl, gap, no_transfers)
        for s in log["stages"]:
            gaps.append(s["gap"]); nonopt += (not s["optimal"])
        w.apply(t, realize(w, plan, 1, 0))
    m = w.metrics(reserve_target(inst)); m["runtime"] = time.time() - t0; m["max_gap"] = max(gaps or [0]); m["non_optimal"] = nonopt
    return m, w


def _solve_window_noarr(inst, w, t, W, E, phi, stages, tl, gap, no_transfers=False):
    """Window problem whose opening state already includes day-t arrivals (w.start_day was called)."""
    from model import solve
    from verifier import verify
    P = from_instance(inst, t0=t, W=W, E=E, phi=phi, state=(w.bank, w.hosp))
    P.arr[:, :, 0] = 0                                    # today's arrivals are already in the state (as INF-class units)
    if no_transfers: P.t_ok[:] = False                    # ablation: hospital-to-hospital transfers forbidden
    plan, log = solve(P, stages=stages, time_limit=tl, gap=gap)
    rep = verify(P, plan)
    if not rep.ok: raise RuntimeError(f"verifier rejected window plan at day {t}: {rep.errors[:3]}")
    return P, plan, log, rep


def run_E(inst, tl=40.0, gap=0.01, stages=("unmet", "reserve", "waste", "subst", "transport")):
    """Clairvoyant benchmark: ONE solve of the whole horizon with the realized demand/supply known.
    It is an upper-quality BOUND (perfect information), not an implementable policy; metrics come from the verifier."""
    from model import solve
    from verifier import verify
    t0 = time.time()
    P = from_instance(inst)
    plan, log = solve(P, stages=list(stages), time_limit=tl, gap=gap)
    rep = verify(P, plan)
    if not rep.ok: raise RuntimeError(f"verifier rejected clairvoyant plan: {rep.errors[:3]}")
    v, info = rep.values, rep.info
    ok = [h for h in range(P.H) if P.D[h].sum() >= P.d_min]
    un_h = np.zeros(P.H)
    for (h, d, s_), q in plan["unmet"].items(): un_h[h] += q
    dem_h = P.D.sum(axis=(1, 2))
    x = 1 - un_h[dem_h > 0] / dem_h[dem_h > 0]
    stage_rows = [[0, s_["stage"], s_["status"], int(s_["optimal"]), int(s_.get("carried", False)), round(s_["gap"], 5), round(s_["seconds"], 2)] for s_ in log["stages"]]
    m = dict(demand=info["demand"], unmet=v["unmet"], waste=info["waste_units"], transport=v["transport"], subst=v["subst"],
             service_level=info["service_level"], theta=v["fairness"], jain=float(x.sum() ** 2 / (len(x) * (x ** 2).sum())),
             reserve_gap=v["reserve"], runtime=time.time() - t0, max_gap=max(s_["gap"] for s_ in log["stages"]),
             non_optimal=sum(not s_["optimal"] for s_ in log["stages"]))
    m.update(_stage_summary(stage_rows))
    return m, log


# ------------------------------------------------------------------ D: stochastic rolling horizon with non-anticipativity
def _scenario_view(inst, t, Wd, S, rep_seed, lam_d, lam_s, mean_scenario=False):
    """S sampled futures for days t+1..t+Wd-1; day t uses the REAL demand (known when deciding) and arrivals already in the state.
    Common random numbers: the stream depends only on (instance seed, t, scenario index)."""
    import dataclasses
    views = []
    for k in range(S):
        rng = np.random.default_rng(np.random.SeedSequence([int(inst.seed), 9000 + t, k]))
        dem = inst.demand.copy(); sup = inst.supply.copy()
        for s in range(t + 1, min(inst.cfg.T, t + Wd)):
            if mean_scenario: dem[:, :, s] = np.rint(lam_d[:, :, s]); sup[:, :, s] = np.rint(lam_s[:, :, s])
            else: dem[:, :, s] = rng.poisson(lam_d[:, :, s]); sup[:, :, s] = rng.poisson(lam_s[:, :, s])
        # beyond the window nothing is read; days after t+Wd-1 are left unchanged but never used
        views.append(dataclasses.replace(inst, demand=dem, supply=sup))
    return views


def run_D(inst, S=4, Wd=3, tl=15.0, gap=0.02, stages=("unmet", "reserve", "waste", "subst", "transport"), use_future=True, tweak=None, mean_scenario=False):
    """Rolling horizon: each day solve ONE stochastic window (S scenarios, shared day-0 decisions), execute day 0 on the TRUE state, repeat.
    use_future=False gives the 'No Future Scenarios' ablation (window length 1 = system C).
    `tweak(inst)` is used only by the leakage test (it alters realized FUTURE data that must not influence decisions)."""
    from model import solve_scenarios
    from verifier import verify
    from generator import forecast
    w = World(inst); t0 = time.time(); gaps = []; nonopt = 0; stage_rows = []
    lam_d, lam_s = forecast(inst)
    for t in range(inst.cfg.T):
        w.start_day(t)
        W = min(Wd, inst.cfg.T - t) if use_future else 1
        views = _scenario_view(inst, t, W, S if W > 1 else 1, inst.seed, lam_d, lam_s, mean_scenario)
        Ps = []
        for v in views:
            P = from_instance(v, t0=t, W=W, E=0, state=(w.bank, w.hosp)); P.arr[:, :, 0] = 0; Ps.append(P)
        plans, log = solve_scenarios(Ps, stages=list(stages), time_limit=tl, gap=gap)
        for P, pl in zip(Ps, plans):
            pl["claimed"] = {}
            rep = verify(P, pl, check_claims=False)
            if not rep.ok: raise RuntimeError(f"verifier rejected scenario plan at day {t}: {rep.errors[:3]}")
        d0 = lambda pl: sorted(r for k in ("ship", "trans", "use") for r in map(lambda x: (k,) + tuple(x), pl[k]) if r[1] == 0)
        if any(d0(p) != d0(plans[0]) for p in plans[1:]): raise RuntimeError("non-anticipativity violated")
        for s_ in log["stages"]:
            gaps.append(s_["gap"]); nonopt += (not s_["optimal"])
            stage_rows.append([t, s_["stage"], s_["status"], int(s_["optimal"]), int(s_.get("carried", False)), round(s_["gap"], 5), round(s_["seconds"], 2)])
        w.apply(t, realize(w, plans[0], W, 0))
    m = w.metrics(reserve_target(inst)); m["runtime"] = time.time() - t0; m["max_gap"] = max(gaps or [0]); m["non_optimal"] = nonopt
    m.update(_stage_summary(stage_rows))
    return m, w


def _stage_summary(rows):
    """rows = [day, stage, highs_status, optimal, carried, gap, seconds]. Run status: Optimal if every stage was proven optimal,
    otherwise 'Feasible with time limit' (some stage stopped by a limit; 'carried' stages returned no incumbent and reuse the previous
    stage's feasible solution). Infeasible / Failed runs raise and are recorded by the runner."""
    import json
    n = len(rows); opt = sum(r[3] for r in rows); car = sum(r[4] for r in rows)
    return dict(n_stages=n, n_opt=opt, n_tl=n - opt - car, n_carried=car,
                status="Optimal" if opt == n else "Feasible with time limit", stage_log=json.dumps(rows, separators=(",", ":")))
