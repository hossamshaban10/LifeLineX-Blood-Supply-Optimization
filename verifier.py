"""INDEPENDENT verifier.

Imports nothing from model.py. It takes the data container (problem.Problem) and a plan made of plain records,
then replays the window day by day with an explicit stock ledger, as an event simulator:

  arrivals -> shipments (bank->hospital) -> transfers (hospital->hospital, from OPENING stock only)
           -> clinical usage -> demand check -> end-of-day expiry

and recomputes every constraint and every objective component from scratch. It never reads the model's
variables, matrices or bounds. Plan format:
  ship  [(day, bank, hosp, group, class, qty)]
  trans [(day, hosp_from, hosp_to, group, class, qty)]
  use   [(day, hosp, unit_group, patient_group, class, qty)]
  unmet {(hosp, patient_group, day): qty}
  z     [reserve banks]
  claimed {stage: value}   (values the solver says it achieved)
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np


class Report:
    def __init__(self):
        self.errors, self.values, self.fifo_violations, self.info = [], {}, 0, {}

    @property
    def ok(self):
        return not self.errors

    def err(self, msg):
        if len(self.errors) < 50:
            self.errors.append(msg)


def verify(P, plan, tol: float = 1e-3, check_claims: bool = True) -> Report:
    rep = Report()
    B, H, G, W, E, C = P.B, P.H, P.G, P.W, P.E, P.C
    INF = C - 1
    usable = lambda c, s: (0 <= c < C) and (c == INF or s <= c)

    stB = P.openB.astype(int).copy()
    stH = P.openH.astype(int).copy()
    by_day = lambda recs: defaultdict(list, {})
    ship, trans, use = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in plan["ship"]: ship[r[0]].append(r)
    for r in plan["trans"]: trans[r[0]].append(r)
    for r in plan["use"]: use[r[0]].append(r)
    unmet = dict(plan.get("unmet", {}))
    for key, q in unmet.items():
        if q < 0: rep.err(f"negative unmet {key}")

    waste_units = 0.0
    transport = 0.0
    subst = 0.0
    served_total = np.zeros((H, G))
    closingB = np.zeros((B, G, W))
    atrisk = 0.0
    z = set(plan.get("z", []))
    fifo = 0
    ever_pairs = defaultdict(float)

    for s in range(W):
        stB[:, :, INF] += P.arr[:, :, s]
        snapH = stH.copy()
        used_open = np.zeros((H, G, C), int)
        outB = np.zeros((B, G, C), int); outH = np.zeros((H, G, C), int)
        flow_bh = np.zeros((B, H)); flow_hh = np.zeros((H, H))
        sent_g = np.zeros((H, G)); recv_g = np.zeros((H, G))

        for (_, b, h, g, c, q) in ship[s]:
            if not (isinstance(q, (int, np.integer)) and q > 0): rep.err(f"day {s}: bad shipment qty {q}"); continue
            if not usable(c, s): rep.err(f"day {s}: shipment of expired/invalid class {c} from bank {b}"); continue
            if not P.route_up[b, h, s] or not P.bank_up[b, s]: rep.err(f"day {s}: route {b}->{h} or bank {b} is down")
            stB[b, g, c] -= q
            if stB[b, g, c] < 0: rep.err(f"day {s}: bank {b} group {g} class {c} overdrawn")
            stH[h, g, c] += q
            flow_bh[b, h] += q; outB[b, g, c] += q
            transport += P.unit_cost[b, h] * q

        for h in range(H):
            sup = int((flow_bh[:, h] > 0).sum())
            if sup > P.k_sup: rep.err(f"day {s}: hospital {h} has {sup} suppliers (max {P.k_sup})")
        for b in range(B):
            for h in range(H):
                if flow_bh[b, h] > P.K[b, h] + 1e-9: rep.err(f"day {s}: route {b}->{h} over capacity")
                if flow_bh[b, h] > 0: transport += P.fixed_cost[b, h]

        for (_, h, h2, g, c, q) in trans[s]:
            if not (isinstance(q, (int, np.integer)) and q > 0): rep.err(f"day {s}: bad transfer qty {q}"); continue
            if h == h2 or not P.t_ok[h, h2]: rep.err(f"day {s}: transfer {h}->{h2} not allowed"); continue
            if not usable(c, s): rep.err(f"day {s}: transfer of expired/invalid class {c}"); continue
            used_open[h, g, c] += q
            if used_open[h, g, c] > snapH[h, g, c]:
                rep.err(f"day {s}: hospital {h} transfers more than its opening stock (group {g}, class {c})")
            stH[h, g, c] -= q; stH[h2, g, c] += q
            flow_hh[h, h2] += q; outH[h, g, c] += q
            sent_g[h, g] += q; recv_g[h2, g] += q
            transport += P.t_cost[h, h2] * q
        for h in range(H):
            for h2 in range(H):
                if flow_hh[h, h2] > P.Kt[h, h2] + 1e-9: rep.err(f"day {s}: transfer {h}->{h2} over capacity")
                if flow_hh[h, h2] > 0:
                    transport += P.t_fixed[h, h2]
                    if h < h2 and flow_hh[h2, h] > 0: rep.err(f"day {s}: two-way transfer {h}<->{h2}")

        served = np.zeros((H, G))
        for (_, h, g, d, c, q) in use[s]:
            if not (isinstance(q, (int, np.integer)) and q > 0): rep.err(f"day {s}: bad usage qty {q}"); continue
            if not P.compat[g, d]: rep.err(f"day {s}: group {g} unit used for incompatible patient group {d}"); continue
            if not usable(c, s): rep.err(f"day {s}: used expired/invalid class {c} at hospital {h}"); continue
            stH[h, g, c] -= q
            if stH[h, g, c] < 0: rep.err(f"day {s}: hospital {h} group {g} class {c} overdrawn")
            served[h, d] += q; outH[h, g, c] += q
            subst += P.sub_cost[g, d] * q
        served_total += served
        for h in range(H):
            for d in range(G):
                u = unmet.get((h, d, s), 0)
                if served[h, d] + u != P.D[h, d, s]:
                    rep.err(f"day {s}: demand mismatch hospital {h} group {d}: served {served[h,d]} + unmet {u} != {P.D[h,d,s]}")
        for h in range(H):                                   # surplus-only / no cross-hauling rule
            for g in range(G):
                if sent_g[h, g] > 0:
                    if recv_g[h, g] > 0: rep.err(f"day {s}: hospital {h} sends and receives group {g}")
                    for d in range(G):
                        if P.compat[g, d] and unmet.get((h, d, s), 0) > 0:
                            rep.err(f"day {s}: hospital {h} exports group {g} while it has unmet demand for group {d}")

        # FIFO audit: any outflow of a class while an OLDER class of the same group is left unused at the location
        for g in range(G):
            for b in range(B):
                used = [c for c in range(C) if outB[b, g, c] > 0]
                left = [c for c in range(C) if stB[b, g, c] > 0]
                if used and left and min(left) < max(used): fifo += 1
            for h in range(H):
                used = [c for c in range(C) if outH[h, g, c] > 0]
                left = [c for c in range(C) if stH[h, g, c] > 0]
                if used and left and min(left) < max(used): fifo += 1

        # end of day: exact classes with c == s expire
        if s < C - 1:
            waste_units += stB[:, :, s].sum() + stH[:, :, s].sum()
            stB[:, :, s] = 0; stH[:, :, s] = 0
        if (stB < 0).any() or (stH < 0).any(): rep.err(f"day {s}: negative stock after expiry")
        for b in range(B):
            if stB[b].sum() > P.capB[b] + 1e-9: rep.err(f"day {s}: bank {b} storage exceeded")
            closingB[b, :, s] = stB[b].sum(axis=1)
        for h in range(H):
            if stH[h].sum() > P.capH[h] + 1e-9: rep.err(f"day {s}: hospital {h} storage exceeded")
        if s == W - 1:
            for k in range(E):
                atrisk += P.phi[k] * (stB[:, :, W + k].sum() + stH[:, :, W + k].sum())

    if P.R.sum() > 0:
        if len(z) != P.K_R or any(not (0 <= b < B) for b in z): rep.err(f"reserve sites {sorted(z)} != exactly {P.K_R}")
    reserve = 0.0
    for b in range(B):
        for g in range(G):
            if P.R[b, g] > 0 and b in z:
                for s in range(W):
                    reserve += max(0.0, P.R[b, g] - closingB[b, g, s])

    theta = 0.0
    for h in range(H):
        dtot = P.D[h].sum()
        if dtot >= P.d_min:
            sh = sum(v for (hh, d, s), v in unmet.items() if hh == h) / dtot
            theta = max(theta, sh)

    rep.values = dict(unmet=float(sum(unmet.values())), reserve=reserve, waste=waste_units + atrisk,
                      subst=subst, transport=transport, fairness=theta)
    rep.info = dict(waste_units=waste_units, atrisk=atrisk, served=int(served_total.sum()),
                    demand=int(P.D.sum()), service_level=float(served_total.sum() / max(1, P.D.sum())))
    rep.fifo_violations = fifo
    if check_claims:
        exact = plan.get("claimed_exact")                 # stages the solver proved optimal; None = treat every claim as exact
        for k, cv in plan.get("claimed", {}).items():
            if k not in rep.values: continue
            if exact is None or k in exact:
                if abs(rep.values[k] - cv) > tol:
                    rep.err(f"claimed {k}={cv:.6f} but recomputed {rep.values[k]:.6f}")
            elif rep.values[k] > cv + tol:               # a stage stopped by a limit: later stages may only IMPROVE on its incumbent
                rep.err(f"claimed (non-optimal) {k}={cv:.6f} but recomputed {rep.values[k]:.6f} is worse")
    return rep
