"""Core multi-period lexicographic MILP for blood allocation (HiGHS through SciPy).

Every symbol follows FORMULATION.md. The model returns a solver-agnostic PLAN (lists of records) that the
independent verifier (verifier.py) re-checks without importing anything from this file.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix, csr_matrix, vstack
from problem import Problem

STAGES = ["unmet", "reserve", "waste", "subst", "transport"]    # default lexicographic order


class Model:
    pass


def build(P: Problem, strengthen: bool = True, enforce_fifo: bool = False, with_theta: bool = False) -> Model:
    B, H, G, W, E, C = P.B, P.H, P.G, P.W, P.E, P.C
    INF = C - 1
    lb, ub, integ = [], [], []
    ri, rj, rv, rlo, rhi = [], [], [], [], []

    def var(lo, hi, i):
        lb.append(float(lo)); ub.append(float(hi)); integ.append(1 if i else 0)
        return len(lb) - 1

    def row(terms, lo, hi):
        k = len(rlo)
        for j, v in terms:
            ri.append(k); rj.append(j); rv.append(float(v))
        rlo.append(float(lo)); rhi.append(float(hi))

    def usable(c, s):
        return c == INF or s <= c

    # ---- stock upper bounds (cumulative availability), used to skip empty cells and to tighten big-M
    cumarr = np.cumsum(P.arr, axis=2)
    def ubB(b, g, c, s):
        return P.openB[b, g, c] + (cumarr[b, g, s] if c == INF else 0)
    potH = np.zeros((H, G, C))
    for h in range(H):
        for g in range(G):
            for c in range(C):
                potH[h, g, c] = P.openH[h, g, c] + sum(ubB(b, g, c, W - 1) for b in range(B)) + P.openH[:, g, c].sum() - P.openH[h, g, c]

    X, Y, Mv, Q, V, U, IB, IH, WB, WH, SG = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    # ---- variables
    for s in range(W):
        cs = [c for c in range(C) if usable(c, s)]
        for b in range(B):
            for h in range(H):
                if P.route_up[b, h, s] and P.bank_up[b, s] and P.K[b, h] > 0:
                    Y[b, h, s] = var(0, 1, True)
                    for g in range(G):
                        for c in cs:
                            u_ = min(P.K[b, h], ubB(b, g, c, s))
                            if u_ > 0:
                                X[b, h, g, c, s] = var(0, u_, True)
        for h in range(H):
            for h2 in range(H):
                if P.t_ok[h, h2]:
                    Q[h, h2, s] = var(0, 1, True)
                    for g in range(G):
                        for c in cs:
                            has = (P.openH[h, g, c] > 0) if s == 0 else (potH[h, g, c] > 0)
                            if has:
                                Mv[h, h2, g, c, s] = var(0, P.Kt[h, h2], True)
            for g in range(G):
                SG[h, g, s] = var(0, 1, True)
                for c in cs:
                    if potH[h, g, c] > 0:
                        for d in range(G):
                            if P.compat[g, d] and P.D[h, d, s] > 0:
                                V[h, g, d, c, s] = var(0, P.D[h, d, s], True)
            for d in range(G):
                U[h, d, s] = var(0, P.D[h, d, s], False)
        for g in range(G):
            for c in cs:
                for b in range(B):
                    if ubB(b, g, c, s) > 0:
                        (WB if c == s else IB)[(b, g, s) if c == s else (b, g, c, s)] = var(0, P.capB[b], False)
                for h in range(H):
                    if potH[h, g, c] > 0:
                        (WH if c == s else IH)[(h, g, s) if c == s else (h, g, c, s)] = var(0, P.capH[h] + 1e4 if c == s else P.capH[h], False)

    def bank_close(b, g, c, s):
        return WB.get((b, g, s)) if c == s else IB.get((b, g, c, s))
    def hosp_close(h, g, c, s):
        return WH.get((h, g, s)) if c == s else IH.get((h, g, c, s))

    # ---- inventory balances
    for s in range(W):
        for g in range(G):
            for c in range(C):
                if not usable(c, s):
                    continue
                for b in range(B):
                    cl = bank_close(b, g, c, s)
                    if cl is None:
                        continue
                    terms = [(X[b, h, g, c, s], 1) for h in range(H) if (b, h, g, c, s) in X] + [(cl, 1)]
                    const = 0.0
                    if s == 0:
                        const += P.openB[b, g, c]
                    elif (b, g, c, s - 1) in IB:
                        terms.append((IB[b, g, c, s - 1], -1))
                    if c == INF:
                        const += P.arr[b, g, s]
                    row(terms, const, const)
                for h in range(H):
                    cl = hosp_close(h, g, c, s)
                    if cl is None:
                        continue
                    terms = [(cl, 1)]
                    terms += [(V[h, g, d, c, s], 1) for d in range(G) if (h, g, d, c, s) in V]
                    terms += [(Mv[h, h2, g, c, s], 1) for h2 in range(H) if (h, h2, g, c, s) in Mv]
                    terms += [(X[b, h, g, c, s], -1) for b in range(B) if (b, h, g, c, s) in X]
                    terms += [(Mv[h2, h, g, c, s], -1) for h2 in range(H) if (h2, h, g, c, s) in Mv]
                    const = 0.0
                    if s == 0:
                        const += P.openH[h, g, c]
                    elif (h, g, c, s - 1) in IH:
                        terms.append((IH[h, g, c, s - 1], -1))
                    row(terms, const, const)
                    # transfers leave from OPENING stock only (no re-transfer of units received today)
                    out = [(Mv[h, h2, g, c, s], 1) for h2 in range(H) if (h, h2, g, c, s) in Mv]
                    if out:
                        if s == 0:
                            row(out, -np.inf, P.openH[h, g, c])
                        elif (h, g, c, s - 1) in IH:
                            row(out + [(IH[h, g, c, s - 1], -1)], -np.inf, 0)
                        else:
                            row(out, -np.inf, 0)

    # ---- clinical demand
    for s in range(W):
        for h in range(H):
            for d in range(G):
                terms = [(V[h, g, d, c, s], 1) for g in range(G) for c in range(C) if (h, g, d, c, s) in V]
                row(terms + [(U[h, d, s], 1)], P.D[h, d, s], P.D[h, d, s])

    # ---- routes: capacity, if-A-then-B, tight linking, supplier limit
    for s in range(W):
        for b in range(B):
            for h in range(H):
                if (b, h, s) not in Y:
                    continue
                xs = [(X[k], 1) for k in X if k[0] == b and k[1] == h and k[4] == s]
                if xs:
                    Mtot = min(P.K[b, h], sum(ub[j] for j, _ in xs))
                    row(xs + [(Y[b, h, s], -Mtot)], -np.inf, 0)
                    if strengthen:
                        for j, _ in xs:
                            row([(j, 1), (Y[b, h, s], -ub[j])], -np.inf, 0)
        for h in range(H):
            ys = [(Y[b, h, s], 1) for b in range(B) if (b, h, s) in Y]
            if len(ys) > P.k_sup:
                row(ys, -np.inf, P.k_sup)

    # ---- inter-hospital transfers: capacity, no two-way, sender/receiver exclusivity (surplus-only rule)
    for s in range(W):
        for h in range(H):
            for h2 in range(H):
                if (h, h2, s) not in Q:
                    continue
                ms = [(Mv[k], 1) for k in Mv if k[0] == h and k[1] == h2 and k[4] == s]
                if ms:
                    row(ms + [(Q[h, h2, s], -P.Kt[h, h2])], -np.inf, 0)
                    if strengthen:
                        for j, _ in ms:
                            row([(j, 1), (Q[h, h2, s], -ub[j])], -np.inf, 0)
                if h < h2 and (h2, h, s) in Q:
                    row([(Q[h, h2, s], 1), (Q[h2, h, s], 1)], -np.inf, 1)
        for h in range(H):
            for g in range(G):
                Mx = float(min(P.Kt[h].sum(), P.capH[h]))
                outs = [(Mv[k], 1) for k in Mv if k[0] == h and k[2] == g and k[4] == s]
                ins = [(Mv[k], 1) for k in Mv if k[1] == h and k[2] == g and k[4] == s]
                if outs:
                    row(outs + [(SG[h, g, s], -Mx)], -np.inf, 0)                  # sends g => sigma = 1
                if ins:
                    row(ins + [(SG[h, g, s], Mx)], -np.inf, Mx)                   # receives g => sigma = 0
                if outs:                                                          # a sender has no unmet demand it could cover with g
                    for d in range(G):
                        if P.compat[g, d] and P.D[h, d, s] > 0:
                            row([(U[h, d, s], 1), (SG[h, g, s], P.D[h, d, s])], -np.inf, P.D[h, d, s])

    # ---- storage (closing stock)
    for s in range(W):
        for b in range(B):
            row([(v, 1) for k, v in IB.items() if k[0] == b and k[3] == s], -np.inf, P.capB[b])
        for h in range(H):
            row([(v, 1) for k, v in IH.items() if k[0] == h and k[3] == s], -np.inf, P.capH[h])

    # ---- reserve (facility location): exactly K_R reserve banks, shortfall measured on closing stock
    Z, RV = {}, {}
    if P.R.sum() > 0:
        for b in range(B):
            Z[b] = var(0, 1, True)
        row([(Z[b], 1) for b in range(B)], P.K_R, P.K_R)
        for s in range(W):
            for b in range(B):
                for g in range(G):
                    if P.R[b, g] > 0:
                        RV[b, g, s] = var(0, P.R[b, g], False)
                        terms = [(v, 1) for k, v in IB.items() if k[0] == b and k[1] == g and k[3] == s]
                        row(terms + [(RV[b, g, s], 1), (Z[b], -P.R[b, g])], 0, np.inf)

    # ---- fairness theta (only when requested as a stage)
    TH = None
    if with_theta:
        TH = var(0, 1, False)
        for h in range(H):
            dtot = P.D[h].sum()
            if dtot >= P.d_min:
                row([(U[h, d, s], 1) for d in range(G) for s in range(W)] + [(TH, -dtot)], -np.inf, 0)

    # ---- optional exact FIFO: if a class is used, every older class at that location/group is exhausted
    n_fifo = 0
    if enforce_fifo:
        for s in range(W):
            for g in range(G):
                locs = [("B", b) for b in range(B)] + [("H", h) for h in range(H)]
                for kind, l in locs:
                    cl, touched, rem, bnd = [], {}, {}, {}
                    for c in range(C):
                        if not usable(c, s):
                            continue
                        if kind == "B":
                            t = [X[l, h, g, c, s] for h in range(H) if (l, h, g, c, s) in X]
                            r_ = bank_close(l, g, c, s); bd = ubB(l, g, c, s)
                        else:
                            t = [Mv[l, h2, g, c, s] for h2 in range(H) if (l, h2, g, c, s) in Mv]
                            t += [V[l, g, d, c, s] for d in range(G) if (l, g, d, c, s) in V]
                            r_ = hosp_close(l, g, c, s); bd = potH[l, g, c]
                        if (t or r_ is not None) and bd > 0:
                            cl.append(c); touched[c] = t; rem[c] = r_; bnd[c] = bd
                    xi = {c: var(0, 1, True) for c in cl}; n_fifo += len(cl)
                    for i, c in enumerate(cl):
                        if touched[c]:
                            row([(j, 1) for j in touched[c]] + [(xi[c], -bnd[c])], -np.inf, 0)
                        if i + 1 < len(cl):
                            row([(xi[c], 1), (xi[cl[i + 1]], -1)], 0, np.inf)
                        if i >= 1 and rem[cl[i - 1]] is not None:
                            row([(rem[cl[i - 1]], 1), (xi[c], bnd[cl[i - 1]])], -np.inf, bnd[cl[i - 1]])

    # ---- objective vectors per stage
    n = len(lb)
    def vec(pairs):
        c = np.zeros(n)
        for j, w in pairs:
            c[j] += w
        return c
    obj = {}
    obj["unmet"] = vec([(j, 1) for j in U.values()])
    obj["reserve"] = vec([(j, 1) for j in RV.values()])
    wp = [(j, 1) for j in list(WB.values()) + list(WH.values())]
    for k in range(E):                       # at-risk inventory after the window (phi estimated, see FORMULATION.md)
        c_ = W + k
        wp += [(v, P.phi[k]) for kk, v in IB.items() if kk[2] == c_ and kk[3] == W - 1]
        wp += [(v, P.phi[k]) for kk, v in IH.items() if kk[2] == c_ and kk[3] == W - 1]
    obj["waste"] = vec(wp)
    obj["subst"] = vec([(j, P.sub_cost[k[1], k[2]]) for k, j in V.items() if P.sub_cost[k[1], k[2]] > 0])
    obj["transport"] = vec([(j, P.unit_cost[k[0], k[1]]) for k, j in X.items()] +
                           [(j, P.fixed_cost[k[0], k[1]]) for k, j in Y.items()] +
                           [(j, P.t_cost[k[0], k[1]]) for k, j in Mv.items()] +
                           [(j, P.t_fixed[k[0], k[1]]) for k, j in Q.items()])
    if TH is not None:
        obj["fairness"] = vec([(TH, 1)])

    M = Model()
    M.P = P; M.n = n; M.lb = np.array(lb); M.ub = np.array(ub); M.integ = np.array(integ)
    M.A = coo_matrix((rv, (ri, rj)), shape=(len(rlo), n)).tocsr()
    M.rlo = np.array(rlo); M.rhi = np.array(rhi); M.obj = obj
    M.vars = dict(X=X, Y=Y, Mv=Mv, Q=Q, V=V, U=U, IB=IB, IH=IH, WB=WB, WH=WH, Z=Z, RV=RV, TH=TH)
    M.stats = dict(vars=n, integer=int(M.integ.sum()), binary=int(sum(1 for i in range(n) if integ[i] and ub[i] == 1)),
                   rows=len(rlo), nnz=int(M.A.nnz), fifo_binaries=n_fifo)
    return M


def _extract_plan(M: Model, x, claimed):
    v = M.vars
    r = lambda j: int(round(x[j]))
    plan = {
        "ship": [(k[4], k[0], k[1], k[2], k[3], r(j)) for k, j in v["X"].items() if r(j) > 0],
        "trans": [(k[4], k[0], k[1], k[2], k[3], r(j)) for k, j in v["Mv"].items() if r(j) > 0],
        "use": [(k[4], k[0], k[1], k[2], k[3], r(j)) for k, j in v["V"].items() if r(j) > 0],
        "unmet": {k: int(round(x[j])) for k, j in v["U"].items() if round(x[j]) > 0},
        "z": [b for b, j in v["Z"].items() if x[j] > 0.5],
        "claimed": claimed}
    return plan


def solve(P: Problem, stages=None, time_limit: float = 30.0, gap: float = 0.0, strengthen: bool = True,
          enforce_fifo: bool = False, verbose: bool = False):
    """Lexicographic solve of one window. Returns (plan, log)."""
    stages = list(stages or STAGES)
    M = build(P, strengthen=strengthen, enforce_fifo=enforce_fifo, with_theta=("fairness" in stages))
    x, claimed, log = solve_model(M, stages, time_limit, gap, integral_ok=not np.any(P.phi), verbose=verbose)
    plan = _extract_plan(M, x, claimed)
    plan["claimed_exact"] = [l["stage"] for l in log["stages"] if l["optimal"]]
    return plan, log


def solve_model(M, stages, time_limit, gap, integral_ok=True, verbose=False):
    """Lexicographic loop on a built Model. Each stage's optimum (incumbent if a limit stops it) is fixed before the next.
    log has per-stage value, status, gap, bound, B&B node count, seconds."""
    extra_rows, extra_hi = [], []
    log, claimed, x = [], {}, None
    t_all = time.time()
    for name in stages:
        c = M.obj[name]
        A = M.A if not extra_rows else vstack([M.A] + extra_rows, format="csr")
        if name not in M.obj or not np.any(M.obj[name]):      # empty stage (e.g. no reserve configured)
            log.append(dict(stage=name, value=0.0, status=0, optimal=True, gap=0.0, bound=0.0, nodes=0, seconds=0.0)); claimed[name] = 0.0
            continue
        rlo = np.concatenate([M.rlo, np.full(len(extra_rows), -np.inf)])
        rhi = np.concatenate([M.rhi, np.array(extra_hi)])
        t0 = time.time()
        res = milp(c, constraints=LinearConstraint(A, rlo, rhi), integrality=M.integ, bounds=Bounds(M.lb, M.ub),
                   options={"time_limit": (time_limit.get(name, time_limit["default"]) if isinstance(time_limit, dict) else time_limit),
                           "mip_rel_gap": (gap.get(name, gap["default"]) if isinstance(gap, dict) else gap), "disp": verbose})
        carried = False
        if res.x is None:
            if x is None:
                raise RuntimeError(f"stage {name}: no solution (status {res.status}: {res.message})")
            # The previous stage's solution satisfies every constraint of this stage (they only add rows it already meets),
            # so it is a valid incumbent. The stage is reported NON-optimal with unknown gap.
            carried = True; res.x = x; res.fun = float(c @ x); res.status = 1
        val = float(res.fun)
        integral = name in ('unmet', 'reserve', 'subst') or (name == 'waste' and integral_ok)
        if integral:                              # integer-valued stage: remove solver noise before fixing it
            val = float(np.round(val))
        claimed[name] = val
        log.append(dict(stage=name, value=val, status=int(res.status), optimal=bool(res.status == 0),
                        gap=(1.0 if carried else float(getattr(res, "mip_gap", 0.0) or 0.0)), carried=carried, bound=float(getattr(res, "mip_dual_bound", val) or val),
                        nodes=int(getattr(res, "mip_node_count", 0) or 0), seconds=time.time() - t0))
        if integral and val == 0.0 and (c >= 0).all():
            M.ub[c > 0] = 0.0                    # a zero optimum of a non-negative objective: fix those variables (smaller later stages)
        else:
            extra_rows.append(csr_matrix(c.reshape(1, -1))); extra_hi.append(val + 1e-3 + 1e-6 * abs(val))   # slack above big-M integrality noise, far below 1 unit
        x = res.x
    return x, claimed, dict(stages=log, stats=M.stats, total_seconds=time.time() - t_all)


def build_scenarios(Ps, strengthen: bool = True, with_theta: bool = False):
    """Two-stage-in-the-window stochastic model (sum over scenarios; equal weights).
    Scenario copies share ALL day-0 decisions (shipments, transfers, usage, route/transfer binaries, reserve sites):
    non-anticipativity. Later days are scenario-specific recourse. Day-0 data must be identical in every scenario."""
    Ms = [build(P, strengthen=strengthen, with_theta=with_theta) for P in Ps]
    from scipy.sparse import block_diag
    offs = np.cumsum([0] + [m.n for m in Ms])
    S = Model()
    S.P = Ps[0]; S.n = int(offs[-1])
    S.lb = np.concatenate([m.lb for m in Ms]); S.ub = np.concatenate([m.ub for m in Ms]); S.integ = np.concatenate([m.integ for m in Ms])
    A = block_diag([m.A for m in Ms], format="lil")
    rlo = [m.rlo for m in Ms]; rhi = [m.rhi for m in Ms]
    rows = []                                              # (j0, js) pairs to equate
    def shared(name, day0_only):
        keys = set()
        for m in Ms: keys |= {k for k in m.vars[name] if (not day0_only) or k[-1] == 0}
        for k in keys:
            present = [i for i, m in enumerate(Ms) if k in m.vars[name]]
            if len(present) < len(Ms):                     # unreachable in some scenario => zero-feasible everywhere
                for i in present: S.ub[offs[i] + Ms[i].vars[name][k]] = 0.0
                continue
            j0 = offs[0] + Ms[0].vars[name][k]
            for i in range(1, len(Ms)): rows.append((j0, offs[i] + Ms[i].vars[name][k]))
    for nm in ("X", "Y", "Mv", "Q", "V"): shared(nm, True)
    for i in range(1, len(Ms)):                            # reserve sites are chosen once
        for b, j in Ms[0].vars["Z"].items(): rows.append((offs[0] + j, offs[i] + Ms[i].vars["Z"][b]))
    from scipy.sparse import lil_matrix, vstack as vs
    N = lil_matrix((len(rows), S.n))
    for r, (a, b) in enumerate(rows): N[r, a] = 1; N[r, b] = -1
    S.A = vs([A.tocsr(), N.tocsr()], format="csr")
    S.rlo = np.concatenate(rlo + [np.zeros(len(rows))]); S.rhi = np.concatenate(rhi + [np.zeros(len(rows))])
    S.obj = {k: np.concatenate([m.obj[k] for m in Ms]) for k in Ms[0].obj}
    S.vars = Ms[0].vars; S.Ms = Ms; S.offs = offs
    S.stats = dict(vars=S.n, integer=int(S.integ.sum()), rows=S.A.shape[0], scenarios=len(Ms), nonanticipativity_rows=len(rows))
    return S


def solve_scenarios(Ps, stages=None, time_limit=30.0, gap=0.0, with_theta=False):
    """Returns (plan of scenario 0 restricted to day 0 — identical in every scenario by construction, log)."""
    stages = list(stages or STAGES)
    S = build_scenarios(Ps, with_theta=("fairness" in stages))
    x, claimed, log = solve_model(S, stages, time_limit, gap, integral_ok=not any(np.any(P.phi) for P in Ps))
    plans = [_extract_plan(m, x[S.offs[i]:S.offs[i + 1]], {}) for i, m in enumerate(S.Ms)]
    return plans, log


def lp_bound(P: Problem, stage: str = "unmet", strengthen: bool = True):
    """LP relaxation value of a stage (integrality dropped). For minimization it is a lower bound."""
    M = build(P, strengthen=strengthen, with_theta=(stage == "fairness"))
    res = milp(M.obj[stage], constraints=LinearConstraint(M.A, M.rlo, M.rhi), integrality=np.zeros(M.n), bounds=Bounds(M.lb, M.ub))
    return float(res.fun), M.stats
