"""Tests for the core MILP and the independent verifier.

1. Tiny instance: brute-force enumeration of every integer plan, filtered by the VERIFIER (not by the model),
   must give the same lexicographic optimum as the MILP.
2. The verifier must reject deliberately broken plans (mutation tests).
3. Small stressed instances: MILP plan verifies, claims match, LP <= MIP, strengthening and FIFO flags are consistent.
"""
import copy
import itertools
import unittest
import numpy as np

from config import Config
from generator import make_instance
from problem import Problem, from_instance
from model import solve, lp_bound
from verifier import verify

STAGES5 = ["unmet", "reserve", "waste", "subst", "transport"]


def tiny_problem() -> Problem:
    """2 banks, 2 hospitals, 2 groups (g0 = universal donor like O-, g1 = like A+), one day.
    classes: 0 = expires today, 1 = INF."""
    B = H = G = 2; W = 1; E = 0; C = 2
    openB = np.zeros((B, G, C), int)
    openB[0, 0, 1] = 2          # bank0: 2 units of g0, long life
    openB[1, 1, 0] = 1          # bank1: 1 unit of g1 that expires today
    openB[1, 1, 1] = 1          # bank1: 1 unit of g1, long life
    openH = np.zeros((H, G, C), int)
    openH[0, 1, 1] = 1          # hospital0 holds 1 unit of g1
    D = np.zeros((H, G, W), int)
    D[0, 0, 0] = 1; D[0, 1, 0] = 2; D[1, 0, 0] = 1; D[1, 1, 0] = 2
    R = np.zeros((B, G), int); R[:, 0] = 1
    return Problem(B=B, H=H, G=G, W=W, E=E, D=D, arr=np.zeros((B, G, W), int), openB=openB, openH=openH,
                   compat=np.array([[1, 1], [0, 1]]), unit_cost=np.array([[1., 2.], [2., 1.]]),
                   fixed_cost=np.array([[3., 4.], [4., 3.]]), K=np.full((B, H), 3), t_cost=np.ones((H, H)),
                   t_fixed=np.ones((H, H)), Kt=np.full((H, H), 3), t_ok=~np.eye(H, dtype=bool),
                   route_up=np.ones((B, H, W), int), bank_up=np.ones((B, W), int), capB=np.full(B, 10.), capH=np.full(H, 10.),
                   R=R, K_R=1, k_sup=2, d_min=1, sub_cost=np.array([[0., 1.], [0., 0.]]), phi=np.zeros(0))


def enumerate_best(P: Problem):
    """Brute force over every integer plan; feasibility and values come from the verifier only."""
    cells_B = [(b, g, c, int(P.openB[b, g, c])) for b in range(P.B) for g in range(P.G) for c in range(P.C) if P.openB[b, g, c] > 0]
    def splits(q):
        return [(a0, a1) for a0 in range(q + 1) for a1 in range(q + 1 - a0)]
    best, n_ok, n_all = None, 0, 0
    for ship_choice in itertools.product(*[splits(q) for *_, q in cells_B]):
        ship = []
        for (b, g, c, q), (a0, a1) in zip(cells_B, ship_choice):
            if a0: ship.append((0, b, 0, g, c, a0))
            if a1: ship.append((0, b, 1, g, c, a1))
        for t in (0, 1):                                   # hospital0 sends its g1 unit to hospital1 or not
            trans = [(0, 0, 1, 1, 1, 1)] if t else []
            stock = {h: {} for h in range(P.H)}
            for h in range(P.H):
                for g in range(P.G):
                    for c in range(P.C):
                        if P.openH[h, g, c]: stock[h][(g, c)] = int(P.openH[h, g, c])
            for (_, b, h, g, c, q) in ship: stock[h][(g, c)] = stock[h].get((g, c), 0) + q
            for (_, h, h2, g, c, q) in trans:
                stock[h][(g, c)] -= q; stock[h2][(g, c)] = stock[h2].get((g, c), 0) + q
            if any(v < 0 for h in stock for v in stock[h].values()):
                continue
            per_h = []
            for h in range(P.H):
                cells = [(g, c, d) for (g, c), n in stock[h].items() if n > 0 for d in range(P.G) if P.compat[g, d] and P.D[h, d, 0] > 0]
                opts = []
                for qs in itertools.product(*[range(min(stock[h][(g, c)], P.D[h, d, 0]) + 1) for (g, c, d) in cells]):
                    okc = True
                    for (g, c), n in stock[h].items():
                        if sum(q for (gg, cc, d), q in zip(cells, qs) if (gg, cc) == (g, c)) > n: okc = False
                    for d in range(P.G):
                        if sum(q for (gg, cc, dd), q in zip(cells, qs) if dd == d) > P.D[h, d, 0]: okc = False
                    if okc: opts.append([(0, h, g, d, c, q) for (g, c, d), q in zip(cells, qs) if q > 0])
                per_h.append(opts)
            for use0, use1 in itertools.product(*per_h):
                use = use0 + use1
                served = {}
                for (_, h, g, d, c, q) in use: served[(h, d)] = served.get((h, d), 0) + q
                unmet = {(h, d, 0): int(P.D[h, d, 0] - served.get((h, d), 0)) for h in range(P.H) for d in range(P.G)
                         if P.D[h, d, 0] - served.get((h, d), 0) > 0}
                for z in range(P.B):
                    n_all += 1
                    plan = dict(ship=ship, trans=trans, use=use, unmet=unmet, z=[z], claimed={})
                    rep = verify(P, plan, check_claims=False)
                    if not rep.ok: continue
                    n_ok += 1
                    key = tuple(round(rep.values[k], 6) for k in STAGES5)
                    if best is None or key < best: best = key
    return best, n_ok, n_all


class TinyEnumeration(unittest.TestCase):
    def test_milp_equals_brute_force(self):
        P = tiny_problem()
        best, n_ok, n_all = enumerate_best(P)
        plan, log = solve(P, time_limit=20)
        key = tuple(round(plan["claimed"][k], 6) for k in STAGES5)
        rep = verify(P, plan)
        self.assertTrue(rep.ok, rep.errors)
        self.assertEqual(key, best, f"MILP {key} vs enumeration {best} ({n_ok} feasible of {n_all})")
        self.assertGreater(n_ok, 100)
        print(f"\n  tiny: {n_all} candidate plans, {n_ok} verified feasible; optimum {best}")


class VerifierRejectsBrokenPlans(unittest.TestCase):
    def setUp(self):
        self.P = tiny_problem()
        self.plan, _ = solve(self.P, time_limit=20)
        self.assertTrue(verify(self.P, self.plan).ok)

    def mutated(self, f):
        p = copy.deepcopy(self.plan); P = copy.deepcopy(self.P)
        f(p, P)
        return verify(P, p)

    def test_overdraw_stock(self):
        r = self.mutated(lambda p, P: p["ship"].append((0, 0, 0, 0, 1, 50)))
        self.assertFalse(r.ok)

    def test_incompatible_usage(self):
        r = self.mutated(lambda p, P: p["use"].append((0, 0, 1, 0, 1, 1)))      # g1 unit for patient group 0
        self.assertTrue(any("incompatible" in e for e in r.errors))

    def test_double_use_of_received_unit(self):
        def f(p, P):
            p["ship"] = [(0, 1, 1, 1, 1, 1)]                  # bank1 -> hospital1: 1 unit
            p["trans"] = [(0, 1, 0, 1, 1, 1)]                 # hospital1 re-transfers it the same day
            p["use"] = []; p["unmet"] = {}
        r = self.mutated(f)
        self.assertTrue(any("opening stock" in e for e in r.errors), r.errors)

    def test_closed_bank(self):
        def f(p, P):
            P.bank_up[:, 0] = 0
        r = self.mutated(f)
        if self.plan["ship"]:
            self.assertTrue(any("down" in e for e in r.errors))

    def test_expired_class_on_later_day(self):
        P = copy.deepcopy(self.P)
        P2 = copy.deepcopy(self.P)
        p = dict(ship=[], trans=[], use=[(1, 0, 1, 1, 0, 1)], unmet={}, z=[0], claimed={})
        # a 2-day variant: class 0 expires at the end of day 0, so using it on day 1 must fail
        P2.W = 2; P2.D = np.zeros((2, 2, 2), int); P2.arr = np.zeros((2, 2, 2), int); P2.openH = np.zeros((2, 2, 3), int)
        P2.openB = np.zeros((2, 2, 3), int); P2.openH[0, 1, 0] = 1; P2.route_up = np.ones((2, 2, 2), int); P2.bank_up = np.ones((2, 2), int)
        P2.D[0, 1, 1] = 1
        r = verify(P2, p, check_claims=False)
        self.assertTrue(any("expired" in e for e in r.errors), r.errors)

    def test_false_claim(self):
        def f(p, P):
            p["claimed"]["unmet"] += 1
        r = self.mutated(f)
        self.assertTrue(any("claimed unmet" in e for e in r.errors))

    def test_route_capacity(self):
        def f(p, P):
            P.K[:] = 0
        r = self.mutated(f)
        if self.plan["ship"]:
            self.assertTrue(any("capacity" in e for e in r.errors))

    def test_fifo_audit_counts_non_fifo(self):
        P = self.P
        # bank1 holds an older (class 0) and a younger (class 1) g1 unit; ship only the younger one
        plan = dict(ship=[(0, 1, 1, 1, 1, 1)], trans=[], use=[(0, 1, 1, 1, 1, 1)], unmet={(0, 0, 0): 1, (0, 1, 0): 2, (1, 0, 0): 1, (1, 1, 0): 1}, z=[0], claimed={})
        r = verify(P, plan, check_claims=False)
        self.assertGreater(r.fifo_violations, 0)


def stressed(seed, scenario="supply_disruption", W=3):
    cfg = Config(tightness=0.45, bank_stock_days=0.6, hosp_stock_days=0.3)
    inst = make_instance(seed, scenario, cfg)
    return from_instance(inst, t0=0, W=W, E=0, bank_idx=[0, 1], hosp_idx=[0, 1, 2, 3])


class SmallInstances(unittest.TestCase):
    def test_plan_verifies_and_claims_match(self):
        stressed_seen = []
        for seed in (1, 2, 3):
            P = stressed(seed)
            plan, log = solve(P, time_limit=30)
            rep = verify(P, plan)
            self.assertTrue(rep.ok, (seed, rep.errors))
            stressed_seen.append(rep.values["unmet"] > 0)
            self.assertTrue(all(s["optimal"] for s in log["stages"]), log["stages"])
        self.assertTrue(any(stressed_seen), "at least one test instance must have shortage")

    def test_lp_is_lower_bound(self):
        for seed in (1, 2):
            P = stressed(seed)
            plan, _ = solve(P, stages=["unmet"], time_limit=30)
            lp, _ = lp_bound(P, "unmet")
            self.assertLessEqual(lp, plan["claimed"]["unmet"] + 1e-6)

    def test_strengthening_keeps_optimum(self):
        P = stressed(2)
        a, _ = solve(P, stages=["unmet", "transport"], strengthen=True, time_limit=30)
        b, _ = solve(P, stages=["unmet", "transport"], strengthen=False, time_limit=30)
        self.assertAlmostEqual(a["claimed"]["unmet"], b["claimed"]["unmet"], places=6)
        self.assertAlmostEqual(a["claimed"]["transport"], b["claimed"]["transport"], places=3)

    def test_fifo_flag_removes_violations(self):
        P = stressed(2, scenario="normal")
        base, _ = solve(P, time_limit=30)
        fifo, _ = solve(P, time_limit=60, enforce_fifo=True)
        r0, r1 = verify(P, base), verify(P, fifo)
        self.assertTrue(r1.ok, r1.errors)
        self.assertEqual(r1.fifo_violations, 0)
        self.assertAlmostEqual(r0.values["unmet"], r1.values["unmet"], places=6)
        print(f"\n  FIFO flag: violations {r0.fifo_violations} -> {r1.fifo_violations}; "
              f"waste {r0.values['waste']:.0f} -> {r1.values['waste']:.0f}")

    def test_fairness_stage(self):
        P = stressed(3)
        plan, _ = solve(P, stages=["unmet", "fairness", "transport"], time_limit=30)
        rep = verify(P, plan)
        self.assertTrue(rep.ok, rep.errors)
        self.assertAlmostEqual(plan["claimed"]["fairness"], rep.values["fairness"], places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
