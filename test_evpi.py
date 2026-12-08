"""EVPI audit tests. The stacked stochastic model (non-anticipativity) must be able to produce EVPI > 0 when day-0 hedging matters,
and EVPI = 0 when scenarios are identical. Example: one hospital, units a and b; unit a serves patients {a,c}, unit b serves {b,c}.
Day 0: one patient of group c (either unit works). Day 1: scenario 1 needs a patient of group a, scenario 2 a patient of group b.
Any day-0 choice is regretted in one scenario: RP = 1/2 expected unmet, WS = 0, EVPI = 1/2."""
import copy, unittest
import numpy as np
from problem import Problem
from model import solve, solve_scenarios


def base(d1):
    B, H, G, W, E, C = 1, 1, 3, 2, 0, 3
    openH = np.zeros((H, G, C), int); openH[0, 0, 2] = 1; openH[0, 1, 2] = 1       # one unit of a, one of b (long life)
    D = np.zeros((H, G, W), int); D[0, 2, 0] = 1; D[0, d1, 1] = 1
    return Problem(B=B, H=H, G=G, W=W, E=E, D=D, arr=np.zeros((B, G, W), int), openB=np.zeros((B, G, C), int), openH=openH,
                   compat=np.array([[1, 0, 1], [0, 1, 1], [0, 0, 1]]), unit_cost=np.ones((B, H)), fixed_cost=np.ones((B, H)),
                   K=np.full((B, H), 3), t_cost=np.ones((H, H)), t_fixed=np.ones((H, H)), Kt=np.full((H, H), 3), t_ok=np.zeros((H, H), bool),
                   route_up=np.ones((B, H, W), int), bank_up=np.ones((B, W), int), capB=np.full(B, 10.), capH=np.full(H, 10.),
                   R=np.zeros((B, G), int), K_R=1, k_sup=2, d_min=1, sub_cost=np.zeros((G, G)), phi=np.zeros(0))


def evpi(Ps):
    _, log = solve_scenarios(Ps, stages=["unmet"], time_limit=30, gap=0.0)
    rp = log["stages"][0]["value"] / len(Ps)
    ws = np.mean([solve(P, stages=["unmet"], time_limit=30)[1]["stages"][0]["value"] for P in Ps])
    return rp, ws


class TestEVPI(unittest.TestCase):
    def test_positive_when_hedging_matters(self):
        rp, ws = evpi([base(0), base(1)])
        self.assertEqual(ws, 0.0); self.assertEqual(rp, 0.5); self.assertGreaterEqual(rp, ws)

    def test_zero_when_scenarios_identical(self):
        rp, ws = evpi([base(0), base(0)])
        self.assertEqual((rp, ws), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
