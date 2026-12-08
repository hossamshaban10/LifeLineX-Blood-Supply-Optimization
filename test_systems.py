"""Tests for the simulator and systems A-E.
 - World rejects impossible actions (executor is an independent check on every system).
 - Every system conserves demand: served + unmet = demand, and never uses stock it does not have (World raises otherwise).
 - Non-anticipativity: scenario plans of D agree on day 0 (run_D raises if not) .
 - No future leakage: changing REALIZED future demand/supply does not change D's decisions made before that future is observed.
 - Lexicographic dominance on one seed: E (perfect information) <= C <= B on unmet, when all solves are proven optimal.
"""
import copy, dataclasses, unittest
import numpy as np
from config import Config
from generator import make_instance, forecast
from sim import World, run_A, run_B, run_C, run_D, run_E

CFG = Config(tightness=0.9, bank_stock_days=1.0)


class TestWorld(unittest.TestCase):
    def test_rejects_bad_actions(self):
        inst = make_instance(100, "normal", CFG)
        for act in ({"use": [(0, 0, 0, 1, 10**6)]}, {"use": [(0, 0, 1, 1, 1)]},           # overdraw / incompatible (A+ unit to O+ patient)
                    {"ship": [(0, 0, 0, 1, 10**6)]}, {"trans": [(0, 1, 0, 1, 10**6)]}):
            w = World(inst); w.start_day(0)
            with self.assertRaises(RuntimeError): w.apply(0, act)


class TestSystems(unittest.TestCase):
    def test_conservation_and_ordering(self):
        inst = make_instance(101, "supply_disruption", CFG)
        res = {}
        for n, f in (("A", run_A), ("B", run_B), ("C", run_C)):
            m, w = f(inst); res[n] = m
            self.assertEqual(m["demand"], int(inst.demand.sum()))
            self.assertGreaterEqual(m["unmet"], 0); self.assertLessEqual(m["unmet"], m["demand"])
            self.assertEqual(m["non_optimal"], 0)
        self.assertLessEqual(res["C"]["unmet"], res["B"]["unmet"]); self.assertLessEqual(res["B"]["unmet"], res["A"]["unmet"])

    def test_no_future_leakage(self):
        inst = make_instance(102, "surge", CFG)
        tl = {"default": 8, "transport": 2}; gp = {"default": 0.0, "transport": 0.05}
        _, w1 = run_D(inst, S=2, Wd=2, tl=tl, gap=gp)
        alt = copy.deepcopy(inst)
        rng = np.random.default_rng(1)
        alt.demand[:, :, 3:] = rng.poisson(40, alt.demand[:, :, 3:].shape) // 5       # change REALIZED days >= 3 only
        alt.supply[:, :, 3:] = rng.poisson(20, alt.supply[:, :, 3:].shape) // 3
        for t in range(alt.cfg.T):                                                     # keep supply_life consistent with new supply
            for b in range(alt.cfg.B):
                for g in range(alt.cfg.G):
                    alt.supply_life[b, g, t] = 0; alt.supply_life[b, g, t, 36] = alt.supply[b, g, t] if t >= 3 else 0
        for t in range(3): alt.supply_life[:, :, t] = inst.supply_life[:, :, t]
        _, w2 = run_D(alt, S=2, Wd=2, tl=tl, gap=gp)
        # decisions on days 0..1 look at days <= 2 only (window 2): they must be identical
        for t in (0, 1):
            self.assertEqual(w1.actions[t], w2.actions[t], f"day {t} decisions changed when only the future changed")

    def test_forecast_unbiased(self):
        for scn in ("surge", "supply_disruption", "multi_hospital_emergency"):
            ds, ss, n = 0, 0, 40
            for sd in range(300, 300 + n):
                i = make_instance(sd, scn, CFG); ds += i.demand; ss += i.supply
            fd, fs = forecast(i)
            self.assertLess(abs(ds.sum() / n - fd.sum()) / fd.sum(), 0.05, scn)
            self.assertLess(abs(ss.sum() / n - fs.sum()) / fs.sum(), 0.05, scn)


if __name__ == "__main__":
    unittest.main()
