import unittest
import numpy as np
from config import group_shares, compat_matrix, GROUPS
from generator import make_instance, validate


class GeneratorTests(unittest.TestCase):
    def test_shares_sum_to_one_and_match_source(self):
        s = group_shares()
        self.assertAlmostEqual(s.sum(), 1.0, places=9)
        self.assertAlmostEqual(s[GROUPS.index("A+")], 0.394 * 0.856, places=3)

    def test_compatibility_rules(self):
        C = compat_matrix()
        self.assertEqual(C[GROUPS.index("O-")].sum(), 8)       # universal donor
        self.assertEqual(C[GROUPS.index("AB+")].sum(), 1)
        self.assertEqual(C[:, GROUPS.index("AB+")].sum(), 8)   # universal recipient
        self.assertEqual(C[:, GROUPS.index("O-")].sum(), 1)    # O- patient only gets O-

    def test_reproducible(self):
        a, b = make_instance(7, "surge"), make_instance(7, "surge")
        self.assertTrue((a.demand == b.demand).all() and (a.supply == b.supply).all())

    def test_common_random_numbers_across_scenarios(self):
        base, surge = make_instance(11, "normal"), make_instance(11, "surge")
        # untouched hospitals and days are identical, surged cells are never lower
        self.assertTrue((surge.demand >= base.demand).all())
        self.assertTrue((surge.demand[2:, :, :] == base.demand[2:, :, :]).all())
        self.assertTrue((surge.demand[:, :, :2] == base.demand[:, :, :2]).all())
        self.assertTrue((surge.supply == base.supply).all())
        self.assertTrue((surge.init_bank == base.init_bank).all())

    def test_disruption_closes_bank_and_never_adds_supply(self):
        base, dis = make_instance(5, "normal"), make_instance(5, "supply_disruption")
        self.assertTrue((dis.supply <= base.supply).all())
        self.assertEqual(dis.route_up[0, :, 2].sum(), 0)
        self.assertEqual(dis.supply[0, :, 2].sum(), 0)
        self.assertTrue((dis.demand == base.demand).all())

    def test_all_instances_valid(self):
        from config import SCENARIOS
        for sc in SCENARIOS:
            for sd in range(20):
                self.assertEqual(validate(make_instance(sd, sc)), [])


if __name__ == "__main__":
    unittest.main()
