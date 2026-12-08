"""Job lists for the ablation and sensitivity suites (same TEST seeds, first 12, stress regime)."""
from config import TEST_SEEDS, SCENARIOS
SEEDS = TEST_SEEDS[:12]

def jobs(suite):
    J = []
    if suite == "ablation":
        for scn in SCENARIOS:
            for sd in SEEDS:
                for v in ("full", "no_fairness", "no_reserve", "no_expiry", "no_transfers"):
                    if v != "full": J.append(("ablation", "C", v, "stress", scn, sd, None))
                J.append(("ablation", "D", "no_future_scenarios", "stress", scn, sd, None))
    elif suite == "sensitivity":
        V = {"demand_080": dict(daily_demand_total=96.0), "demand_120": dict(daily_demand_total=144.0),
             "supply_tight_080": dict(tightness=0.8), "supply_tight_100": dict(tightness=1.0),
             "transport_cost_x3": dict(unit_cost_per_km=0.15, fixed_cost_base=6.0, fixed_cost_per_km=0.6),
             "bank_cap_600": dict(bank_cap=600), "reserve_x2": dict(reserve_target=1.0), "reserve_0": dict(reserve_target=0.0)}
        for name, over in V.items():
            for scn in SCENARIOS:
                for sd in SEEDS:
                    for sy in "BC": J.append(("sensitivity", sy, name, "stress", scn, sd, over))
    elif suite == "de_ext":      # D and E on the remaining 88 test seeds, exactly the same configuration as the first 12 (see run_experiments.py)
        for sd in TEST_SEEDS[12:100]:
            for scn in SCENARIOS:
                for sy in "DE": J.append(("de_ext", sy, "full", "stress", scn, sd, None))
    return J
