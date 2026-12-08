"""Print the instance summary that goes into the report: sources table, shares, daily flows, group mismatch."""
import numpy as np
from config import Config, GROUPS, SOURCES, SCENARIOS, group_shares
from generator import make_instance, validate

if __name__ == "__main__":
    print("== Sources and status")
    for name, status, src in SOURCES:
        print(f"{name:20s} {status:14s} {src}")
    print("\n== Blood group shares used")
    print("  ".join(f"{g}:{100*s:.1f}%" for g, s in zip(GROUPS, group_shares())))

    seeds = range(1000, 1100)
    print("\n== 100 seeds, mean per day over the horizon")
    print(f"{'scenario':26s}{'demand/day':>11s}{'supply/day':>11s}{'supply/demand':>14s}{'Rh- short groups':>18s}")
    for sc in SCENARIOS:
        d, s, mis = [], [], []
        for sd in seeds:
            inst = make_instance(sd, sc)
            assert not validate(inst), validate(inst)
            dd = inst.demand.sum(axis=(0, 2)); ss = inst.supply.sum(axis=(0, 2))
            d.append(inst.demand.sum() / inst.cfg.T); s.append(inst.supply.sum() / inst.cfg.T)
            # groups where 7-day supply+stock is below 7-day demand
            avail = ss + inst.init_bank.sum(axis=(0, 2)) + inst.init_hosp.sum(axis=(0, 2))
            mis.append(int((avail < dd).sum()))
        print(f"{sc:26s}{np.mean(d):11.1f}{np.mean(s):11.1f}{np.mean(s)/np.mean(d):14.2f}{np.mean(mis):18.2f}")
    print("\nNotes:", make_instance(1, "surge").notes, make_instance(1, "supply_disruption").notes,
          make_instance(1, "multi_hospital_emergency").notes)
