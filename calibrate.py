"""Calibration grid on DEVELOPMENT seeds. Metric: LP-relaxation lower bound on total unmet demand over the week
(perfect information, integrality dropped), as a share of demand. It is a lower bound on the shortage any policy can reach."""
import csv, itertools, sys
from multiprocessing import Pool
from config import Config, SCENARIOS
from generator import make_instance
from problem import from_instance
from model import lp_bound

SEEDS = tuple(range(100, 108))
TIGHT = (1.05, 1.0, 0.95, 0.9, 0.85, 0.8)
BANKD = (3.0, 2.0, 1.0)
HOSPD = (1.0,)

def cell(args):
    t, bd, hd, sc, seed = args
    cfg = Config(tightness=t, bank_stock_days=bd, hosp_stock_days=hd)
    inst = make_instance(seed, sc, cfg)
    P = from_instance(inst, t0=0)
    v, _ = lp_bound(P, "unmet")
    return dict(tightness=t, bank_days=bd, hosp_days=hd, scenario=sc, seed=seed, demand=int(P.D.sum()), lp_unmet=v)

if __name__ == "__main__":
    jobs = list(itertools.product(TIGHT, BANKD, HOSPD, SCENARIOS, SEEDS))
    with Pool(2) as p:
        rows = p.map(cell, jobs, chunksize=4)
    with open("calibration/grid_dev.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import collections
    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r["tightness"], r["bank_days"], r["scenario"])].append(r["lp_unmet"] / r["demand"])
    print("LP lower bound on unmet share (mean over 8 dev seeds), hospital stock 1 day")
    print(f"{'tight':>6}{'bank_d':>7}" + "".join(f"{s[:12]:>14}" for s in SCENARIOS))
    for t in TIGHT:
        for bd in BANKD:
            print(f"{t:6.2f}{bd:7.1f}" + "".join(f"{100*sum(agg[(t,bd,s)])/len(agg[(t,bd,s)]):13.1f}%" for s in SCENARIOS))
