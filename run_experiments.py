"""Main experiment runner. Same TEST seeds, same instances for every system (common random numbers).
Resumable: appends one CSV row per (suite, system, regime, scenario, seed) and skips rows already present.
usage: python run_experiments.py main|ablation|sensitivity [--workers 2]
"""
import sys, csv, os, time, json, traceback
from multiprocessing import Pool
from config import Config, TEST_SEEDS, SCENARIOS
from generator import make_instance

REGIMES = {"base": dict(), "stress": dict(tightness=0.9, bank_stock_days=1.0)}   # base = pre-registered; stress = pre-declared sensitivity cell
ST = ("unmet", "fairness", "reserve", "waste", "subst", "transport")
TL_C, GP_C = {"default": 20, "transport": 10}, {"default": 0.0, "transport": 0.01}
TL_D, GP_D = {"default": 10, "transport": 4}, {"default": 0.0, "transport": 0.05}
TL_E, GP_E = {"default": 60, "transport": 30}, {"default": 0.0, "transport": 0.02}
D_KW = dict(S=3, Wd=2, tl=TL_D, gap=GP_D, stages=ST)
KEYS = ["suite", "system", "variant", "regime", "scenario", "seed", "service_level", "unmet", "demand", "waste", "transport", "subst",
        "theta", "jain", "reserve_gap", "atrisk_end", "runtime", "max_gap", "non_optimal", "n_stages", "n_opt", "n_tl", "n_carried", "status", "stage_log", "error"]


def make_cfg(regime, over=None):
    kw = dict(REGIMES[regime]); kw.update(over or {})
    return Config(**kw)


def run_one(job):
    import sim, io, contextlib
    suite, system, variant, regime, scn, seed, over = job
    cfg = make_cfg(regime, over)
    inst = make_instance(seed, scn, cfg)
    row = dict(suite=suite, system=system, variant=variant, regime=regime, scenario=scn, seed=seed, error="")
    try:
        if system == "A": m, _ = sim.run_A(inst)
        elif system == "B": m, _ = sim.run_B(inst)
        elif system == "C": m, _ = sim.run_C(inst, tl=TL_C, gap=GP_C, stages=sim_stages(variant), no_transfers=(variant == "no_transfers"))
        elif system == "D": m, _ = sim.run_D(inst, **dict(D_KW, stages=sim_stages(variant), **d_extra(variant)))
        elif system == "E": m, _ = sim.run_E(inst, tl=TL_E, gap=GP_E, stages=sim_stages(variant))
        else: raise ValueError(system)
        row.update({k: m.get(k, "") for k in KEYS if k in m})
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        row["status"] = "Infeasible" if "infeasible" in str(e).lower() or "status 2" in str(e) else "Failed"
    return row


def sim_stages(variant):
    s = list(ST)
    if variant == "no_fairness": s.remove("fairness")
    if variant == "no_reserve": s.remove("reserve")
    if variant == "no_expiry": s.remove("waste")
    return tuple(s)


def d_extra(variant):
    return dict(S=1, mean_scenario=True) if variant == "no_future_scenarios" else {}


def jobs_main(nA=100, nD=12):
    J = []
    for regime in ("stress", "base"):
        for scn in SCENARIOS:
            for sd in TEST_SEEDS[:nA]:
                for sy in "ABC": J.append(("main", sy, "full", regime, scn, sd, None))
    for sd in TEST_SEEDS[:nD]:                              # D and E on the stress regime, seed-major so a partial run stays balanced
        for scn in SCENARIOS:
            for sy in "DE": J.append(("main", sy, "full", "stress", scn, sd, None))
    return J


def read_done(path):
    if not os.path.exists(path): return set()
    with open(path) as f:
        return {(r["suite"], r["system"], r["variant"], r["regime"], r["scenario"], int(r["seed"])) for r in csv.DictReader(f) if not r["error"]}


def main():
    suite = sys.argv[1]; workers = 2
    out = f"results/{suite}.csv"
    J = {"main": jobs_main}[suite]() if suite == "main" else __import__("run_extra").jobs(suite)
    done = read_done(out)
    J = [j for j in J if (j[0], j[1], j[2], j[3], j[4], j[5]) not in done]
    print(f"{len(J)} jobs to run", flush=True)
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f, Pool(workers) as pool:
        w = csv.DictWriter(f, fieldnames=KEYS, extrasaction="ignore")
        if new: w.writeheader()
        t0 = time.time()
        for i, row in enumerate(pool.imap_unordered(run_one, J, chunksize=1)):
            w.writerow(row); f.flush()
            if i % 20 == 0: print(f"{i+1}/{len(J)} {time.time()-t0:.0f}s {row['system']} {row['scenario']} {row['seed']} {row['error']}", flush=True)


if __name__ == "__main__":
    main()
