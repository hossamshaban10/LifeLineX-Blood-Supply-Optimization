"""EVPI/RP (small SAA instance), LP-relaxation and strengthening diagnostics, and an epsilon-constraint Pareto front.
All on TEST seeds as pure analysis (nothing here tunes a parameter). usage: python diagnostics.py evpi|milp|pareto"""
import sys, json, time, numpy as np, pandas as pd
from scipy.sparse import csr_matrix, vstack
from config import Config, TEST_SEEDS
from generator import make_instance, forecast
from problem import from_instance
from model import build, solve, solve_model, build_scenarios, solve_scenarios, lp_bound, STAGES
from sim import World, _scenario_view

STRESS = Config(tightness=0.9, bank_stock_days=1.0)


def evpi():
    """2 banks x 3 hospitals, 3-day window, S sampled scenarios (SAA). First-stage = day-0 decisions (shared).
    RP = stochastic optimum (expected unmet); WS = mean of scenario-wise optima; EVPI = RP - WS >= 0 (in-sample SAA estimate)."""
    rows = []
    for scn in ("surge", "supply_disruption"):
        for sd in TEST_SEEDS[:6]:
            inst = make_instance(sd, scn, STRESS)
            w = World(inst); w.start_day(0)
            lam_d, lam_s = forecast(inst)
            S, Wd = 8, 3
            views = _scenario_view(inst, 0, Wd, S, 0, lam_d, lam_s)
            Ps = []
            for v in views:
                P = from_instance(v, t0=0, W=Wd, E=0, state=(w.bank, w.hosp), bank_idx=[0, 1], hosp_idx=[0, 1, 2]); P.arr[:, :, 0] = 0; Ps.append(P)
            t0 = time.time()
            _, log = solve_scenarios(Ps, stages=["unmet"], time_limit=120, gap=0.0)
            rp = log["stages"][0]["value"] / S; opt_rp = log["stages"][0]["optimal"]
            ws = np.mean([solve(P, stages=["unmet"], time_limit=60)[1]["stages"][0]["value"] for P in Ps])
            rows.append(dict(scenario=scn, seed=sd, RP=rp, WS=ws, EVPI=rp - ws, rp_optimal=opt_rp, seconds=time.time() - t0))
            print(rows[-1], flush=True)
    d = pd.DataFrame(rows); d.to_csv("results/evpi.csv", index=False); print(d.groupby("scenario")[["RP", "WS", "EVPI"]].mean())


def milp():
    """Integrality gap and formulation strengthening on full-week instances (unmet stage and transport stage)."""
    rows = []
    for scn in ("surge", "supply_disruption"):
        for sd in TEST_SEEDS[:4]:
            P = from_instance(make_instance(sd, scn, STRESS))
            for strengthen in (True, False):
                row = dict(scenario=scn, seed=sd, strengthen=strengthen)
                for stage in ("unmet",):
                    t0 = time.time(); lp = lp_bound(P, stage=stage, strengthen=strengthen); row[f"lp_{stage}"] = lp; row["lp_seconds"] = time.time() - t0
                    t0 = time.time(); _, log = solve(P, stages=[stage], time_limit=60, strengthen=strengthen)
                    l = log["stages"][0]; row.update(mip_unmet=l["value"], mip_optimal=l["optimal"], mip_gap=l["gap"], nodes=l["nodes"], mip_seconds=l["seconds"], vars=log["stats"]["vars"], rows=log["stats"]["rows"], binaries=log["stats"]["binary"])
                rows.append(row); print(row, flush=True)
    pd.DataFrame(rows).to_csv("results/milp_diagnostics.csv", index=False)


def pareto():
    """Epsilon-constraint: minimise transport cost subject to unmet <= u* + k (clairvoyant week, one instance per scenario)."""
    rows = []
    for scn in ("surge", "supply_disruption"):
        for sd in TEST_SEEDS[:2]:
            P = from_instance(make_instance(sd, scn, STRESS))
            M = build(P)
            x, cl, log = solve_model(M, ["unmet"], 60, 0.0)
            ustar = cl["unmet"]
            for k in (0, 5, 10, 20, 40):
                M2 = build(P)
                row_ = csr_matrix(M2.obj["unmet"].reshape(1, -1))
                M2.A = vstack([M2.A, row_], format="csr"); M2.rlo = np.append(M2.rlo, -np.inf); M2.rhi = np.append(M2.rhi, ustar + k + 1e-3)
                x, cl, lg = solve_model(M2, ["transport"], 40, 0.02)
                un = float(M2.obj["unmet"] @ x); tr = float(M2.obj["transport"] @ x); wa = float(M2.obj["waste"] @ x)
                rows.append(dict(scenario=scn, seed=sd, extra_unmet_allowed=k, unmet=un, transport=tr, waste=wa, gap=lg["stages"][0]["gap"]))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("results/pareto.csv", index=False)




def evpi_audit():
    """Audit of EVPI = 0: same SAA code, original stress configuration (re-check) and a much scarcer one (tight 0.7, stock 0.5 day),
    plus a check of whether the scenario-wise optima agree on day-0 usage. New file results/evpi_audit.csv; results/evpi.csv is untouched."""
    cfgs = {"stress": STRESS, "scarce": Config(tightness=0.7, bank_stock_days=0.5, hosp_stock_days=0.5)}
    rows = []
    for cname, cfg in cfgs.items():
        for scn in ("surge", "supply_disruption"):
            for sd in TEST_SEEDS[:6]:
                inst = make_instance(sd, scn, cfg); w = World(inst); w.start_day(0)
                lam_d, lam_s = forecast(inst); S, Wd = 8, 3
                Ps = []
                for v in _scenario_view(inst, 0, Wd, S, 0, lam_d, lam_s):
                    P = from_instance(v, t0=0, W=Wd, E=0, state=(w.bank, w.hosp), bank_idx=[0, 1], hosp_idx=[0, 1, 2]); P.arr[:, :, 0] = 0; Ps.append(P)
                _, log = solve_scenarios(Ps, stages=["unmet"], time_limit=120, gap=0.0)
                rp = log["stages"][0]["value"] / S
                sols = [solve(P, stages=["unmet"], time_limit=60)[0] for P in Ps]
                ws = np.mean([sum(p["unmet"].values()) for p in sols])
                day0 = [tuple(sorted((r[1], r[2], r[3]) for r in p["use"] if r[0] == 0)) for p in sols]   # (hosp, unit group, patient group) usage, aggregated over classes
                from collections import Counter
                agg = [tuple(sorted(Counter({(h, g, d): 0 for h, g, d in []}).items())) for _ in sols]
                usage = []
                for p in sols:
                    c = Counter()
                    for r in p["use"]:
                        if r[0] == 0: c[(r[1], r[2], r[3])] += r[5]
                    usage.append(tuple(sorted(c.items())))
                rows.append(dict(config=cname, scenario=scn, seed=sd, RP=rp, WS=ws, EVPI=rp - ws, rp_optimal=log["stages"][0]["optimal"],
                                 distinct_day0_usage_among_scenario_optima=len(set(usage)), mean_unmet=ws))
                print(rows[-1], flush=True)
    d = pd.DataFrame(rows); d.to_csv("results/evpi_audit.csv", index=False)
    print(d.groupby(["config", "scenario"])[["RP", "WS", "EVPI", "distinct_day0_usage_among_scenario_optima"]].mean())


if __name__ == "__main__":
    {"evpi": evpi, "milp": milp, "pareto": pareto, "evpi_audit": evpi_audit}[sys.argv[1]]()
