"""Measure model size and solve time on the FULL week before any system is built on top."""
import sys, time
from generator import make_instance
from problem import from_instance
from model import solve, lp_bound, build
from verifier import verify

def run(label, seed, scenario, W=7, E=0, tl=60, gap=0.005, **kw):
    inst = make_instance(seed, scenario)
    P = from_instance(inst, t0=0, W=W, E=E)
    t = time.time()
    plan, log = solve(P, time_limit=tl, gap=gap, **kw)
    rep = verify(P, plan)
    st = log["stats"]
    print(f"\n[{label}] seed={seed} {scenario} W={W} E={E}  vars={st['vars']} int={st['integer']} bin={st['binary']} rows={st['rows']} nnz={st['nnz']}")
    for s in log["stages"]:
        print(f"   {s['stage']:10s} value={s['value']:10.3f} optimal={s['optimal']!s:5} gap={s['gap']:.4f} nodes={s['nodes']:6d} {s['seconds']:6.1f}s")
    print(f"   total {log['total_seconds']:.1f}s | verifier ok={rep.ok} {rep.errors[:2]} | service={rep.info['service_level']:.3f} waste={rep.info['waste_units']:.0f} fifo_viol={rep.fifo_violations}")
    return P, log

if __name__ == "__main__":
    P, log = run("base", 1, "normal")
    lp, st = lp_bound(P, "unmet")
    mip = log["stages"][0]["value"]
    print(f"   LP bound (unmet) = {lp:.3f} vs MIP {mip:.3f}")
    run("base", 2, "supply_disruption")
