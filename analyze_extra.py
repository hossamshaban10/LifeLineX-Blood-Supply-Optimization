import numpy as np, pandas as pd
from scipy import stats
SC = ["normal", "surge", "supply_disruption", "multi_hospital_emergency"]
def ci(diff):
    n = len(diff)
    if n < 2: return np.nan, np.nan, np.nan
    m = diff.mean(); h = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n); return m, m - h, m + h

def load(n):
    d = pd.read_csv(f"results/{n}.csv"); return d[d.error.isna() | (d.error == "")]

out = []
# ---------------- sensitivity (B vs C, stress regime, first 12 seeds; baseline = main suite, same seeds)
s = load("sensitivity"); m = load("main"); seeds = sorted(s.seed.unique())
base = m[(m.regime == "stress") & (m.variant == "full") & (m.system.isin(["B", "C"])) & (m.seed.isin(seeds))].copy(); base["variant"] = "stress_default"
a = pd.concat([base, s]); rows = []
for v in a.variant.unique():
    for scn in SC:
        x = a[(a.variant == v) & (a.scenario == scn)]
        B = x[x.system == "B"].set_index("seed"); C = x[x.system == "C"].set_index("seed"); idx = B.index.intersection(C.index)
        mu, lo, hi = ci((C.unmet[idx] - B.unmet[idx]).values)
        rows.append(dict(variant=v, scenario=scn, n=len(idx), unmet_B=B.unmet[idx].mean(), unmet_C=C.unmet[idx].mean(), C_minus_B=mu, ci_lo=lo, ci_hi=hi,
                         transport_B=B.transport[idx].mean(), transport_C=C.transport[idx].mean(), waste_B=B.waste[idx].mean(), waste_C=C.waste[idx].mean()))
t = pd.DataFrame(rows).round(2); t.to_csv("results/sensitivity_summary.csv", index=False)
out += ["# Sensitivity (stress regime, 12 seeds; C minus B in unmet units, negative = C better)\n", t.to_markdown(index=False)]
# ---------------- ablation (C variants vs full C; D no-future vs D full)
ab = load("ablation"); seeds = sorted(ab.seed.unique())
full = m[(m.regime == "stress") & (m.variant == "full") & (m.seed.isin(seeds))]
rows = []
for scn in SC:
    for var in sorted(ab[ab.system == "C"].variant.unique()) + ["no_future_scenarios"]:
        sysn = "D" if var == "no_future_scenarios" else "C"
        X = ab[(ab.system == sysn) & (ab.variant == var) & (ab.scenario == scn)].set_index("seed")
        F = full[(full.system == sysn) & (full.scenario == scn)].set_index("seed"); idx = X.index.intersection(F.index)
        if len(idx) < 2: continue
        r = dict(scenario=scn, ablation=var, n=len(idx))
        for met in ("unmet", "waste", "transport", "theta", "reserve_gap"):
            mu, lo, hi = ci((X[met][idx] - F[met][idx]).values); r[f"d_{met}"] = mu; r[f"{met}_ci"] = f"[{lo:.2f},{hi:.2f}]"
        rows.append(r)
t = pd.DataFrame(rows).round(3); t.to_csv("results/ablation_summary.csv", index=False)
out += ["\n# Ablation (difference vs the full system on the same seeds; positive unmet/waste/theta = worse)\n", t.to_markdown(index=False)]
open("report/extra_tables.md", "w").write("\n".join(out)); print("\n".join(out))
