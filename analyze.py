"""Statistics and figures from results/*.csv. Paired by seed (same instance for every system). 95% t-intervals."""
import sys, numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

MET = ["service_level", "unmet", "waste", "transport", "theta", "jain", "runtime"]
SC = ["normal", "surge", "supply_disruption", "multi_hospital_emergency"]

def load(name):
    d = pd.read_csv(f"results/{name}.csv"); d = d[d.error.isna() | (d.error == "")]
    if name == "main":
        import os
        if os.path.exists("results/de_ext.csv"):
            e = pd.read_csv("results/de_ext.csv"); e = e[e.error.isna() | (e.error == "")]
            d = pd.concat([d, e], ignore_index=True)
    return d

def paired(d, a, b, metric, regime, scn, seeds=None):
    x = d[(d.system == a) & (d.regime == regime) & (d.scenario == scn) & (d.variant == "full")].set_index("seed")[metric]
    y = d[(d.system == b) & (d.regime == regime) & (d.scenario == scn) & (d.variant == "full")].set_index("seed")[metric]
    idx = x.index.intersection(y.index)
    if seeds is not None: idx = idx.intersection(seeds)
    diff = (x[idx] - y[idx]).values
    n = len(diff)
    if n < 2: return n, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    m = diff.mean(); sd = diff.std(ddof=1); se = sd / np.sqrt(n); h = stats.t.ppf(0.975, n - 1) * se
    try: p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    except ValueError: p = 1.0
    dz = m / sd if sd > 0 else (0.0 if m == 0 else np.inf)                 # standardized paired effect (Cohen's d_z)
    rel = m / y[idx].mean() if y[idx].mean() != 0 else np.nan              # relative change vs the second system's mean
    return n, m, m - h, m + h, p, dz, rel

def main_tables():
    d = load("main"); out = []
    D12 = sorted(d[(d.system == "D")].seed.unique())
    out.append("# Main results (mean over seeds)\n")
    for regime in ("stress", "base"):
        for scn in SC:
            sub = d[(d.regime == regime) & (d.scenario == scn) & (d.variant == "full")]
            if sub.empty: continue
            DE_seeds = set(sub[sub.system == "D"].seed) & set(sub[sub.system == "E"].seed)
            out.append(f"\n## {regime} / {scn}\n")
            rows = []
            for sy in "ABCDE":
                s = sub[sub.system == sy]
                if s.empty: continue
                same = s[s.seed.isin(DE_seeds)] if sy in "ABC" else s
                rows.append(dict(system=sy, n=len(s), **{m: s[m].mean() for m in MET},
                                 unmet_on_DE_seeds=same.unmet.mean() if len(same) else np.nan,
                                 max_gap=s.max_gap.max(), nonopt_runs=int((s.non_optimal > 0).sum())))
            out.append(pd.DataFrame(rows).round(3).to_markdown(index=False))
    out.append("\n# Paired differences in unmet demand (first minus second; negative = first is better), 95% CI\n")
    rows = []
    pairs = [("B", "A"), ("C", "B"), ("D", "C"), ("D", "B"), ("E", "D"), ("E", "C")]
    for regime in ("stress", "base"):
        for scn in SC:
            for a, b in pairs:
                seeds = D12 if ("D" in (a, b) or "E" in (a, b)) else None
                if regime == "base" and ("D" in (a, b) or "E" in (a, b)): continue
                n, m, lo, hi, p, dz, rel = paired(d, a, b, "unmet", regime, scn, None)
                rows.append(dict(regime=regime, scenario=scn, pair=f"{a}-{b}", n=n, mean_diff=m, ci_lo=lo, ci_hi=hi, effect_dz=dz, rel_change=rel, wilcoxon_p=p,
                                 significant=("yes" if (lo > 0 or hi < 0) else "no") if n >= 2 and not np.isnan(lo) else "n/a"))
    t = pd.DataFrame(rows)
    ok = t.wilcoxon_p.notna(); order = t[ok].wilcoxon_p.sort_values().index; mm = len(order); run = 0.0   # Holm step-down adjustment over the whole table
    t["holm_p"] = np.nan
    for i, ix in enumerate(order): run = max(run, min(1.0, (mm - i) * t.loc[ix, "wilcoxon_p"])); t.loc[ix, "holm_p"] = run
    t.round(4).to_csv("results/paired_unmet.csv", index=False)
    out.append(t.round(3).to_markdown(index=False))
    # gap closure (stress): (B - D)/(B - E) on the common seeds
    out.append("\n# Gap closure GC = (unmet_B - unmet_D) / (unmet_B - unmet_E), common seeds, stress regime\n")
    rows = []
    for scn in SC:
        sub = d[(d.regime == "stress") & (d.scenario == scn) & (d.variant == "full")]
        p = sub.pivot(index="seed", columns="system", values="unmet").dropna(subset=[c for c in "BDE" if c in sub.system.unique()]) if set("BDE") <= set(sub.system) else None
        if p is None or p.empty: continue
        den = (p.B - p.E).sum()
        rows.append(dict(scenario=scn, n=len(p), B=p.B.mean(), C=p.C.mean() if "C" in p else np.nan, D=p.D.mean(), E=p.E.mean(),
                         gap_closure_D=(p.B - p.D).sum() / den if den > 0 else np.nan,
                         gap_closure_C=(p.B - p.C).sum() / den if den > 0 and "C" in p else np.nan))
    out.append(pd.DataFrame(rows).round(3).to_markdown(index=False))
    open("report/main_tables.md", "w").write("\n".join(out)); print("\n".join(out)[:6000])

def figs():
    d = load("main"); colors = dict(A="#8a8f98", B="#c68a2e", C="#2f6f9f", D="#2a8c5a", E="#6b4fa1")
    for regime in ("stress", "base"):
        fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharey=False)
        for i, scn in enumerate(SC):
            for j, sy in enumerate("ABCDE"):
                s = d[(d.regime == regime) & (d.scenario == scn) & (d.system == sy) & (d.variant == "full")]
                if s.empty: continue
                m = s.unmet.mean(); se = s.unmet.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else 0
                ax[i].bar(j, m, yerr=1.96 * se, color=colors[sy], capsize=3)
            ax[i].set_xticks(range(5)); ax[i].set_xticklabels(list("ABCDE")); ax[i].set_title(scn.replace("_", " "), fontsize=10)
        ax[0].set_ylabel("unmet units / week (mean, 95% CI)"); fig.suptitle(f"Unmet demand by system — {regime} regime")
        fig.tight_layout(); fig.savefig(f"report/figs/unmet_{regime}.png", dpi=150); plt.close(fig)
    s = d[(d.regime == "stress") & (d.variant == "full")]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for sy in "ABCDE":
        t = s[s.system == sy]
        if len(t): ax.scatter(t.transport.mean(), t.unmet.mean(), s=90, color=colors[sy], label=sy); ax.annotate(sy, (t.transport.mean(), t.unmet.mean()), xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("transport cost"); ax.set_ylabel("unmet units"); ax.set_title("Cost vs shortage (stress, mean of all scenarios)"); fig.tight_layout()
    fig.savefig("report/figs/cost_vs_unmet.png", dpi=150); plt.close(fig)

def status_audit():
    """Termination audit of D and E. Stage-level where logged (de_ext.csv); run-level only for the original 12 seeds (no stage log exists, nothing is invented)."""
    import json
    d = load("main"); d = d[d.system.isin(["D", "E"])].copy(); out = ["# Solver termination audit (D and E)\n"]
    d["origin"] = np.where(d.stage_log.notna(), "stage-logged (extension)", "legacy (first 12 seeds, run-level only)")
    rows = []
    for (sy, o), g in d.groupby(["system", "origin"]):
        rows.append(dict(system=sy, origin=o, runs=len(g), runs_all_stages_optimal=int((g.non_optimal == 0).sum()),
                         runs_with_time_limited_stage=int((g.non_optimal > 0).sum()),
                         runs_with_carried_stage_gap1=int((g.max_gap >= 1.0).sum()), median_runtime_s=g.runtime.median(), max_gap=g.max_gap.max()))
    out.append(pd.DataFrame(rows).round(2).to_markdown(index=False))
    L = d[d.stage_log.notna()]
    if len(L):
        recs = []
        for _, r in L.iterrows():
            for day, stage, st, opt, car, gap, sec in json.loads(r.stage_log):
                recs.append(dict(system=r.system, stage=stage, optimal=opt, carried=car, gap=gap, seconds=sec))
        R = pd.DataFrame(recs)
        R["class"] = np.where(R.optimal == 1, "Optimal", np.where(R.carried == 1, "Carried (no incumbent)", "Feasible with time limit"))
        t = R.groupby(["system", "stage", "class"]).agg(stages=("gap", "size"), mean_gap=("gap", "mean"), max_gap=("gap", "max")).round(3).reset_index()
        out.append("\n## Stage-level classification (stage-logged runs)\n"); out.append(t.to_markdown(index=False))
        t.to_csv("results/status_by_stage.csv", index=False)
    e = pd.read_csv("results/main.csv"); out.append(f"\nrows with errors in main.csv: {int(e.error.notna().sum())}")
    open("report/status_audit.md", "w").write("\n".join(out)); print("\n".join(out))


if __name__ == "__main__":
    main_tables(); figs(); status_audit()
