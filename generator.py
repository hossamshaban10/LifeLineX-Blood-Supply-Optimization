"""Synthetic instance generator with common random numbers and TRUE ages (1..42 days).

One (seed, scenario) gives the same demand/supply path to every system, and scenarios are built from the
SAME base draws plus scenario-specific extras, so systems and scenarios are compared on paired data.
Stock is stored by true remaining life r = 1..R_life (index r-1). Nothing is aggregated here.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from config import Config, GROUPS, SCENARIOS, group_shares, compat_matrix


@dataclass
class Instance:
    cfg: Config
    seed: int
    scenario: str
    demand: np.ndarray        # [H, G, T]  patient demand by patient group
    supply: np.ndarray        # [B, G, T]  units arriving at banks per day (total)
    supply_life: np.ndarray   # [B, G, T, R] the same arrivals by true remaining life at arrival
    init_bank: np.ndarray     # [B, G, R]  opening bank stock by true remaining life
    init_hosp: np.ndarray     # [H, G, R]
    compat: np.ndarray        # [G, G]
    dist: np.ndarray          # [B, H]
    hdist: np.ndarray         # [H, H]
    unit_cost: np.ndarray     # [B, H]
    fixed_cost: np.ndarray    # [B, H]
    route_up: np.ndarray      # [B, H, T]
    bank_up: np.ndarray       # [B, T]
    lam_demand: np.ndarray    # [H, G, T] expected demand (forecast input for the stochastic system)
    lam_supply: np.ndarray    # [B, G, T]
    hosp_cap: np.ndarray      # [H]
    notes: list


def _dist(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(2))


def _streams(seed: int):
    ss = np.random.SeedSequence(seed)
    return [np.random.default_rng(s) for s in ss.spawn(7)]   # demand, supply, stock_b, stock_h, extra_d, extra_s, ages


def make_instance(seed: int, scenario: str = "normal", cfg: Config | None = None) -> Instance:
    cfg = cfg or Config()
    assert scenario in SCENARIOS
    B, H, G, T, R = cfg.B, cfg.H, cfg.G, cfg.T, cfg.R_life
    gs = group_shares()
    r_dem, r_sup, r_sb, r_sh, r_xd, r_xs, r_age = _streams(seed)

    w = np.array(cfg.beds, float) * np.array(cfg.specialty, float)
    hosp_share = w / w.sum()
    lam_d = cfg.daily_demand_total * hosp_share[:, None, None] * gs[None, :, None] * np.ones((1, 1, T))
    lam_s = (cfg.tightness * cfg.daily_demand_total * np.array(cfg.bank_share)[:, None, None]
             * gs[None, :, None] * np.ones((1, 1, T)))

    demand = r_dem.poisson(lam_d)
    supply = r_sup.poisson(lam_s)
    notes = []
    route_up = np.ones((B, H, T), dtype=int)
    bank_up = np.ones((B, T), dtype=int)

    # initial inventory by TRUE remaining life: uniform on 1..max_initial_life
    p_init = np.zeros(R); p_init[:cfg.max_initial_life] = 1.0 / cfg.max_initial_life
    tot_b = r_sb.poisson(lam_s[:, :, 0] * cfg.bank_stock_days)
    init_bank = np.zeros((B, G, R), dtype=int)
    for b in range(B):
        for g in range(G):
            init_bank[b, g] = r_sb.multinomial(tot_b[b, g], p_init)
    tot_h = r_sh.poisson(lam_d[:, :, 0] * cfg.hosp_stock_days)
    init_hosp = np.zeros((H, G, R), dtype=int)
    for h in range(H):
        for g in range(G):
            init_hosp[h, g] = r_sh.multinomial(tot_h[h, g], p_init)

    # scenarios: extra randomness comes from separate streams, so the base paths stay identical
    if scenario == "surge":                      # day 3-4: hospitals 0 and 1 see 2x demand
        extra = r_xd.poisson(lam_d * 1.0)
        for t in (2, 3):
            for h in (0, 1):
                demand[h, :, t] += extra[h, :, t]
        notes.append("surge: hospitals 0,1 demand x2 on days 3-4")
    elif scenario == "supply_disruption":       # bank 0 closed days 3-5, others -20% donations
        for t in (2, 3, 4):
            bank_up[0, t] = 0; route_up[0, :, t] = 0
            supply[0, :, t] = 0
        keep = r_xs.binomial(supply, 0.8)
        supply = np.where(np.arange(B)[:, None, None] == 0, supply, keep)
        notes.append("supply disruption: bank 0 closed days 3-5; other banks donations -20%")
    elif scenario == "multi_hospital_emergency":  # days 4-5: hospitals 0,2,4 see 1.8x demand
        extra = r_xd.poisson(lam_d * 0.8)
        for t in (3, 4):
            for h in (0, 2, 4):
                demand[h, :, t] += extra[h, :, t]
        notes.append("multi-hospital emergency: hospitals 0,2,4 demand x1.8 on days 4-5")

    # arrivals by true remaining life at arrival (uniform on arrival_life)
    lo, hi = cfg.arrival_life
    p_arr = np.zeros(R); p_arr[lo - 1:hi] = 1.0 / (hi - lo + 1)
    supply_life = np.zeros((B, G, T, R), dtype=int)
    for b in range(B):
        for g in range(G):
            for t in range(T):
                supply_life[b, g, t] = r_age.multinomial(int(supply[b, g, t]), p_arr)

    dist = _dist(cfg.bank_xy, cfg.hosp_xy)
    hdist = _dist(cfg.hosp_xy, cfg.hosp_xy)
    return Instance(
        cfg=cfg, seed=seed, scenario=scenario, demand=demand.astype(int), supply=supply.astype(int),
        supply_life=supply_life, init_bank=init_bank, init_hosp=init_hosp, compat=compat_matrix(),
        dist=dist, hdist=hdist, unit_cost=cfg.unit_cost_per_km * dist,
        fixed_cost=cfg.fixed_cost_base + cfg.fixed_cost_per_km * dist,
        route_up=route_up, bank_up=bank_up, lam_demand=lam_d, lam_supply=lam_s,
        hosp_cap=cfg.hosp_cap_days * cfg.daily_demand_total * hosp_share, notes=notes)


def validate(inst: Instance) -> list[str]:
    """Return a list of problems (empty = valid)."""
    c, errs = inst.cfg, []
    for name in ("demand", "supply", "supply_life", "init_bank", "init_hosp"):
        a = getattr(inst, name)
        if (a < 0).any() or a.dtype.kind not in "iu":
            errs.append(f"{name}: negative or non-integer")
    C = inst.compat
    if not (C.diagonal() == 1).all(): errs.append("compat: a group must serve itself")
    ONm = GROUPS.index("O-"); ABp, ABm = GROUPS.index("AB+"), GROUPS.index("AB-")
    if C[ONm].sum() != c.G: errs.append("compat: O- must serve every group")
    if C[ABp].sum() != 1 or C[ABm].sum() != 2: errs.append("compat: AB+ serves only AB+; AB- serves AB-,AB+")
    for g in range(c.G):
        for d in range(c.G):
            if GROUPS[g].endswith("+") and GROUPS[d].endswith("-") and C[g, d]:
                errs.append("compat: Rh+ unit given to Rh- patient")
    if inst.demand.shape != (c.H, c.G, c.T): errs.append("demand shape")
    if inst.init_bank.shape != (c.B, c.G, c.R_life): errs.append("init_bank shape")
    if inst.route_up.shape != (c.B, c.H, c.T): errs.append("route_up shape")
    if (inst.supply_life.sum(axis=3) != inst.supply).any(): errs.append("supply_life does not add up to supply")
    if inst.init_bank.sum() <= 0: errs.append("empty banks")
    return errs


def forecast(inst):
    """Expected demand and supply paths that a planner may use: baseline expectation plus the announced scenario effect.
    Uses ONLY the configuration and scenario type, never the realized draws (no leakage).
    Assumption (documented): the planner is told the type/timing of the event, not its realized size."""
    lam_d = inst.lam_demand.copy(); lam_s = inst.lam_supply.copy()
    if inst.scenario == "surge":
        lam_d[0:2, :, 2:4] *= 2.0
    elif inst.scenario == "supply_disruption":
        lam_s[1:] *= 0.8; lam_s[0, :, 2:5] = 0.0       # bank 0 closed days 3-5; the -20% applies to the other banks only
    elif inst.scenario == "multi_hospital_emergency":
        lam_d[[0, 2, 4], :, 3:5] *= 1.8
    return lam_d, lam_s
