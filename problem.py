"""Problem = pure data container for one planning window (no solving logic here).

Stock is described by expiry CLASSES relative to the window start t0:
  class c in 0..W+E-1 : the unit can be used on window days s <= c  (exact; c = remaining_life - 1)
  class C-1 = W+E      : 'INF', remaining_life >= W+E+1; cannot expire inside the window
A unit of class c < W expires (is wasted) at the end of window day s = c if it was not used.
Classes W..W+E-1 do not expire inside the window; they exist only to see end-of-window risk.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from config import GROUPS


@dataclass
class Problem:
    B: int; H: int; G: int; W: int; E: int
    D: np.ndarray            # [H,G,W] demand by patient group
    arr: np.ndarray          # [B,G,W] arrivals (all enter class INF)
    openB: np.ndarray        # [B,G,C]
    openH: np.ndarray        # [H,G,C]
    compat: np.ndarray       # [G,G]  unit group g -> patient group d
    unit_cost: np.ndarray    # [B,H]
    fixed_cost: np.ndarray   # [B,H]
    K: np.ndarray            # [B,H] route capacity per day
    t_cost: np.ndarray       # [H,H] transfer cost per unit
    t_fixed: np.ndarray      # [H,H]
    Kt: np.ndarray           # [H,H]
    t_ok: np.ndarray         # [H,H] bool, transfer route exists
    route_up: np.ndarray     # [B,H,W]
    bank_up: np.ndarray      # [B,W]
    capB: np.ndarray         # [B]
    capH: np.ndarray         # [H]
    R: np.ndarray            # [B,G] reserve target (0 for non-critical groups)
    K_R: int                 # number of reserve sites (exactly)
    k_sup: int               # at most k banks supply a hospital per day
    d_min: float             # fairness threshold
    sub_cost: np.ndarray     # [G,G]
    phi: np.ndarray          # [E] at-risk weights for classes W..W+E-1

    @property
    def C(self) -> int:
        return self.W + self.E + 1


def sub_cost_matrix(compat: np.ndarray) -> np.ndarray:
    """0 for the same group; 1 for another compatible group; +2 extra when the universal donor O- is spent."""
    G = compat.shape[0]
    S = np.zeros((G, G))
    o_neg = GROUPS.index("O-")
    for g in range(G):
        for d in range(G):
            if g != d and compat[g, d]:
                S[g, d] = 1.0 + (2.0 if g == o_neg else 0.0)
    return S


def from_instance(inst, t0: int = 0, W: int | None = None, E: int = 0, phi=None,
                  bank_idx=None, hosp_idx=None, state=None) -> Problem:
    """Build a window problem. `state` = (bank_true, hosp_true) true-age stock at the start of day t0
    (arrays [B,G,R] and [H,G,R], index r-1); default = the instance's opening stock."""
    cfg = inst.cfg
    W = W or (cfg.T - t0)
    bi = list(range(cfg.B)) if bank_idx is None else list(bank_idx)
    hi = list(range(cfg.H)) if hosp_idx is None else list(hosp_idx)
    assert cfg.arrival_life[0] >= W + E, "arrivals must be INF class inside the window"
    bank_true, hosp_true = (inst.init_bank, inst.init_hosp) if state is None else state
    C = W + E + 1
    Rl = cfg.R_life

    def to_classes(stock):
        out = np.zeros(stock.shape[:2] + (C,), dtype=int)
        for r in range(1, Rl + 1):
            c = r - 1 if r - 1 < W + E else W + E
            out[:, :, c] += stock[:, :, r - 1]
        return out

    crit = np.array([g in cfg.crit_groups for g in GROUPS])
    R = np.round(cfg.reserve_target * inst.lam_supply[:, :, 0]).astype(int) * crit[None, :]
    t_ok = ~np.eye(len(hi), dtype=bool)
    hd = inst.hdist[np.ix_(hi, hi)]
    nb, nh = len(bi), len(hi)
    sl = slice(t0, t0 + W)
    return Problem(
        B=nb, H=nh, G=cfg.G, W=W, E=E,
        D=inst.demand[hi][:, :, sl].copy(), arr=inst.supply[bi][:, :, sl].copy(),
        openB=to_classes(bank_true[bi]), openH=to_classes(hosp_true[hi]),
        compat=inst.compat.copy(),
        unit_cost=inst.unit_cost[np.ix_(bi, hi)], fixed_cost=inst.fixed_cost[np.ix_(bi, hi)],
        K=np.full((nb, nh), cfg.route_cap), t_cost=cfg.unit_cost_per_km * hd,
        t_fixed=cfg.fixed_cost_base + cfg.fixed_cost_per_km * hd, Kt=np.full((nh, nh), cfg.transfer_cap),
        t_ok=t_ok, route_up=inst.route_up[bi][:, hi][:, :, sl].copy(), bank_up=inst.bank_up[bi][:, sl].copy(),
        capB=np.full(nb, cfg.bank_cap, float), capH=inst.hosp_cap[hi].copy(),
        R=R[bi], K_R=cfg.reserve_sites, k_sup=cfg.k_sup, d_min=cfg.d_min,
        sub_cost=sub_cost_matrix(inst.compat),
        phi=np.zeros(E) if phi is None else np.asarray(phi, float))
