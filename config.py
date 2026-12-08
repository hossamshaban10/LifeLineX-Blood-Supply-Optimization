"""LifeLine X configuration. Every parameter carries its status:
REAL      = taken from a published source (named in SOURCE)
ASSUMED   = our assumption, stated openly and covered by sensitivity analysis
All operational data are SYNTHETIC. Nothing here is real hospital or blood-bank data.
"""
from dataclasses import dataclass, field
import numpy as np

# Order of groups is fixed everywhere in the code.
GROUPS = ["A+", "O+", "B+", "AB+", "A-", "O-", "B-", "AB-"]

# REAL: ABO (A 39.4, B 24.1, AB 10.6, O 25.9) and RhD+ 85.6% from an Egyptian study
# (Suez Canal University Hospital, n=216). Combined by assuming ABO and Rh are independent (ASSUMED).
ABO = {"A": 0.394, "B": 0.241, "AB": 0.106, "O": 0.259}
RH_POS = 0.856


def group_shares() -> np.ndarray:
    s = []
    for g in GROUPS:
        p = ABO[g[:-1]] * (RH_POS if g.endswith("+") else 1 - RH_POS)
        s.append(p)
    s = np.array(s)
    return s / s.sum()


def compat_matrix() -> np.ndarray:
    """C[g, d] = 1 if a packed-RBC unit of group g may be given to a patient of group d."""
    n = len(GROUPS)
    C = np.zeros((n, n), dtype=int)
    abo_ok = {"O": {"O", "A", "B", "AB"}, "A": {"A", "AB"}, "B": {"B", "AB"}, "AB": {"AB"}}
    for i, g in enumerate(GROUPS):
        for j, d in enumerate(GROUPS):
            rh_ok = g.endswith("-") or d.endswith("+")        # Rh+ blood never goes to an Rh- patient
            C[i, j] = int(d[:-1] in abo_ok[g[:-1]] and rh_ok)
    return C


@dataclass
class Config:
    # ---- network size (decided design)
    B: int = 3                     # blood banks
    H: int = 6                     # hospitals
    G: int = 8                     # blood groups
    T: int = 7                     # planning days
    # Remaining shelf life, in days. Classes 1..T are exact; class T+1 means "T+1 days or more".
    # Inside a T-day horizon a unit with >= T+1 days left cannot expire, so this is EXACT, not an approximation.
    L: int = 8
    # ---- demand (ASSUMED, calibrated top-down)
    population: int = 5_060_000    # REAL: Assiut governorate, CAPMAS 2023 estimate (inspiration only)
    donation_rate: float = 0.01    # REAL (approximate): about 1% of population donates per year
    rbc_yield: float = 1.0         # ASSUMED: usable RBC units per donation (separate donors/units later)
    daily_demand_total: float = 120.0   # ASSUMED mean RBC units/day over the 6 hospitals
    tightness: float = 1.0         # ASSUMED, pre-registered operating point (calibration/PREREGISTRATION.md)
    beds: tuple = (600, 450, 320, 250, 150, 100)             # ASSUMED, synthetic hospitals
    specialty: tuple = (1.3, 1.2, 1.0, 1.0, 0.8, 0.6)         # ASSUMED: trauma/cardiac higher, psychiatric lower
    hospital_priority: tuple = (1.25, 1.2, 1.0, 1.0, 1.0, 1.0)  # ASSUMED, used only for tie-breaking reports
    bank_share: tuple = (0.5, 0.3, 0.2)                      # ASSUMED share of donations per bank
    # ---- stock
    bank_stock_days: float = 2.0   # ASSUMED, pre-registered: initial bank stock = 2 days of mean supply
    hosp_stock_days: float = 1.0   # ASSUMED: initial hospital stock = 1 day of mean demand
    max_initial_life: int = 35     # ASSUMED: initial units have 1..35 days left (uniform)
    R_life: int = 42               # REAL-ish: packed RBC shelf life in days; true age is kept 1..42
    arrival_life: tuple = (35, 42) # ASSUMED: new donations arrive with 35..42 days left (uniform)
    k_sup: int = 2                 # ASSUMED: at most k banks supply one hospital on one day
    crit_groups: tuple = ("O-", "O+")  # reserve is kept for these groups only
    d_min: int = 10                # fairness: hospitals with window demand below this are excluded from theta
    bank_cap: int = 1200           # ASSUMED storage capacity per bank (about 10 days of mean supply)
    hosp_cap_days: float = 3.0     # ASSUMED hospital storage = 3 days of mean demand
    # ---- geography (synthetic km coordinates)
    bank_xy: tuple = ((10.0, 20.0), (40.0, 45.0), (65.0, 15.0))
    hosp_xy: tuple = ((14.0, 24.0), (38.0, 40.0), (60.0, 18.0), (25.0, 50.0), (50.0, 30.0), (72.0, 38.0))
    # ---- costs (ASSUMED, one synthetic monetary unit)
    unit_cost_per_km: float = 0.05
    fixed_cost_base: float = 2.0
    fixed_cost_per_km: float = 0.2
    route_cap: int = 60            # units per route per day, bank -> hospital
    transfer_cap: int = 30         # units per route per day, hospital -> hospital
    reserve_target: float = 0.5    # ASSUMED: reserve = 0.5 day of mean supply per group at reserve sites
    reserve_sites: int = 1


SCENARIOS = ["normal", "surge", "supply_disruption", "multi_hospital_emergency"]

# Documented status of every input (printed by summary.py and copied into the report).
SOURCES = [
    ("Blood group shares", "REAL", "Egyptian ABO/Rh study, Suez Canal University Hospital (n=216); ABO x Rh independence assumed"),
    ("Population", "REAL", "Assiut governorate about 5.06 million (CAPMAS 2023); used only to size supply"),
    ("Donation rate", "REAL (approx.)", "about 1% of population per year (Egypt Independent, undated); not all donations become RBC units"),
    ("Hospital demand", "ASSUMED", "top-down: total x beds x specialty factor; Poisson noise"),
    ("Supply", "ASSUMED", "mean = tightness x demand; Poisson noise; split across banks"),
    ("Initial inventory", "ASSUMED", "3 days (banks) / 1 day (hospitals) of mean flow; remaining life uniform 1..35 days"),
    ("Costs, capacities", "ASSUMED", "synthetic units, documented in config.py"),
    ("Shelf life", "ASSUMED", "packed RBC 42 days; exact tracking of the first T days, aggregated beyond"),
]


# ---- Seeds. Test seeds are NEVER used to choose any parameter.
DEV_SEEDS = tuple(range(100, 130))      # model development and calibration
VAL_SEEDS = tuple(range(200, 230))      # bug finding and phi calibration
TEST_SEEDS = tuple(range(5000, 5100))   # final evaluation only (100 replications)
