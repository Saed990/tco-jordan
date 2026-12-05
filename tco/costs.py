"""Cost sub-models: energy, repair and maintenance, major repair events and resale value.

Each function returns the cost in constant US dollars for every ownership year t = 1..T (costs are booked at
the end of the year).  Parameters may be scalars or numpy arrays of shape (N, 1), so the same code serves
the deterministic model and the Monte Carlo simulation.
"""
import numpy as np

from .params import JOD_TO_USD
from .workshop import BATTERY_COST_JOD
from . import repair_maintenance as rm


def _mid(cost):
    return 0.5 * (cost[0] + cost[1])


# ------------------------------------------------------------------------------------------------ energy
def energy_use(pt, p, years):
    """Litres of gasoline (ICE, HEV) or kWh of electricity at the plug (BEV) per year."""
    rate = p["ec_BEV"] if pt == "BEV" else p[f"fc_{pt}"]
    return rate / 100 * p["km_yr"] * np.ones_like(years)


def electricity_price(p):
    """Blended charging price, USD/kWh, in the base year."""
    return (p["share_home"] * p["p_home_jod"] + (1 - p["share_home"]) * p["p_pub_jod"]) * JOD_TO_USD


def gasoline_price(p, years):
    """Real gasoline price in year t, USD/L:  p0 (1 + g)^t x path_t  (manuscript Eq. 6).

    `gas_path` is the multiplicative random factor exp(sigma W_t - sigma^2 t / 2) of a geometric Brownian
    motion (mean one); it is 1 in the deterministic model.
    """
    path = p.get("gas_path", 1.0)
    return p["p_gas_jod"] * JOD_TO_USD * (1 + p["gas_drift"]) ** years * path


def energy_cost(pt, p, years):
    if pt == "BEV":
        return energy_use(pt, p, years) * electricity_price(p) * (1 + p["elec_drift"]) ** years
    return energy_use(pt, p, years) * gasoline_price(p, years)


# ------------------------------------------------------------------------------------------------ repair and maintenance
RM_RATIO = {"ICE": lambda p: 1.0, "HEV": lambda p: p["rm_ratio_HEV"], "BEV": lambda p: p["rm_ratio_BEV"]}


def repair_maintenance_cost(pt, p, years):
    """Annual repair and maintenance cost (manuscript Eq. 7); see repair_maintenance.py."""
    kind = int(np.max(p.get("rm_profile", 0)))
    shape = rm.profile(years, kind) / rm.anchor(kind)
    distance = np.exp(rm.GOUTO_DISTANCE * (p["km_yr"] - 15000) / 1000)
    return RM_RATIO[pt](p) * p["rm_base_jod"] * JOD_TO_USD * shape * distance


# ------------------------------------------------------------------------------------------------ major repair events
def weibull_cdf(x, eta, beta):
    return 1.0 - np.exp(-(np.maximum(x, 0) / eta) ** beta)


def battery(pt, p):
    """High-voltage battery of a powertrain: (name, life basis, Weibull scale, shape), or None for the ICEV."""
    if pt == "HEV":
        return "hybrid_battery", "km", p["eta_hevb_km"], p["beta_hevb"]
    if pt == "BEV":
        return "traction_battery", "yr", p["eta_evb_yr"], p["beta_evb"]
    return None


def battery_life_used(basis, p, years):
    return p["km_yr"] * years if basis == "km" else years


def failure_probability(pt, p, T):
    """Probability that the battery has been replaced at least once by the end of year T (0 for the ICEV)."""
    b = battery(pt, p)
    if b is None:
        return 0.0
    name, basis, eta, beta = b
    return float(weibull_cdf(battery_life_used(basis, p, T), eta, beta))


def battery_cost_usd(pt, p):
    b = battery(pt, p)
    return 0.0 if b is None else _mid(BATTERY_COST_JOD[b[0]]) * JOD_TO_USD * p["battery_cost_mult"]


def major_event_cost(pt, p, years):
    """Expected cost of a battery replacement per year (manuscript Eq. 8): probability that the battery
    first fails during the year times the replacement price."""
    b = battery(pt, p)
    if b is None:
        return 0.0 * years
    name, basis, eta, beta = b
    x1, x0 = battery_life_used(basis, p, years), battery_life_used(basis, p, years - 1)
    return (weibull_cdf(x1, eta, beta) - weibull_cdf(x0, eta, beta)) * battery_cost_usd(pt, p)


def battery_resale_credit(pt, p, years, T):
    """Expected extra resale value at the end of year T from a battery replaced during ownership (manuscript Eq. 10):
    a battery replaced in year j adds its price, depreciated at the car's rate from year j to T."""
    return (major_event_cost(pt, p, years) * np.exp(-p[f"dep_{pt}"] * (T - years))).sum(axis=-1, keepdims=True)


# ------------------------------------------------------------------------------------------------ resale
def resale_value(pt, p, age):
    """Resale value after `age` years (manuscript Eq. 10): P x rv0 x exp(-delta x age)."""
    return p[f"P_{pt}"] * p["rv0"] * np.exp(-p[f"dep_{pt}"] * age)
