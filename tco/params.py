"""Parameter register of the TCO model (gasoline ICEV, hybrid HEV and battery-electric BEV cars in Jordan).

Every input has one entry: base value, range (if any), unit, role, basis and source.

role   "uncertain"  sampled in the Monte Carlo and Sobol analyses (triangular: low, base, high)
       "scenario"   a decision or scenario variable: fixed in the Monte Carlo, varied in sweeps,
                    the one-at-a-time analysis or named scenarios
       "fixed"      held at its base value
basis  "Jordan data", "Workshop" (one local maintenance shop), "Literature", "Assumption", "Design choice"

Internal powertrain keys are "ICE", "HEV" and "BEV".  Money is in constant 2026 US dollars unless the
parameter name ends in `_jod`.
"""
from dataclasses import dataclass

import numpy as np

from . import depreciation, repair_maintenance

POWERTRAINS = ("ICE", "HEV", "BEV")
LABELS = {"ICE": "Gasoline (ICEV)", "HEV": "Hybrid (HEV)", "BEV": "Electric (BEV)"}
JOD_TO_USD = 1 / 0.709          # official peg: 0.709 JOD per USD


@dataclass(frozen=True)
class Param:
    value: float
    low: float = None
    high: float = None
    unit: str = ""
    role: str = "fixed"
    basis: str = ""
    source: str = ""


def weibull_scale(x_p, p, beta):
    """Weibull scale eta such that a fraction p of units has failed by life x_p."""
    return float(x_p / (-np.log(1.0 - p)) ** (1.0 / beta))


_MI = 1.609344
_DEP = depreciation.fit()
_RM_BASE = repair_maintenance.survey_base()
_RM_RATIO = repair_maintenance.ratio_summary()


def _dep(k):
    f = _DEP[k]
    return Param(f["delta"], f["low"], f["high"], "1/yr", "uncertain", "Jordan data",
                 f"Pooled rate from {f['n_listings']} adverts of {f['n_models']} models (Eq. 9); "
                 "range = pooled rate +/- one standard deviation of the single-model rates")


def _median(x50, lo, hi, beta, unit, basis, source):
    return Param(weibull_scale(x50, 0.5, beta), weibull_scale(lo, 0.5, beta), weibull_scale(hi, 0.5, beta),
                 unit, "uncertain", basis, source)


REGISTER = {
    # ------------------------------------------------------------------ study design
    "T":        Param(15, 5, 20, "yr", "scenario", "Design choice", "Ownership period"),
    "km_yr":    Param(15000, 5000, 30000, "km/yr", "scenario", "Design choice", "Annual driving distance, constant"),
    "r":        Param(0.05, 0.02, 0.08, "1/yr", "scenario", "Design choice", "Real discount rate"),
    "P_ICE":    Param(20000, 14000, 45000, "USD", "scenario", "Jordan data",
                      "Equal purchase price, about JOD 14,200: entry price level of new BEVs in Jordan (dealer listings, Nov 2026)"),
    "P_HEV":    Param(20000, 14000, 45000, "USD", "scenario", "Jordan data", "As P_ICE"),
    "P_BEV":    Param(20000, 14000, 45000, "USD", "scenario", "Jordan data", "As P_ICE"),

    # ------------------------------------------------------------------ energy
    "p_gas_jod":  Param(1.000, 0.614, 1.065, "JOD/L", "scenario", "Jordan data",
                        "Octane-90 official price from 1 Sep 2026; range = lowest and highest monthly price of "
                        "Sep 2012 - Sep 2026 in 2026 prices (CPI-deflated)"),
    "gas_drift":  Param(0.0, -0.02, 0.03, "1/yr", "uncertain", "Assumption",
                        "Real annual drift of the gasoline price (fitted nominal drift 3.0%/yr less inflation of about 2%/yr)"),
    "gas_vol":    Param(0.149, None, None, "1/sqrt(yr)", "fixed", "Jordan data",
                        "Volatility of the log monthly Octane-90 price, Sep 2012 - Sep 2026 (see analysis.fit_gbm)"),
    "p_home_jod": Param(0.118, 0.108, 0.160, "JOD/kWh", "uncertain", "Jordan data",
                        "Home EV-charging time-of-use tariff from July 2024: 108 off-peak, 118 partial-peak (incl. 23:00-05:00), 160 peak fils/kWh"),
    "p_pub_jod":  Param(0.170, 0.133, 0.250, "JOD/kWh", "uncertain", "Jordan data",
                        "Public charging incl. operator fee; regulated station tariff 103-133 fils/kWh before commission"),
    "share_home": Param(0.80, 0.50, 0.95, "-", "uncertain", "Assumption", "Share of charging energy supplied at home"),
    "elec_drift": Param(0.0, -0.01, 0.03, "1/yr", "uncertain", "Assumption", "Real annual drift of electricity prices"),
    "charger_usd": Param(600, 300, 1000, "USD", "uncertain", "Assumption", "Home charger incl. installation (no cost without home charging)"),
    "fc_ICE":     Param(7.2, 6.0, 8.5, "L/100 km", "uncertain", "Literature", "Owner-reported average, Toyota Corolla petrol (Spritmonitor.de)"),
    "fc_HEV":     Param(5.2, 4.5, 6.0, "L/100 km", "uncertain", "Literature", "Owner-reported average, Toyota Corolla Hybrid (Spritmonitor.de)"),
    "ec_BEV":     Param(19.0, 17.0, 21.0, "kWh/100 km", "uncertain", "Literature",
                        "At the plug, incl. charging losses: BYD Dolphin 19.3 (Green NCAP 2024), Nissan Leaf 17.4 (Spritmonitor.de)"),

    # ------------------------------------------------------------------ repair and maintenance (repair_maintenance.py)
    "rm_base_jod":  Param(_RM_BASE["mean"], _RM_BASE["low"], _RM_BASE["high"], "JOD/yr", "uncertain", "Jordan data",
                          f"Mean annual repair and maintenance spending of {_RM_BASE['n']} gasoline and hybrid owners (survey); "
                          "range = 95% bootstrap interval"),
    "rm_ratio_HEV": Param(_RM_RATIO["HEV"]["median"], _RM_RATIO["HEV"]["low"], _RM_RATIO["HEV"]["high"], "x ICEV", "uncertain",
                          "Literature", f"Median of {_RM_RATIO['HEV']['n']} published HEV/ICEV ratios; range = lowest and highest"),
    "rm_ratio_BEV": Param(_RM_RATIO["BEV"]["median"], _RM_RATIO["BEV"]["low"], _RM_RATIO["BEV"]["high"], "x ICEV", "uncertain",
                          "Literature", f"Median of {_RM_RATIO['BEV']['n']} published BEV/ICEV ratios; range = lowest and highest"),
    "rm_profile":   Param(0, None, None, "0/1/2", "scenario", "Literature",
                          "Age profile: 0 = Burnham et al. (2021); 1 = flat; 2 = +3.1% per year (Gouto and Kato, 2025)"),

    # ------------------------------------------------------------------ major repair events: high-voltage batteries (Weibull)
    "battery_cost_mult": Param(1.0, 0.8, 1.2, "x", "uncertain", "Workshop",
                               "Scale on the battery replacement price (mid-point of the workshop's range; range = its min and max)"),
    "eta_hevb_km":   _median(175e3 * _MI, 150e3 * _MI, 200e3 * _MI, 4.0, "km", "Literature",
                             "Hybrid battery: median life 175,000 mi (150,000-200,000)"),
    "beta_hevb":     Param(4.0, None, None, "-", "scenario", "Assumption", "Wear-out shape"),
    "eta_evb_yr":    Param(weibull_scale(10, 0.05, 3.5), weibull_scale(10, 0.15, 3.5), weibull_scale(10, 0.02, 3.5),
                           "yr", "uncertain", "Literature",
                           "Traction battery: 5% replaced within 10 years (15%-2%); field replacement rates (Recurrent, 2025)"),
    "beta_evb":      Param(3.5, None, None, "-", "scenario", "Literature", "Weibull shape for EV batteries (Sanclemente Crespo et al., 2022)"),

    # ------------------------------------------------------------------ resale value
    "sell_cost": Param(0.05, 0.0, 0.10, "-", "scenario", "Assumption",
                       "Cost of selling a used car (dealer margin, fees), share of its value; keep-or-replace analysis only"),
    "rv0":     Param(1.00, 0.85, 1.00, "-", "uncertain", "Assumption",
                     "Resale value at age zero relative to the purchase price (first-sale loss of up to 15%)"),
    "dep_ICE": _dep("ICE"),
    "dep_HEV": _dep("HEV"),
    "dep_BEV": _dep("BEV"),

    # ------------------------------------------------------------------ greenhouse gas emissions
    "ef_gas":           Param(2.90, None, None, "kgCO2e/L", "fixed", "Literature", "Well-to-wheel fossil gasoline: (17.0 + 73.4) gCO2e/MJ x 32.1 MJ/L (JEC v5)"),
    "ef_grid":          Param(0.530, None, None, "kgCO2e/kWh", "fixed", "Jordan data", "Emission intensity of generation, 2024 (Ember)"),
    "grid_loss":        Param(0.11, None, None, "-", "fixed", "Jordan data", "Transmission and distribution losses"),
    "ef_grid_decline":  Param(0.02, 0.0, 0.02, "1/yr", "scenario", "Assumption", "Annual decline of grid intensity"),
    "prod_ICE":         Param(6.5, None, None, "tCO2e", "fixed", "Literature", "Vehicle production"),
    "prod_HEV":         Param(7.0, None, None, "tCO2e", "fixed", "Literature", "Vehicle production"),
    "prod_BEV_glider":  Param(6.0, None, None, "tCO2e", "fixed", "Literature", "Vehicle production without the battery"),
    "battery_kwh":      Param(60.0, None, None, "kWh", "fixed", "Design choice", "Battery of the reference BEV"),
    "battery_kg_per_kwh": Param(75.0, 75.0, 150.0, "kgCO2e/kWh", "scenario", "Literature", "Battery production footprint"),
}


def base_params():
    """Base-case values as a flat dict {name: value}."""
    return {k: v.value for k, v in REGISTER.items()}


def uncertain_params():
    """Names of the inputs sampled in the Monte Carlo and Sobol analyses."""
    return [k for k, v in REGISTER.items() if v.role == "uncertain"]


def register_table():
    """The register as a DataFrame (written to results/tables/parameter_register.csv)."""
    import pandas as pd
    return pd.DataFrame([dict(parameter=k, base=v.value, low=v.low, high=v.high, unit=v.unit, role=v.role,
                              basis=v.basis, source=v.source) for k, v in REGISTER.items()])
