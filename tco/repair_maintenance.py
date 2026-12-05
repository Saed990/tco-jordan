"""Repair and maintenance (R&M) model.

Annual R&M cost of powertrain k at vehicle age a (manuscript Eq. 7):

    RM_k(a) = f_k x B x s(a) / s_bar x exp(c_d (d - d0))

B      level for gasoline cars: mean annual R&M spending reported by gasoline and hybrid owners in the
       Jordanian survey (pooled, because the two did not differ), JOD per year
f_k    ratio of R&M cost of powertrain k to a gasoline car: median of published estimates (LITERATURE_RATIOS)
s(a)   age profile of the gasoline-car cost (Burnham et al., 2021, Section 3.5): scheduled maintenance of
       USD 0.101 per mile, constant with age, plus repairs of a_a exp(b P) per mile, where a_a = 0 in years
       1-2 (warranty), 0.00333 in year 3, 0.010 in year 4, 0.0167 in year 5 and +0.00333 per year thereafter,
       b = 0.00002 per USD and P = USD 20,000
s_bar  mean of s(a) over the ages of the surveyed cars, so that the profile reproduces the survey mean
c_d    distance effect, +0.7% per 1,000 km per year (Gouto and Kato, 2025), relative to d0 = 15,000 km

Two alternative profiles are available as scenarios: flat (s = 1) and exponential growth of 3.1% per
year (Gouto and Kato, 2025), each anchored to the survey mean in the same way.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"

# Ratio of annual R&M cost to a comparable gasoline car (total maintenance and repair).
LITERATURE_RATIOS = {
    "HEV": {
        "Gouto and Kato (2025), Japan, owner survey (n = 2,770), regression": float(np.exp(0.158 - 0.283)),
        "Propfe et al. (2012), Germany, component model": 2720 / 2892,
        "Burnham et al. (2021), US, small SUV, 15 years": (0.0778 + 0.0350) / (0.0873 + 0.0374),
        "Epyx (2024), UK fleet data, first 3 years": (195 + 266 + 341) / (199 + 290 + 401),
        "NYC Fleet (2014), US city fleet sedans": 1079.59 / 1708.39,
    },
    "BEV": {
        "Gouto and Kato (2025), Japan, owner survey (n = 2,770), regression": float(np.exp(-0.283)),
        "Propfe et al. (2012), Germany, component model": 2348 / 2892,
        "Burnham et al. (2021), US, small SUV, 15 years": float(np.mean([0.0478 + 0.0305, 0.0478 + 0.0365])) / (0.0873 + 0.0374),
        "Harto (2020), US, Consumer Reports owner survey": 0.031 / 0.061,
        "Epyx (2024), UK fleet data, first 3 years": (141 + 174 + 221) / (199 + 290 + 401),
        "Logtenberg et al. (2018), Canada, service-cost estimates": 0.022 / 0.041,
        "We Predict (2021), US dealer repair orders, first 3 years": 514 / 749,
    },
}

MAINT_PER_MILE = 0.101                  # USD per mile, gasoline car (Burnham et al., 2021, Table 3.16)
REPAIR_B = 0.00002                      # per USD of MSRP (Burnham et al., 2021, Eq. 3.12)
REPAIR_MSRP = 20000.0                   # USD, base purchase price
GOUTO_AGE = 0.031                       # per year of age (Gouto and Kato, 2025, Table 6)
GOUTO_DISTANCE = 0.007                  # per 1,000 km per year (Gouto and Kato, 2025, Table 6)


def ratio_summary():
    """Published ratios with median, minimum and maximum, per powertrain."""
    out = {}
    for k, d in LITERATURE_RATIOS.items():
        v = np.array(list(d.values()))
        out[k] = dict(median=float(np.median(v)), low=float(v.min()), high=float(v.max()), n=len(v))
    return out


def burnham_repair_coefficient(year):
    """Gasoline-car repair cost coefficient a_i of Burnham et al. (2021), USD per mile, for vehicle year i = 1, 2, ..."""
    i = np.asarray(year, dtype=float)
    return np.select([i <= 2, i <= 3, i <= 4], [0.0, 0.00333, 0.010], 0.0167 + 0.00333 * (i - 5))


def profile(age, kind=0):
    """Relative age profile s(a): 0 = Burnham et al. (2021), 1 = flat, 2 = +3.1% per year (Gouto and Kato)."""
    age = np.asarray(age, dtype=float)
    if kind == 1:
        return np.ones_like(age)
    if kind == 2:
        return np.exp(GOUTO_AGE * age)
    return MAINT_PER_MILE + burnham_repair_coefficient(np.ceil(np.maximum(age, 1))) * np.exp(REPAIR_B * REPAIR_MSRP)


@lru_cache(maxsize=None)
def survey_base():
    """Annual R&M spending of gasoline and hybrid owners in the survey (band mid-points, JOD per year)."""
    d = pd.read_csv(DATA / "survey_respondents.csv")
    d = d[(d.include_in_analysis != "No") & d.powertrain.isin(["Gasoline", "Hybrid"])]
    y = d.maint_band_mid_JOD.to_numpy(float)
    ages = d.vehicle_age_years.to_numpy(float)
    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(y, len(y)).mean() for _ in range(20000)])
    return dict(mean=float(y.mean()), low=float(np.percentile(boot, 2.5)), high=float(np.percentile(boot, 97.5)),
                n=int(len(y)), n_gasoline=int((d.powertrain == "Gasoline").sum()), n_hybrid=int((d.powertrain == "Hybrid").sum()),
                mean_age=float(np.nanmean(ages)), median_age=float(np.nanmedian(ages)), ages=tuple(ages[~np.isnan(ages)]))


def anchor(kind=0):
    """Mean of the age profile over the ages of the surveyed cars (s_bar)."""
    return float(np.mean(profile(np.array(survey_base()["ages"]), kind)))
