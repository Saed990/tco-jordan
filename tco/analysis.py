"""Decision analyses: break-even prices and thresholds, one-at-a-time sensitivity, scenarios, charging and
market-price cases, battery replacement risk, keep-or-replace analysis of an old gasoline car, emission thresholds
and the gasoline-price calibration."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .params import REGISTER, POWERTRAINS, JOD_TO_USD, base_params, uncertain_params
from .core import tco, lifecycle_ghg
from . import costs

DATA = Path(__file__).resolve().parents[1] / "data"


# ------------------------------------------------------------------------------------------- break-even
def breakeven_price(alt, p=None, ref="ICE"):
    """Purchase price of `alt` at which its TCO equals that of `ref` (manuscript Eq. 4).

    The TCO is linear in the purchase price, TCO_k(P) = A_k + P (1 - D_k), where D_k is the discounted share
    of the price recovered at resale, so  P* = (TCO_ref - A_k) / (1 - D_k).
    """
    p = dict(p or base_params())
    a = tco(alt, dict(p, **{f"P_{alt}": 0.0}))
    slope = tco(alt, dict(p, **{f"P_{alt}": 1.0})) - a
    return float((tco(ref, p) - a) / slope)


def threshold(name, alt="BEV", ref="HEV", p=None, lo=None, hi=None, also=()):
    """Value of parameter `name` at which `alt` and `ref` have equal TCO (None if there is no root in [lo, hi]).
    Parameters listed in `also` are set to the same value (e.g. equal purchase prices)."""
    p = dict(p or base_params())
    lo = REGISTER[name].low if lo is None else lo
    hi = REGISTER[name].high if hi is None else hi

    def gap(v):
        q = dict(p, **{k: v for k in (name, *also)})
        return float(tco(alt, q) - tco(ref, q))
    try:
        return brentq(gap, lo, hi)
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------- sensitivity
def tornado(alt, ref, p=None):
    """One-at-a-time sensitivity of TCO(alt) - TCO(ref): each uncertain input, and the current gasoline
    price, moved to its low and high value."""
    p = dict(p or base_params())
    base = float(tco(alt, p) - tco(ref, p))
    rows = []
    for k in uncertain_params() + ["p_gas_jod"]:
        r = REGISTER[k]
        at = [float(tco(alt, dict(p, **{k: v})) - tco(ref, dict(p, **{k: v}))) for v in (r.low, r.high)]
        rows.append(dict(input=k, low=r.low, high=r.high, at_low=at[0], at_high=at[1], swing=abs(at[1] - at[0])))
    df = pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)
    df.attrs["base"] = base
    return df


SCENARIOS = {
    "Base case": {},
    "Gasoline at its 2012-2026 average real price": None,                      # filled in by scenarios()
    "Traction battery: flatter life distribution (shape 2)": {"beta_evb": 2.0},
    "Traction battery: scale 13 years": {"eta_evb_yr": 13.0},
    "Hybrid battery: flatter life distribution (shape 2)": {"beta_hevb": 2.0},
    "Repair and maintenance: flat age profile": {"rm_profile": 1},
    "Repair and maintenance: +3.1% per year of age": {"rm_profile": 2},
    "Real discount rate 2%": {"r": 0.02},
    "All charging at home": {"share_home": 1.0},
    "Public charging only, no home charger": {"share_home": 0.0},
}


def scenarios(p=None):
    """TCO and break-even prices under each named scenario."""
    p = dict(p or base_params())
    changes = dict(SCENARIOS)
    changes["Gasoline at its 2012-2026 average real price"] = {"p_gas_jod": real_gasoline_prices().mean() / 1000}
    rows = []
    for name, change in changes.items():
        q = dict(p, **change)
        rows.append({"scenario": name, **{pt: float(tco(pt, q)) for pt in POWERTRAINS},
                     "BE_HEV_vs_ICE": breakeven_price("HEV", q), "BE_BEV_vs_ICE": breakeven_price("BEV", q),
                     "BE_BEV_vs_HEV": breakeven_price("BEV", q, ref="HEV")})
    return pd.DataFrame(rows).set_index("scenario")


# ------------------------------------------------------------------------------------------- charging, market
def charging_cases(p=None):
    """BEV cost for different home-charging shares, and the public price at which the BEV matches the HEV."""
    p = dict(p or base_params())
    rows = []
    for label, share in (("All home", 1.0), ("80% home (base case)", 0.8), ("50% home", 0.5), ("Public only, no home charger", 0.0)):
        q = dict(p, share_home=share)
        be = threshold("p_pub_jod", p=q, lo=0.01, hi=2.0) if share < 1 else None
        rows.append({"case": label, "share_home": share, "TCO_BEV": float(tco("BEV", q)),
                     "BEV_minus_HEV": float(tco("BEV", q) - tco("HEV", q)),
                     "breakeven_public_price_usd_kwh": be * JOD_TO_USD if be else np.nan})
    return pd.DataFrame(rows).set_index("case")


# Dealer list prices in JOD (motory.com, accessed 16 November 2026): segment, HEV, price, BEV, price
MARKET_PAIRS = (("Compact sedan/hatchback", "Toyota Corolla Hybrid", 23500, "BYD Dolphin", 22900),
                ("Compact SUV", "Hyundai Kona Hybrid", 24900, "BYD Atto 3", 25900))


def market_case(p=None):
    """TCO of matched hybrid-electric pairs at their dealer prices."""
    p = dict(p or base_params())
    rows = []
    for segment, hev, p_hev, bev, p_bev in MARKET_PAIRS:
        q = dict(p, P_HEV=p_hev * JOD_TO_USD, P_BEV=p_bev * JOD_TO_USD)
        gas = threshold("p_gas_jod", p=q, lo=0.05, hi=5.0)
        rows.append({"segment": segment, "HEV": hev, "HEV_price_jod": p_hev, "BEV": bev, "BEV_price_jod": p_bev,
                     "TCO_HEV": float(tco("HEV", q)), "TCO_BEV": float(tco("BEV", q)),
                     "BEV_minus_HEV": float(tco("BEV", q) - tco("HEV", q)),
                     "breakeven_BEV_price_usd": breakeven_price("BEV", q, ref="HEV"),
                     "breakeven_gasoline_usd_l": gas * JOD_TO_USD if gas else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- owner-level risk
def owner_risk(p=None, horizons=(10, 15)):
    """Battery replacement for an individual owner: probability of a replacement within T years, its price,
    and the expected discounted cost that enters the TCO."""
    p = dict(p or base_params())
    rows = []
    for T in horizons:
        years = np.arange(1, T + 1, dtype=float)
        for pt in ("HEV", "BEV"):
            prob = costs.failure_probability(pt, p, T)
            expected = float((costs.major_event_cost(pt, p, years) / (1 + p["r"]) ** years).sum())
            rows.append({"T": T, "powertrain": pt, "P_replacement": prob, "price_usd": costs.battery_cost_usd(pt, p),
                         "expected_cost": expected, "discounted_cost_if_replaced": expected / prob if prob > 0 else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- keep or replace
def crf(r, n):
    """Capital recovery factor: converts a present value into an equal annual amount over n years."""
    return r / (1 - (1 + r) ** -n)


def _H(p, horizon):
    return int(p["T"]) if horizon is None else int(horizon)


def _sell(p, sell):
    return p.get("sell_cost", 0.0) if sell is None else sell


def annual_cost_gasoline(age, p=None, fc=None, horizon=None, sell=None):
    """Equivalent annual cost of keeping a gasoline car that is `age` years old for `horizon` more years
    (manuscript Eq. 12). The owner gives up its sale price today, V(age) less the selling cost, and receives
    V(age + horizon) less the selling cost at the end. `fc` is its fuel use (default: that of a new ICEV)."""
    p = dict(p or base_params())
    q = dict(p, fc_ICE=p["fc_ICE"] if fc is None else fc)
    r, H, s = q["r"], _H(q, horizon), _sell(q, sell)
    t = np.arange(1, H + 1, dtype=float)
    running = costs.energy_cost("ICE", q, t) + costs.repair_maintenance_cost("ICE", q, age + t)
    pv = ((1 - s) * costs.resale_value("ICE", q, age) + (running / (1 + r) ** t).sum()
          - (1 - s) * costs.resale_value("ICE", q, age + H) / (1 + r) ** H)
    return float(pv * crf(r, H))


def annual_cost_new(pt, p=None, horizon=None, price=None, sell=None):
    """Equivalent annual cost of buying a new car of powertrain `pt` at `price` (USD; default: the base price)
    and selling it after `horizon` years, net of the selling cost."""
    p = dict(p or base_params())
    H = _H(p, horizon); p["T"] = H
    if price is not None:
        p[f"P_{pt}"] = price
    s = _sell(p, sell)
    t = np.arange(1, H + 1, dtype=float)
    sale = float(costs.resale_value(pt, p, H)) + float(np.squeeze(costs.battery_resale_credit(pt, p, t, H)))
    pv = float(tco(pt, p)) + s * sale / (1 + p["r"]) ** H
    return pv * crf(p["r"], H)


def keep_or_replace_flows(age, p=None, price_bev=None, horizon=None):
    """Yearly cash flows (USD, not discounted) of keeping a gasoline car of `age` or buying a new BEV."""
    p = dict(p or base_params())
    horizon = _H(p, horizon)
    s, t = _sell(p, None), np.arange(1, horizon + 1, dtype=float)
    q = dict(p, P_BEV=p["P_BEV"] if price_bev is None else price_bev)
    keep = costs.energy_cost("ICE", q, t) + costs.repair_maintenance_cost("ICE", q, age + t)
    bev = costs.energy_cost("BEV", q, t) + costs.repair_maintenance_cost("BEV", q, t) + costs.major_event_cost("BEV", q, t)
    keep = np.r_[(1 - s) * costs.resale_value("ICE", q, age), keep]
    bev = np.r_[q["P_BEV"] + q["charger_usd"], bev]
    sale_keep = np.r_[np.zeros(horizon), (1 - s) * costs.resale_value("ICE", q, age + horizon)]
    sale_bev = np.r_[np.zeros(horizon), (1 - s) * (costs.resale_value("BEV", q, horizon)
                                                   + float(np.squeeze(costs.battery_resale_credit("BEV", q, t, horizon))))]
    return pd.DataFrame({"year": np.arange(horizon + 1), "keep": keep - sale_keep, "new_BEV": bev - sale_bev,
                         "keep_sale": sale_keep, "new_BEV_sale": sale_bev})


def breakeven_age(pt, price, p=None, horizon=None, sell=None, fc=None):
    """Age below which buying a new `pt` at `price` is cheaper than keeping the gasoline car (0 if never)."""
    p = dict(p or base_params())
    f = lambda a: annual_cost_new(pt, p, horizon, price, sell) - annual_cost_gasoline(a, p, fc, horizon, sell)
    if f(0) >= 0:
        return 0.0
    grid = np.arange(0, 30.01, 0.5)           # first crossing; RM costs are not extrapolated beyond 30 years
    for lo, hi in zip(grid[:-1], grid[1:]):
        if f(hi) >= 0:
            return brentq(f, lo, hi)
    return 30.0


def breakeven_new_price(pt, age, p=None, horizon=None, sell=None, fc=None):
    """Highest price of a new `pt` (USD) at which replacing a gasoline car of `age` costs no more than keeping it."""
    p = dict(p or base_params())
    return brentq(lambda P: annual_cost_new(pt, p, horizon, P, sell) - annual_cost_gasoline(age, p, fc, horizon, sell), 1000, 200000)


def keep_or_replace(p=None, prices_jod=np.arange(14000, 24001, 250), sells=(0.0, 0.05, 0.10), horizon=None):
    """Age below which a new BEV or HEV is cheaper than keeping the gasoline car, by new-car price and selling cost."""
    p = dict(p or base_params())
    rows = []
    for pj in prices_jod:
        row = {"price_jod": pj}
        for s in sells:
            row[f"age_BEV_sell{s:.2f}"] = breakeven_age("BEV", pj * JOD_TO_USD, p, horizon, s)
        row["age_HEV_sell0.05"] = breakeven_age("HEV", pj * JOD_TO_USD, p, horizon, 0.05)
        row["age_BEV_fc8.5"] = breakeven_age("BEV", pj * JOD_TO_USD, p, horizon, 0.05, fc=8.5)
        rows.append(row)
    return pd.DataFrame(rows)


def switching_thresholds(p=None, ages=(10, 15, 20, 25), prices_jod=(14000, 22900), horizon=None):
    """For gasoline cars of given ages: annual cost of keeping them, the highest new-car price at which switching
    pays, and the annual distance above which a new BEV at given prices is cheaper (base selling cost)."""
    p = dict(p or base_params())
    rows = []
    for a in ages:
        row = {"age": a, "keep_usd_yr": annual_cost_gasoline(a, p, None, horizon),
               "keep_usd_yr_fc8.5": annual_cost_gasoline(a, p, 8.5, horizon)}
        for pt in ("BEV", "HEV"):
            for s in (0.0, 0.05, 0.10):
                row[f"max_price_{pt}_jod_sell{s:.2f}"] = breakeven_new_price(pt, a, p, horizon, s) / JOD_TO_USD
        row["max_price_BEV_jod_fc8.5"] = breakeven_new_price("BEV", a, p, horizon, None, 8.5) / JOD_TO_USD
        for pj in prices_jod:
            gap = lambda q: annual_cost_new("BEV", q, horizon, pj * JOD_TO_USD) - annual_cost_gasoline(a, q, None, horizon)
            row[f"new_BEV_{pj}_usd_yr"] = annual_cost_new("BEV", p, horizon, pj * JOD_TO_USD)
            try:
                row[f"breakeven_km_BEV_{pj}"] = brentq(lambda x: gap(dict(p, km_yr=x)), 500, 200000)
            except ValueError:
                row[f"breakeven_km_BEV_{pj}"] = 0.0 if gap(dict(p, km_yr=500)) < 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- buying a used car
def annual_cost_used(pt, age, p=None, horizon=10, sell=None):
    """Equivalent annual cost of buying a car of powertrain `pt` at `age` years, at the asking price of the
    depreciation curve V(age), keeping it `horizon` years and selling it, net of the selling cost.
    Repair and maintenance and the expected battery replacement follow the car's age (age + t); a battery
    replaced during ownership adds to the resale value as in Eq. (10). age = 0 is a new car."""
    p = dict(p or base_params())
    r, H, s = p["r"], int(horizon), _sell(p, sell)
    t = np.arange(1, H + 1, dtype=float)
    running = (costs.energy_cost(pt, p, t) + costs.repair_maintenance_cost(pt, p, age + t)
               + costs.major_event_cost(pt, p, age + t))
    credit = float((costs.major_event_cost(pt, p, age + t) * np.exp(-p[f"dep_{pt}"] * (H - t))).sum())
    sale = (1 - s) * (float(costs.resale_value(pt, p, age + H)) + credit)
    charger = p["charger_usd"] * (pt == "BEV") * (p["share_home"] > 0)
    pv = float(costs.resale_value(pt, p, age)) + charger + float((running / (1 + r) ** t).sum()) - sale / (1 + r) ** H
    return pv * crf(r, H)


def used_car_table(p=None, ages=range(0, 13), horizons=(5, 10, 15)):
    """Equivalent annual cost (USD/yr) of buying each powertrain at a given age and keeping it for each horizon."""
    p = dict(p or base_params())
    rows = []
    for H in horizons:
        for a in ages:
            row = {"horizon": H, "age_bought": a}
            for pt in POWERTRAINS:
                row[f"price_{pt}"] = float(costs.resale_value(pt, p, a))
                row[f"eac_{pt}"] = annual_cost_used(pt, a, p, H)
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- emissions
def ghg_table(p=None):
    p = dict(p or base_params())
    return pd.DataFrame({pt: lifecycle_ghg(pt, p) for pt in POWERTRAINS}).T


def ghg_grid_thresholds(p=None, footprints=(75, 100, 150)):
    """Grid intensity (kgCO2e per kWh generated) at which the BEV and the HEV emit the same, by battery footprint."""
    p = dict(p or base_params())
    rows = []
    for fp in footprints:
        for decline in (p["ef_grid_decline"], 0.0):
            q = dict(p, battery_kg_per_kwh=fp, ef_grid_decline=decline)
            gap = lambda e: lifecycle_ghg("BEV", dict(q, ef_grid=e))["total"] - lifecycle_ghg("HEV", q)["total"]
            rows.append({"battery_kg_per_kwh": fp, "grid_decline": decline, "threshold_ef_grid": brentq(gap, 0.0, 3.0),
                         "BEV_minus_HEV_t": gap(p["ef_grid"])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- grid scenarios, abatement cost
RE_2025 = 0.26                       # renewable share of electricity generation, 2025 (MEMR, Jordan Energy Sector Strategy 2025-2035)
GRID_SCENARIOS = {                   # renewable share knots (year, share); held constant after the last knot
    "JESS reference": [(2025, RE_2025), (2035, 0.40)],
    "JESS optimistic": [(2025, RE_2025), (2033, 0.50), (2035, 0.55)],
}


def grid_path(knots, p=None, first_year=2026, n=40):
    """Generation intensity by year (first year = year 1 of ownership), scaled with the non-renewable share."""
    p = dict(p or base_params())
    yrs = np.arange(first_year, first_year + n)
    ky, ks = zip(*knots)
    share = np.interp(yrs, ky, ks)            # constant outside the knots
    return p["ef_grid"] * (1 - share) / (1 - RE_2025)


def abatement_cost(alt, ref, p=None):
    """Cost of CO2e abatement, USD per tCO2e: (TCO_alt - TCO_ref) / (GHG_ref - GHG_alt); TCO discounted, emissions not."""
    p = dict(p or base_params())
    dc = float(tco(alt, p)) - float(tco(ref, p))
    de = lifecycle_ghg(ref, p)["total"] - lifecycle_ghg(alt, p)["total"]
    return dc / de, dc, de


def grid_scenario_table(p=None):
    p = dict(p or base_params())
    cases = {"Constant 2024 intensity": dict(p, ef_grid_decline=0.0),
             "Base case (-2% per year)": dict(p)}
    for name, knots in GRID_SCENARIOS.items():
        cases[name] = dict(p, grid_path=grid_path(knots, p))
    rows = []
    for name, q in cases.items():
        row = {"scenario": name}
        if q.get("grid_path") is not None:
            row["ef_grid_2035"] = float(q["grid_path"][2035 - 2026]); row["ef_grid_2040"] = float(q["grid_path"][2040 - 2026])
        else:
            row["ef_grid_2035"] = q["ef_grid"] * (1 - q["ef_grid_decline"]) ** (2035 - 2026)
            row["ef_grid_2040"] = q["ef_grid"] * (1 - q["ef_grid_decline"]) ** (2040 - 2026)
        for pt in POWERTRAINS:
            row[f"ghg_{pt}"] = lifecycle_ghg(pt, q)["total"]
        for alt, ref in (("HEV", "ICE"), ("BEV", "ICE"), ("BEV", "HEV")):
            row[f"abate_{alt}_vs_{ref}"] = abatement_cost(alt, ref, q)[0]
        rows.append(row)
    return pd.DataFrame(rows)


def premium_at_carbon_value(alt="BEV", ref="HEV", value=190.0, p=None):
    """Price premium of `alt` over `ref` (both from the base price) at which its abatement cost equals `value` USD/t."""
    p = dict(p or base_params())
    de = lifecycle_ghg(ref, p)["total"] - lifecycle_ghg(alt, p)["total"]
    f = lambda x: (float(tco(alt, dict(p, **{f"P_{alt}": p[f"P_{ref}"] + x}))) - float(tco(ref, p))) / de - value
    return brentq(f, -20000, 60000)


def second_owner_and_replacement(p=None, age_used=5, H_used=10, age_old=12, prices_jod=(14000, 22900)):
    """Emissions and abatement cost for (a) a buyer of a used car of age_used kept H_used years (use phase only;
    production attributed to the first owner) and (b) replacing a gasoline car of age_old with a new BEV that is
    then kept T years, if the old car is scrapped (upper bound of the avoided emissions)."""
    p = dict(p or base_params())
    out = {}
    t = np.arange(1, H_used + 1, dtype=float)
    fac = {pt: (p["ef_gas"] if pt != "BEV" else p["ef_grid"] / (1 - p["grid_loss"]) * (1 - p["ef_grid_decline"]) ** (t - 1))
           for pt in POWERTRAINS}
    use = {pt: float(np.sum(costs.energy_use(pt, p, t) * fac[pt])) / 1000 for pt in POWERTRAINS}
    ann = 1 / crf(p["r"], H_used)
    for ref in ("ICE", "HEV"):
        dc = (annual_cost_used("BEV", age_used, p, H_used) - annual_cost_used(ref, age_used, p, H_used)) * ann
        de = use[ref] - use["BEV"]
        out[f"used_{ref}"] = dict(dcost=dc, dghg=de, abate=dc / de)
    # (b) early replacement: keep the old car T years (fuel of a new ICEV) vs new BEV (production + use) over T years
    T = int(p["T"]); ann_T = 1 / crf(p["r"], T)
    keep_ghg = p["fc_ICE"] / 100 * p["km_yr"] * T * p["ef_gas"] / 1000
    bev_ghg = lifecycle_ghg("BEV", p)["total"]
    for pj in prices_jod:
        price = pj * JOD_TO_USD
        dc = (annual_cost_new("BEV", p, price=price) - annual_cost_gasoline(age_old, p)) * ann_T
        out[f"replace_{pj}"] = dict(dcost=dc, dghg=keep_ghg - bev_ghg, abate=dc / (keep_ghg - bev_ghg))
    out["use_used"] = use
    return out


# ------------------------------------------------------------------------------------------- gasoline price
def gasoline_prices():
    """Monthly official Octane-90 price in Jordan, fils per litre (first announcement of each month)."""
    g = pd.read_csv(DATA / "gasoline_prices.csv", parse_dates=["date"]).sort_values("date")
    return g.set_index("date").octane90_fils_per_litre.resample("MS").first().ffill()


def real_gasoline_prices(inflation_2026=0.02):
    """Monthly prices in 2026 prices, deflated with the annual consumer price index (2026 assumed +2%)."""
    m = gasoline_prices()
    cpi = pd.read_csv(DATA / "cpi_jordan.csv").set_index("year").cpi_2010_100
    cpi.loc[2026] = cpi.loc[2025] * (1 + inflation_2026)
    return m * cpi.loc[2026] / cpi.reindex(m.index.year).to_numpy()


def fit_gbm():
    """Annualised drift and volatility of a geometric Brownian motion fitted to the monthly nominal prices."""
    r = np.log(gasoline_prices()).diff().dropna()
    vol = r.std() * np.sqrt(12)
    return dict(drift=float(r.mean() * 12 + vol ** 2 / 2), volatility=float(vol), n_months=int(len(r) + 1))
