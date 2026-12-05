"""Total cost of ownership (manuscript Eq. 1), levelised cost of driving (Eq. 2) and life-cycle emissions (Eq. 11).

    TCO_k = P_k + C_k^charger + sum_{t=1..T} (E + RM + B)_{k,t} / (1 + r)^t - S_{k,T} / (1 + r)^T

Insurance and the annual licence fee are not included (see the manuscript, Section 3.1).  All values are in constant 2026 US dollars.
"""
import numpy as np
import pandas as pd

from .params import POWERTRAINS
from . import costs

COMPONENTS = ["purchase", "charger", "energy", "repair_maintenance", "major_events", "resale"]


def _columns(p):
    """Reshape sampled parameters (N,) to (N, 1) so that they broadcast against the years (T,).
    The gasoline price path already has one column per year."""
    return {k: (v[:, None] if isinstance(v, np.ndarray) and v.ndim == 1 and k != "gas_path" else v) for k, v in p.items()}


def tco_breakdown(pt, p):
    """Present value of each cost component and the TCO of powertrain `pt` (scalars, or arrays of length N)."""
    q = _columns(p)
    T = int(p["T"])
    years = np.arange(1, T + 1, dtype=float)
    disc = 1.0 / (1 + q["r"]) ** years
    one = np.ones_like(np.asarray(q[f"dep_{pt}"], dtype=float))          # shape () or (N, 1)

    out = {"purchase": q[f"P_{pt}"] * one}
    has_charger = (pt == "BEV") * (np.asarray(q["share_home"]) > 0)
    out["charger"] = q["charger_usd"] * has_charger * one
    for name, fn in (("energy", costs.energy_cost),
                     ("repair_maintenance", costs.repair_maintenance_cost), ("major_events", costs.major_event_cost)):
        out[name] = (fn(pt, q, years) * disc).sum(axis=-1, keepdims=True) * one
    out["resale"] = -(costs.resale_value(pt, q, T) + costs.battery_resale_credit(pt, q, years, T)) / (1 + q["r"]) ** T * one
    out = {k: np.squeeze(v) for k, v in out.items()}
    out["TCO"] = sum(out[c] for c in COMPONENTS)
    out["LCOD"] = out["TCO"] / float((p["km_yr"] * disc).sum())           # USD per discounted km
    return out


def tco(pt, p):
    return tco_breakdown(pt, p)["TCO"]


def breakdown_table(p):
    """Cost components, TCO and LCOD of the three powertrains (rows) as a DataFrame."""
    return pd.DataFrame({pt: tco_breakdown(pt, p) for pt in POWERTRAINS}).T.astype(float)


def lifecycle_ghg(pt, p):
    """Life-cycle greenhouse gas emissions over the ownership period, tCO2e (production + use phase)."""
    years = np.arange(1, int(p["T"]) + 1, dtype=float)
    use = costs.energy_use(pt, p, years)
    if pt == "BEV":
        if p.get("grid_path") is not None:                   # generation intensity by year (scenario), kgCO2e/kWh
            factor = np.asarray(p["grid_path"], dtype=float)[: len(years)] / (1 - p["grid_loss"])
        else:
            factor = p["ef_grid"] / (1 - p["grid_loss"]) * (1 - p["ef_grid_decline"]) ** (years - 1)
        production = p["prod_BEV_glider"] + p["battery_kwh"] * p["battery_kg_per_kwh"] / 1000
    else:
        factor = p["ef_gas"]
        production = p[f"prod_{pt}"]
    use_t = float(np.sum(use * factor)) / 1000
    km = p["km_yr"] * len(years)
    return dict(production=production, use=use_t, total=production + use_t, g_per_km=(production + use_t) * 1e6 / km)
