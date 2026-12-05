"""Reproduce every table and figure of the manuscript.

    python run_all.py            # full run (about 2 minutes)
    python run_all.py --quick    # smaller Monte Carlo / Sobol / permutation samples, for a fast check

Outputs are written to results/tables (CSV, JSON) and results/figures (PNG, PDF).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tco import JOD_TO_USD, POWERTRAINS, base_params, breakdown_table, register_table, tco
from tco import analysis, costs, depreciation, plots, repair_maintenance, survey, uncertainty

OUT = Path(__file__).parent / "results"
FIG, TAB = OUT / "figures", OUT / "tables"

INPUT_LABELS = {
    "p_gas_jod": "Gasoline price today", "gas_drift": "Gasoline price trend", "gas_path": "Gasoline price path (GBM)",
    "fc_ICE": "ICEV fuel use", "fc_HEV": "HEV fuel use", "ec_BEV": "BEV energy use",
    "p_home_jod": "Home charging tariff", "p_pub_jod": "Public charging price", "share_home": "Home-charging share",
    "elec_drift": "Electricity price trend", "charger_usd": "Home charger cost",
    "rm_base_jod": "Repair and maintenance level (survey)", "rm_ratio_HEV": "HEV repair and maintenance ratio",
    "rm_ratio_BEV": "BEV repair and maintenance ratio", "battery_cost_mult": "Battery replacement price",
    "eta_evb_yr": "Traction-battery life", "eta_hevb_km": "Hybrid-battery life", "rv0": "First-sale loss",
    "dep_ICE": "ICEV depreciation rate", "dep_HEV": "HEV depreciation rate", "dep_BEV": "BEV depreciation rate",
}


def main(quick=False):
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    p = base_params()
    P0 = p["P_ICE"]
    n_mc, n_sobol, n_boot, n_perm = (2000, 1024, 50, 2000) if quick else (20000, 16384, 300, 50000)

    register_table().to_csv(TAB / "parameter_register.csv", index=False)

    # ---- base case
    bt = breakdown_table(p)
    bt.to_csv(TAB / "base_case.csv")
    plots.fig_breakdown(bt, FIG / "fig_base_case")
    years = np.arange(1, p["T"] + 1.0)
    rows = []
    for pt in POWERTRAINS:
        en, rm = costs.energy_cost(pt, p, years), costs.repair_maintenance_cost(pt, p, years)
        bat = costs.major_event_cost(pt, p, years) * np.ones_like(years)
        credit = float(np.squeeze(costs.battery_resale_credit(pt, p, years, int(p["T"])))) if pt != "ICE" else 0.0
        rows.append({"powertrain": pt, "year": 0, "purchase": p[f"P_{pt}"] + (p["charger_usd"] if pt == "BEV" else 0),
                     "energy": 0, "repair_maintenance": 0, "battery_expected": 0, "resale": 0})
        for i, y in enumerate(years.astype(int)):
            rows.append({"powertrain": pt, "year": y, "purchase": 0, "energy": en[i], "repair_maintenance": rm[i],
                         "battery_expected": bat[i], "resale": -(float(costs.resale_value(pt, p, p["T"])) + credit) if y == p["T"] else 0})
    pd.DataFrame(rows).to_csv(TAB / "base_case_cash_flows.csv", index=False)
    pd.DataFrame({pt: costs.repair_maintenance_cost(pt, p, years) for pt in POWERTRAINS},
                 index=years.astype(int)).rename_axis("year").to_csv(TAB / "repair_maintenance_by_year.csv")

    # ---- repair and maintenance inputs: published ratios and the survey level
    ratios = pd.DataFrame([{"powertrain": k, "source": s, "ratio_to_ICEV": v}
                           for k, d in repair_maintenance.LITERATURE_RATIOS.items() for s, v in d.items()])
    ratios.to_csv(TAB / "repair_maintenance_ratios.csv", index=False)
    base_rm = {k: v for k, v in repair_maintenance.survey_base().items() if k != "ages"}
    base_rm.update(ratio_summary=repair_maintenance.ratio_summary(),
                   anchor=repair_maintenance.anchor(int(p["rm_profile"])))
    (TAB / "repair_maintenance_base.json").write_text(json.dumps(base_rm, indent=1, default=float))

    # ---- gasoline price history and calibration
    nominal, real = analysis.gasoline_prices(), analysis.real_gasoline_prices()
    gbm = analysis.fit_gbm()
    gas = dict(gbm, current_usd=p["p_gas_jod"] * JOD_TO_USD, real_min_usd=real.min() * JOD_TO_USD / 1000,
               real_min_month=str(real.idxmin().date()), real_max_usd=real.max() * JOD_TO_USD / 1000,
               real_max_month=str(real.idxmax().date()), real_mean_usd=real.mean() * JOD_TO_USD / 1000,
               share_of_months_below_current=float((real < p["p_gas_jod"] * 1000).mean()))
    (TAB / "gasoline_price_summary.json").write_text(json.dumps(gas, indent=1))
    plots.fig_gasoline_history(nominal, real, FIG / "fig_gasoline_history")

    # ---- depreciation
    fit = depreciation.fit()
    inference, by_model = depreciation.inference(n_perm=n_perm)
    by_model.to_csv(TAB / "depreciation_by_model.csv", index=False)
    (TAB / "depreciation_inference.json").write_text(json.dumps(inference, indent=1, default=float))
    plots.fig_depreciation(depreciation.load(), fit, by_model, inference["group"], FIG / "fig_depreciation")

    # ---- owner survey
    (TAB / "survey_analysis.json").write_text(json.dumps(survey.analyse(), indent=1, default=float))

    # ---- Monte Carlo and Sobol indices
    res, _ = uncertainty.monte_carlo(n_mc)
    summ = uncertainty.summary(res)
    summ.loc["P(BEV < HEV)", "mean"] = (res.BEV < res.HEV).mean()
    summ.to_csv(TAB / "monte_carlo.csv")
    plots.fig_monte_carlo(res, summ, FIG / "fig_monte_carlo")
    sob = uncertainty.sobol(n=n_sobol, n_boot=n_boot)
    for key, df in sob.items():
        df.to_csv(TAB / f"sobol_{key}.csv", index=False)
    plots.fig_sobol(sob, FIG / "fig_sobol", INPUT_LABELS)

    # ---- break-even prices against the gasoline price
    grid = np.round(np.arange(0.55, 1.46, 0.01), 3)                                   # JOD per litre
    premium = {pt: np.array([analysis.breakeven_price(pt, dict(p, p_gas_jod=g)) - P0 for g in grid]) for pt in ("HEV", "BEV")}
    cheap = dict(p, share_home=1.0, p_home_jod=0.108)
    dear = dict(p, share_home=0.5, p_pub_jod=0.25)
    band = [np.array([analysis.breakeven_price("BEV", dict(q, p_gas_jod=g)) - P0 for g in grid]) for q in (dear, cheap)]
    plots.fig_premium(grid * JOD_TO_USD, premium, band, gas["current_usd"], gas["real_mean_usd"], FIG / "fig_breakeven_gasoline")
    usd = [gas["real_min_usd"], 1.00, gas["real_mean_usd"], gas["current_usd"], gas["real_max_usd"], 1.75, 2.00]
    pd.DataFrame([{"gasoline_usd_l": g,
                   "HEV_vs_ICE": analysis.breakeven_price("HEV", dict(p, p_gas_jod=g / JOD_TO_USD)),
                   "BEV_vs_ICE": analysis.breakeven_price("BEV", dict(p, p_gas_jod=g / JOD_TO_USD)),
                   "BEV_vs_HEV": analysis.breakeven_price("BEV", dict(p, p_gas_jod=g / JOD_TO_USD), ref="HEV")}
                  for g in usd]).to_csv(TAB / "breakeven_prices.csv", index=False)

    # ---- distance, ownership period, discount rate, price level
    km = np.arange(5000, 30001, 1000)
    prem_km = {pt: np.array([analysis.breakeven_price(pt, dict(p, km_yr=v)) - P0 for v in km]) for pt in ("HEV", "BEV")}
    pd.DataFrame(prem_km, index=pd.Index(km, name="km_yr")).assign(
        BEV_vs_HEV=[analysis.breakeven_price("BEV", dict(p, km_yr=v), ref="HEV") - P0 for v in km]).to_csv(TAB / "breakeven_premium_by_distance.csv")
    plots.fig_distance(km, prem_km, FIG / "fig_breakeven_distance")
    rows = []
    for T in (5, 8, 10, 12, 15, 20):
        for r in (0.02, 0.05, 0.08):
            q = dict(p, T=T, r=r)
            rows.append({"T": T, "r": r, **{pt: float(tco(pt, q)) for pt in POWERTRAINS},
                         "BE_HEV_vs_ICE": analysis.breakeven_price("HEV", q), "BE_BEV_vs_ICE": analysis.breakeven_price("BEV", q),
                         "BE_BEV_vs_HEV": analysis.breakeven_price("BEV", q, ref="HEV")})
    pd.DataFrame(rows).to_csv(TAB / "ownership_period_discount_rate.csv", index=False)
    pd.DataFrame([{"price": P, **{pt: float(tco(pt, dict(p, P_ICE=P, P_HEV=P, P_BEV=P))) for pt in POWERTRAINS}}
                  for P in np.arange(14000, 45001, 1000)]).to_csv(TAB / "equal_price_sweep.csv", index=False)
    grid = []
    for T in range(5, 21):
        for P in np.arange(14000, 45001, 1000):
            q = dict(p, T=T, P_ICE=P, P_HEV=P, P_BEV=P)
            c = {pt: float(tco(pt, q)) for pt in POWERTRAINS}
            grid.append({"T": T, "price": P, **c, "HEV_minus_ICE": c["HEV"] - c["ICE"], "BEV_minus_HEV": c["BEV"] - c["HEV"],
                         "BEV_minus_ICE": c["BEV"] - c["ICE"]})
    grid = pd.DataFrame(grid)
    grid.to_csv(TAB / "price_lifetime_grid.csv", index=False)
    plots.fig_price_lifetime(grid, FIG / "fig_price_lifetime")

    # ---- thresholds at which the BEV and the HEV have the same TCO
    prices = ("P_ICE", "P_HEV", "P_BEV")
    thr = {"gasoline_usd_l": analysis.threshold("p_gas_jod", lo=0.05, hi=5.0) * JOD_TO_USD,
           "gasoline_usd_l_BEV_vs_ICE": analysis.threshold("p_gas_jod", "BEV", "ICE", lo=0.05, hi=5.0) * JOD_TO_USD,
           "km_yr": analysis.threshold("km_yr", lo=500, hi=80000),
           "dep_BEV": analysis.threshold("dep_BEV", lo=0.01, hi=0.40),
           "eta_evb_yr": analysis.threshold("eta_evb_yr", lo=2, hi=60),
           "equal_price_usd": analysis.threshold("P_BEV", lo=5000, hi=200000, also=prices),
           "electricity_usd_kwh": analysis.threshold("p_home_jod", p=dict(p, share_home=1.0), lo=0.01, hi=2.0) * JOD_TO_USD}
    thr["share_replaced_10yr_at_eta_threshold"] = float(costs.weibull_cdf(10, thr["eta_evb_yr"], p["beta_evb"]))
    (TAB / "thresholds_BEV_vs_HEV.json").write_text(json.dumps(thr, indent=1, default=float))

    # ---- one-at-a-time sensitivity, scenarios, charging, market case, owner-level risk
    tornados = {pair: analysis.tornado(*pair, p) for pair in (("BEV", "HEV"), ("HEV", "ICE"), ("BEV", "ICE"))}
    for (a, b), df in tornados.items():
        df.to_csv(TAB / f"one_at_a_time_{a}-{b}.csv", index=False)
    plots.fig_tornado({k: tornados[k] for k in (("BEV", "HEV"), ("HEV", "ICE"))}, FIG / "fig_one_at_a_time", INPUT_LABELS)
    analysis.scenarios(p).to_csv(TAB / "scenarios.csv")
    analysis.charging_cases(p).to_csv(TAB / "charging_cases.csv")
    analysis.market_case(p).to_csv(TAB / "market_case.csv", index=False)
    analysis.owner_risk(p).to_csv(TAB / "owner_repair_risk.csv", index=False)

    # ---- keep or replace an old gasoline car
    keep = analysis.keep_or_replace(p)
    keep.to_csv(TAB / "keep_or_replace.csv", index=False)
    analysis.switching_thresholds(p).to_csv(TAB / "switching_thresholds.csv", index=False)
    flows = {pj: analysis.keep_or_replace_flows(12, p, pj * JOD_TO_USD) for pj in (14000, 22900)}
    pd.concat([f.assign(bev_price_jod=pj) for pj, f in flows.items()]).to_csv(TAB / "keep_or_replace_flows_12yr.csv", index=False)
    plots.fig_keep_replace(flows, keep, p["r"], FIG / "fig_keep_or_replace")

    # ---- emissions
    analysis.used_car_table(p).to_csv(TAB / "used_car.csv", index=False)
    analysis.grid_scenario_table(p).to_csv(TAB / "ghg_grid_scenarios_abatement.csv", index=False)
    import json as _j
    _o = analysis.second_owner_and_replacement(p)
    _o["premium_at_190_BEV_HEV"] = analysis.premium_at_carbon_value("BEV", "HEV", 190, p) - analysis.premium_at_carbon_value("BEV", "HEV", 0, p)
    _o["premium_at_190_BEV_ICE"] = analysis.premium_at_carbon_value("BEV", "ICE", 190, p) - analysis.premium_at_carbon_value("BEV", "ICE", 0, p)
    (TAB / "abatement_used_replacement.json").write_text(_j.dumps(_o, indent=1, default=float))
    analysis.ghg_table(p).to_csv(TAB / "lifecycle_ghg.csv")
    analysis.ghg_grid_thresholds(p).to_csv(TAB / "ghg_grid_thresholds.csv", index=False)

    print(bt.round(0).to_string())
    print(summ.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="smaller samples for a fast check")
    main(parser.parse_args().quick)
