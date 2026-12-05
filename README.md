# tco-jordan

Total cost of ownership (TCO) of gasoline, hybrid and battery-electric cars in Jordan.

This repository contains the model, the data and the scripts that reproduce every table and figure of

> Altawabeyeh, S., Bani Salim, M., Manasrah, A. *Second owners gain most from electric cars: total cost of ownership of gasoline, hybrid and electric cars in Jordan.* Manuscript submitted for publication, 2026.

The model compares a gasoline car (ICEV), a full hybrid (HEV) and a battery-electric car (BEV) bought new at an equal price
(base case USD 20,000) and kept for fifteen years (base case; 5-20 years analysed). It reports the discounted TCO, break-even purchase prices, the uncertainty of the
comparison and life-cycle greenhouse gas emissions.

## Quick start

```bash
pip install -r requirements.txt
pytest                     # 19 checks against hand calculations (a few seconds)
python run_all.py          # all tables and figures -> results/ (about 2 minutes)
python run_all.py --quick  # the same with smaller samples, for a fast check
```

Python 3.10 or later. Results are deterministic: all random draws use fixed seeds.

```python
from tco import base_params, breakdown_table
from tco import analysis

p = base_params()                         # base-case inputs as a plain dict
print(breakdown_table(p).round(0))        # cost components, TCO and cost per km of the three cars
print(analysis.breakeven_price("BEV", p, ref="HEV"))   # price at which the BEV matches the HEV

p["km_yr"] = 25000                        # change any input and re-run
print(breakdown_table(p)["TCO"])
```

## The model

```
TCO = purchase price + home charger (BEV)
      + sum over years of (energy + repair and maintenance + major repair events) / (1 + r)^t
      - resale value / (1 + r)^T
```

| Cost | How it is modelled | Module |
|---|---|---|
| Energy | distance x consumption x price; gasoline price path as a geometric Brownian motion in the Monte Carlo analysis | `tco/costs.py` |
| Repair and maintenance | gasoline-car level from the owner survey (gasoline and hybrid owners pooled); age profile of Burnham et al. (2021) anchored to the survey ages; HEV and BEV as the median of published ratios to a gasoline car | `tco/repair_maintenance.py`, `tco/costs.py` |
| Major repair events | replacement of the high-voltage battery (hybrid battery, traction battery): Weibull first-failure probability x workshop price | `tco/costs.py`, `tco/workshop.py` |
| Resale value | exponential depreciation fitted to 1,116 used-car advertisements, with model-level inference; plus the written-down value of a battery replaced during ownership | `tco/depreciation.py`, `tco/costs.py` |

All inputs, with ranges, units and sources, are in one place: `tco/params.py`
(exported to `results/tables/parameter_register.csv`). Internal powertrain keys are `ICE`, `HEV`, `BEV`.
Money is in constant 2026 US dollars; inputs whose name ends in `_jod` are in Jordanian dinar
(0.709 JOD per USD).

## Repository layout

```
tco/
  params.py         parameter register (value, range, unit, role, basis, source)
  repair_maintenance.py  published repair-and-maintenance ratios, survey level and age profile
  workshop.py       battery replacement prices from a workshop in Jordan
  costs.py          cost sub-models
  core.py           TCO, cost breakdown, levelised cost of driving, life-cycle emissions
  depreciation.py   depreciation regression and model-level inference
  uncertainty.py    Monte Carlo simulation and Sobol sensitivity indices
  analysis.py       break-even prices, thresholds, one-at-a-time sensitivity, scenarios,
                    charging and market-price cases, battery replacement risk, keep-or-replace and used-car analyses, gasoline price calibration
  survey.py         analysis of the owner survey
  plots.py          figures
data/               input data (see data/README.md)
tests/              unit tests
run_all.py          reproduces results/
results/            tables (CSV, JSON) and figures (PNG, PDF) as used in the article
```

## Outputs and where they appear in the article

| File in `results/` | Article |
|---|---|
| `tables/base_case.csv`, `figures/fig_base_case` | Table 4, Fig. 3 |
| `tables/gasoline_price_summary.json`, `figures/fig_gasoline_history` | Section 3.3, Fig. 2 |
| `tables/depreciation_by_model.csv`, `tables/depreciation_inference.json`, `figures/fig_depreciation` | Table 5, Fig. 4, Supplementary S1 |
| `tables/breakeven_prices.csv`, `figures/fig_breakeven_gasoline` | Table 6, Fig. 5 |
| `tables/breakeven_premium_by_distance.csv`, `figures/fig_breakeven_distance` | Supplementary Fig. S3 |
| `tables/ownership_period_discount_rate.csv`, `tables/equal_price_sweep.csv`, `tables/price_lifetime_grid.csv`, `figures/fig_price_lifetime`, `tables/thresholds_BEV_vs_HEV.json`, `tables/charging_cases.csv` | Section 4.3, Fig. 6 |
| `tables/base_case_cash_flows.csv` | Supplementary S5 |
| `tables/market_case.csv` | Not in the paper (example of two model pairs at list prices) |
| `tables/monte_carlo.csv`, `figures/fig_monte_carlo` | Table 7, Fig. 7 |
| `tables/sobol_*.csv`, `figures/fig_sobol` | Section 4.5, Supplementary S4 |
| `tables/one_at_a_time_*.csv`, `figures/fig_one_at_a_time` | Fig. 8 |
| `tables/scenarios.csv` | Table 8 |
| `tables/owner_repair_risk.csv` | Section 4.5 |
| `tables/repair_maintenance_ratios.csv`, `tables/repair_maintenance_base.json`, `tables/repair_maintenance_by_year.csv` | Section 3.4, Table 2 |
| `tables/keep_or_replace.csv`, `tables/switching_thresholds.csv`, `tables/keep_or_replace_flows_12yr.csv`, `figures/fig_keep_or_replace` | Table 9, Fig. 9, Supplementary S5 |
| `tables/used_car.csv` | Table 10, Supplementary Table S10 |
| `tables/lifecycle_ghg.csv`, `tables/ghg_grid_thresholds.csv` | Table 11 |
| `tables/ghg_grid_scenarios_abatement.csv`, `tables/abatement_used_replacement.json` | Table 12 and Section 4.7 (grid scenarios of the Jordan Energy Sector Strategy 2025–2035, cost of abatement) |
| `tables/sobol_*.csv` (first-order indices summed by input group) | Table 13 |
| `tables/survey_analysis.json` | Section 3.4, Supplementary S2 |
| `tables/parameter_register.csv` | Table 1, Supplementary S3 |

## Using the model for another market

Replace the entries of `tco/params.py` (prices, tariffs, fees, energy use), the published ratios and the survey level in
`tco/repair_maintenance.py`, the battery prices in `tco/workshop.py` and the files in `data/`, then run `python run_all.py`. The depreciation rates are
re-estimated from `data/used_car_adverts.csv` when the package is imported.

## Scope and limits

The model takes the perspective of a cash buyer of a new car with typical owner maintenance. Insurance,
the annual licence fee, accidents and warranties are not included. The repair-and-maintenance level rests on a small owner survey
and its age profile and powertrain ratios on studies from other countries; battery prices come from one
workshop; depreciation is estimated from asking prices in one cross-section. See the article for a full discussion.

## Licence and citation

Code: MIT licence (see `LICENSE`). If you use the model or the data, please cite the article (see `CITATION.cff`).
