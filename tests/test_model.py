"""Checks of the model against hand calculations.  Run with `pytest` from the repository root."""
import numpy as np
import pytest

from tco import JOD_TO_USD, POWERTRAINS, base_params, tco, tco_breakdown, uncertain_params
from tco import analysis, costs, depreciation, repair_maintenance, uncertainty
from tco.core import COMPONENTS, lifecycle_ghg
from tco.params import REGISTER, weibull_scale

YEARS = np.arange(1, 11, dtype=float)


def present_value(r, flows):
    return sum(f / (1 + r) ** t for t, f in enumerate(flows, start=1))


def test_energy_cost_by_hand():
    p = dict(base_params(), T=10)
    gasoline = [p["fc_ICE"] / 100 * p["km_yr"] * p["p_gas_jod"] * JOD_TO_USD] * 10
    assert np.isclose(tco_breakdown("ICE", p)["energy"], present_value(p["r"], gasoline))
    price = (0.8 * p["p_home_jod"] + 0.2 * p["p_pub_jod"]) * JOD_TO_USD
    electricity = [p["ec_BEV"] / 100 * p["km_yr"] * price] * 10
    assert np.isclose(tco_breakdown("BEV", p)["energy"], present_value(p["r"], electricity))


def test_price_trend_applies_from_the_first_year():
    p = dict(base_params(), gas_drift=0.02)
    assert np.allclose(costs.gasoline_price(p, YEARS), p["p_gas_jod"] * JOD_TO_USD * 1.02 ** YEARS)


def test_burnham_repair_coefficients():
    a = repair_maintenance.burnham_repair_coefficient(np.arange(1, 9))
    assert np.allclose(a, [0, 0, 0.00333, 0.010, 0.0167, 0.02003, 0.02336, 0.02669])


def test_repair_maintenance_reproduces_the_survey_mean_at_the_survey_ages():
    p = base_params()
    ages = np.array(repair_maintenance.survey_base()["ages"])
    for kind in (0, 1, 2):
        q = dict(p, rm_profile=kind)
        assert np.isclose(costs.repair_maintenance_cost("ICE", q, ages).mean(), p["rm_base_jod"] * JOD_TO_USD)


def test_repair_maintenance_by_hand():
    p = base_params()
    s = 0.101 + 0.0167 * np.exp(0.00002 * 20000)                       # Burnham profile in year 5
    expected = p["rm_ratio_BEV"] * p["rm_base_jod"] * JOD_TO_USD * s / repair_maintenance.anchor(0)
    assert np.isclose(costs.repair_maintenance_cost("BEV", p, np.array([5.0]))[0], expected)
    flat = dict(p, rm_profile=1, km_yr=25000)                           # flat profile, +10,000 km
    assert np.allclose(costs.repair_maintenance_cost("HEV", flat, YEARS),
                       p["rm_ratio_HEV"] * p["rm_base_jod"] * JOD_TO_USD * np.exp(0.07))


def test_ratios_are_medians_of_the_literature():
    p = base_params()
    for k in ("HEV", "BEV"):
        v = list(repair_maintenance.LITERATURE_RATIOS[k].values())
        assert np.isclose(p[f"rm_ratio_{k}"], np.median(v))
        assert REGISTER[f"rm_ratio_{k}"].low == min(v) and REGISTER[f"rm_ratio_{k}"].high == max(v)


def test_battery_events_by_hand():
    eta = weibull_scale(10, 0.05, 3.5)                      # 5% failed by year 10
    assert np.isclose(costs.weibull_cdf(10, eta, 3.5), 0.05)
    p = base_params()
    assert np.isclose(costs.failure_probability("BEV", p, 10), 0.05)
    assert costs.failure_probability("ICE", p, 10) == 0
    assert np.isclose(costs.failure_probability("HEV", dict(p, km_yr=175e3 * 1.609344 / 10), 10), 0.5)
    # expected cost = sum over years of P(first failure in the year) x mid-point price
    assert np.isclose(costs.major_event_cost("BEV", p, YEARS).sum(), 0.05 * 5000 * JOD_TO_USD)
    assert np.allclose(costs.major_event_cost("ICE", p, YEARS), 0)
    assert np.isclose(costs.battery_cost_usd("HEV", dict(p, battery_cost_mult=1.2)), 1.2 * 1950 * JOD_TO_USD)


def test_resale_by_hand():
    p = dict(base_params(), T=10)
    resale = p["P_HEV"] * np.exp(-p["dep_HEV"] * 10) / 1.05 ** 10
    assert np.isclose(tco_breakdown("HEV", p)["resale"],
                      -(resale + costs.battery_resale_credit("HEV", p, YEARS, 10)[0] / 1.05 ** 10))


def test_components_sum_to_tco():
    p = dict(base_params(), T=10)
    for pt in POWERTRAINS:
        b = tco_breakdown(pt, p)
        assert np.isclose(sum(b[c] for c in COMPONENTS), b["TCO"])
        assert np.isclose(b["LCOD"], b["TCO"] / present_value(p["r"], [p["km_yr"]] * 10))


def test_breakeven_price_is_the_root():
    p = base_params()
    for alt, ref in (("HEV", "ICE"), ("BEV", "ICE"), ("BEV", "HEV")):
        price = analysis.breakeven_price(alt, p, ref)
        assert np.isclose(tco(alt, dict(p, **{f"P_{alt}": price})), tco(ref, p))


def test_threshold_is_the_root():
    p = base_params()
    g = analysis.threshold("p_gas_jod", lo=0.05, hi=5.0)
    assert np.isclose(tco("BEV", dict(p, p_gas_jod=g)), tco("HEV", dict(p, p_gas_jod=g)), atol=1e-3)


def test_gasoline_price_does_not_change_the_bev():
    p = base_params()
    assert np.isclose(tco("BEV", dict(p, p_gas_jod=0.5)), tco("BEV", dict(p, p_gas_jod=1.5)))


def test_no_home_charger_without_home_charging():
    assert tco_breakdown("BEV", dict(base_params(), share_home=0.0))["charger"] == 0


def test_vectorised_model_matches_scalar_model():
    q = uncertainty.sample(40, seed=1)
    for pt in POWERTRAINS:
        vector = tco(pt, q)
        for i in (0, 17, 39):
            row = {k: (v[i] if isinstance(v, np.ndarray) else v) for k, v in q.items()}
            assert np.isclose(vector[i], tco(pt, row))


def test_sampling_respects_ranges_and_price_path_has_mean_one():
    q = uncertainty.sample(50000, seed=3)
    for k in uncertain_params():
        assert q[k].min() >= REGISTER[k].low - 1e-12 and q[k].max() <= REGISTER[k].high + 1e-12
    assert np.allclose(q["gas_path"].mean(axis=0), 1.0, atol=0.01)
    assert "p_gas_jod" not in uncertain_params()             # today's price is known


def test_owner_risk_is_consistent_with_the_tco():
    p = dict(base_params(), T=10)
    risk = analysis.owner_risk(p, horizons=(10,)).set_index("powertrain")
    for pt in ("HEV", "BEV"):
        assert np.isclose(risk.loc[pt, "expected_cost"], tco_breakdown(pt, p)["major_events"])


def test_sobol_indices_of_an_additive_difference():
    indices = uncertainty.sobol(pairs=(("HEV", "ICE"),), n=2048, n_boot=10)["HEV-ICE"]
    assert 0.85 < indices.S1.sum() < 1.15
    assert indices.ST.min() > -0.01


def test_depreciation_fit_matches_statsmodels():
    smf = pytest.importorskip("statsmodels.formula.api")
    d = depreciation.load()
    m = smf.ols("ln_price ~ C(model) + age_years:C(powertrain) - 1", d).fit()
    for k in POWERTRAINS:
        assert np.isclose(depreciation.fit()[k]["delta"], -m.params[f"age_years:C(powertrain)[{k}]"])
        assert np.isclose(REGISTER[f"dep_{k}"].value, depreciation.fit()[k]["delta"])


def test_gbm_calibration():
    g = analysis.fit_gbm()
    assert np.isclose(g["volatility"], REGISTER["gas_vol"].value, atol=0.001)
    assert g["n_months"] == 169


def test_keep_or_replace_is_consistent_with_the_tco():
    p = dict(base_params(), sell_cost=0.0, T=10)
    # without a selling cost, keeping a car of age zero is the same as buying a new ICEV
    assert np.isclose(analysis.annual_cost_gasoline(0, p), analysis.annual_cost_new("ICE", p))
    # annual cost of a new car = TCO x capital recovery factor
    crf = 0.05 / (1 - 1.05 ** -10)
    assert np.isclose(analysis.annual_cost_new("BEV", p), tco("BEV", p) * crf)
    # break-even age and break-even price are roots, with the base selling cost
    q = dict(base_params(), T=10)
    a = analysis.breakeven_age("BEV", 20000, q)
    assert np.isclose(analysis.annual_cost_new("BEV", q, price=20000), analysis.annual_cost_gasoline(a, q), rtol=1e-6)
    P = analysis.breakeven_new_price("BEV", 15, q)
    assert np.isclose(analysis.annual_cost_new("BEV", q, price=P), analysis.annual_cost_gasoline(15, q), rtol=1e-6)
    # cash flows reproduce the annual costs
    f = analysis.keep_or_replace_flows(12, q, 20000)
    disc = 1.05 ** -f.year
    assert np.isclose((f.keep * disc).sum() * crf, analysis.annual_cost_gasoline(12, q))
    assert np.isclose((f.new_BEV * disc).sum() * crf, analysis.annual_cost_new("BEV", q, price=20000))


def test_battery_resale_credit():
    p = base_params()
    years = np.arange(1, 16, dtype=float)
    expected = sum(costs.major_event_cost("BEV", p, np.array([j]))[0] * np.exp(-p["dep_BEV"] * (15 - j)) for j in years)
    assert np.isclose(costs.battery_resale_credit("BEV", p, years, 15)[0], expected)
    assert costs.battery_resale_credit("ICE", p, years, 15)[0] == 0
    b = tco_breakdown("BEV", p)
    assert np.isclose(b["resale"], -(costs.resale_value("BEV", p, 15) + expected) / 1.05 ** 15)


def test_used_car_at_age_zero_equals_a_new_car():
    p = base_params()
    for pt in ("ICE", "HEV", "BEV"):
        assert np.isclose(analysis.annual_cost_used(pt, 0, p, 10), analysis.annual_cost_new(pt, p, 10), rtol=1e-9)


def test_grid_scenarios_and_abatement():
    from tco import analysis as A
    p = base_params()
    g = A.grid_scenario_table(p).set_index("scenario")
    assert g.loc["JESS optimistic", "ghg_BEV"] < g.loc["JESS reference", "ghg_BEV"] < g.loc["Constant 2024 intensity", "ghg_BEV"]
    # a constant grid path reproduces the no-decline case
    q = dict(p, grid_path=np.full(40, p["ef_grid"]))
    assert abs(lifecycle_ghg("BEV", q)["total"] - lifecycle_ghg("BEV", dict(p, ef_grid_decline=0.0))["total"]) < 1e-9
    # abatement cost is zero at the break-even premium
    x = A.premium_at_carbon_value("BEV", "HEV", 0.0, p)
    assert abs(x - A.breakeven_price("BEV", p, ref="HEV") + p["P_HEV"]) < 5
