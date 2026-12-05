"""Analysis of the owner survey (data/survey_respondents.csv, data/survey_repairs.csv).

The survey is used to check two modelling choices: (i) minor repairs of parts common to all powertrains
cost the same for the three powertrains, and (ii) the level of maintenance spending implied by the
workshop schedule against what owners report.  Needs scipy and statsmodels.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
PT = {"Gasoline": "ICEV", "Hybrid": "HEV", "Electric": "BEV"}
ORDER = ["ICEV", "HEV", "BEV"]
# Repairs of parts that all powertrains share
COMMON_CATEGORIES = {"Battery (12V/starter)", "Tires", "Suspension/steering", "Body/paint"}
COMMON_ITEMS = re.compile(r"light|headlight|AC condenser|AC system|Heater core|wiper|washer", re.I)


def _is_common(r):
    if r.component_category in COMMON_CATEGORIES:
        return True
    item = r.repair_item_EN if isinstance(r.repair_item_EN, str) else ""
    return bool(COMMON_ITEMS.search(item)) and "alternator" not in item.lower()


def load():
    D = pd.read_csv(DATA / "survey_respondents.csv")
    L = pd.read_csv(DATA / "survey_repairs.csv")
    D = D[D.include_in_analysis != "No"].copy()                         # one respondent without a vehicle
    D["pt"] = D.powertrain.map(PT)
    D["age"] = D.vehicle_age_years
    price_ok = D.include_in_analysis == "Yes"                           # "Review" = implausible price or no age
    D["ln_price"] = np.where(price_ok & (D.purchase_price_JOD > 0), np.log(D.purchase_price_JOD), np.nan)
    L["common"] = L.apply(_is_common, axis=1)
    L["pt"] = L.powertrain.map(PT)
    L = L.merge(D[["respondent_id", "age", "ln_price"]], on="respondent_id", how="inner")
    return D, L


def analyse(n_perm=20000, seed=0):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from scipy import stats

    D, L = load()
    out = {"n": D.groupby("pt").size().to_dict(), "n_total": int(len(D)), "median_age": D.groupby("pt").age.median().to_dict()}

    # 1. number of common-part repairs per respondent
    D["n_common"] = D.respondent_id.map(L[L.common].groupby("respondent_id").size()).fillna(0).astype(int)
    D["any_common"] = (D.n_common > 0).astype(int)
    chi2 = lambda y: stats.chi2_contingency(pd.crosstab(D.pt.to_numpy(), y))[0]
    rng = np.random.default_rng(seed)
    obs = chi2(D.any_common.to_numpy())
    out["share_any_common"] = D.groupby("pt").any_common.mean().to_dict()
    out["p_any_common_permutation"] = float(np.mean([chi2(rng.permutation(D.any_common.to_numpy())) >= obs - 1e-12
                                                     for _ in range(n_perm)]))
    d = D.dropna(subset=["age"])
    m0 = smf.glm("n_common ~ age", d, family=sm.families.Poisson()).fit()
    m1 = smf.glm("n_common ~ age + C(pt, Treatment('ICEV'))", d, family=sm.families.Poisson()).fit()
    out["poisson_n"] = int(len(d))
    out["p_count_powertrain_LR"] = float(stats.chi2.sf(2 * (m1.llf - m0.llf), 2))
    for k in ("HEV", "BEV"):
        name = f"C(pt, Treatment('ICEV'))[T.{k}]"
        out[f"rate_ratio_{k}"] = float(np.exp(m1.params[name]))
        out[f"p_rate_ratio_{k}"] = float(m1.pvalues[name])
    out["poisson_dispersion"] = float(m1.pearson_chi2 / m1.df_resid)

    # 2. cost per common-part repair
    I = L[L.common & (L.cost_JOD > 0) & (L.frequency == "One-off")].copy()
    out["n_cost_items"] = int(len(I))
    out["median_cost_jod"] = I.groupby("pt").cost_JOD.median().to_dict()
    out["p_cost_kruskal"] = float(stats.kruskal(*[I.cost_JOD[I.pt == k] for k in ORDER if (I.pt == k).any()]).pvalue)
    J = I.dropna(subset=["age", "ln_price"]).assign(ln_cost=lambda x: np.log(x.cost_JOD))
    reg = smf.ols("ln_cost ~ age + ln_price + C(pt, Treatment('ICEV'))", J).fit(cov_type="HC3")
    terms = [t for t in reg.params.index if t.startswith("C(pt")]
    out["n_cost_regression"] = int(len(J))
    out["p_cost_powertrain_wald"] = float(reg.wald_test(", ".join(f"{t} = 0" for t in terms), scalar=True).pvalue)
    out["cost_price_elasticity"] = float(reg.params["ln_price"])
    out["p_cost_price"] = float(reg.pvalues["ln_price"])
    out["p_cost_age"] = float(reg.pvalues["age"])

    # 3. total annual maintenance and repair spending (band mid-points)
    S = D.dropna(subset=["maint_band_mid_JOD"])
    out["median_annual_spend_jod"] = S.groupby("pt").maint_band_mid_JOD.median().to_dict()
    out["mean_annual_spend_jod"] = S.groupby("pt").maint_band_mid_JOD.mean().to_dict()
    out["p_spend_kruskal"] = float(stats.kruskal(*[S.maint_band_mid_JOD[S.pt == k] for k in ORDER]).pvalue)
    out["p_spend_BEV_vs_rest"] = float(stats.mannwhitneyu(S.maint_band_mid_JOD[S.pt == "BEV"], S.maint_band_mid_JOD[S.pt != "BEV"]).pvalue)
    adj = smf.ols("np.log(maint_band_mid_JOD + 25) ~ age + C(pt, Treatment('ICEV'))", S.dropna(subset=["age"])).fit(cov_type="HC3")
    out["p_spend_BEV_age_adjusted"] = float(adj.pvalues["C(pt, Treatment('ICEV'))[T.BEV]"])
    out["p_spend_HEV_age_adjusted"] = float(adj.pvalues["C(pt, Treatment('ICEV'))[T.HEV]"])
    return out
