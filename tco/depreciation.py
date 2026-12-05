"""Depreciation rates estimated from used-car advertisements (data/used_car_adverts.csv).

Model (manuscript Eq. 9):  ln(price_im) = alpha_m - delta_k * age_im + e_im
with one intercept per car model m and one depreciation rate per powertrain k, fitted by ordinary least
squares to listings of cars up to AGE_MAX years old.  `fit()` needs only numpy and pandas and is used by
the parameter register; `inference()` adds the model-level tests reported in the paper and its
Supplementary Material (needs scipy and statsmodels).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "used_car_adverts.csv"
AGE_MAX = 15
POWERTRAINS = ("ICE", "HEV", "BEV")


def load(age_max=AGE_MAX):
    d = pd.read_csv(DATA)
    if age_max is not None:
        d = d[d.age_years <= age_max]
    d = d.reset_index(drop=True)
    d["ln_price"] = np.log(d.price_jod)
    return d


def _design(d):
    """Model dummies followed by one age column per powertrain."""
    models = sorted(d.model.unique())
    X = np.column_stack([(d.model == m).to_numpy(float) for m in models]
                        + [(d.powertrain == k).to_numpy(float) * d.age_years.to_numpy(float) for k in POWERTRAINS])
    return X, models


def pooled_rates(d):
    """Pooled depreciation rate of each powertrain (model fixed effects)."""
    X, models = _design(d)
    beta, *_ = np.linalg.lstsq(X, d.ln_price.to_numpy(), rcond=None)
    resid = d.ln_price.to_numpy() - X @ beta
    rates = {k: float(-beta[len(models) + i]) for i, k in enumerate(POWERTRAINS)}
    intercepts = dict(zip(models, np.exp(beta[:len(models)])))
    return rates, intercepts, resid


def model_rates(d):
    """Depreciation rate of each car model, fitted separately (ln price on age)."""
    rows = []
    for (k, m), g in d.groupby(["powertrain", "model"]):
        slope, _ = np.polyfit(g.age_years, g.ln_price, 1)
        rows.append(dict(powertrain=k, model=m, n=len(g), age_min=int(g.age_years.min()),
                         age_max=int(g.age_years.max()), delta=-slope))
    return pd.DataFrame(rows)


@lru_cache(maxsize=None)
def fit(age_max=AGE_MAX):
    """Pooled rate, spread of the single-model rates and sample size for each powertrain.

    `low` and `high` are the pooled rate minus and plus one standard deviation of the single-model rates of
    the same powertrain; they bound the (symmetric) range used in the uncertainty analysis.
    """
    d = load(age_max)
    rates, intercepts, resid = pooled_rates(d)
    by_model = model_rates(d)
    out = {}
    for k in POWERTRAINS:
        s = by_model[by_model.powertrain == k]
        sd = float(s.delta.std(ddof=1))
        out[k] = dict(delta=rates[k], low=rates[k] - sd, high=rates[k] + sd, sd_models=sd,
                      min_model=float(s.delta.min()), max_model=float(s.delta.max()),
                      n_listings=int((d.powertrain == k).sum()), n_models=len(s))
    out["residual_sd"] = float(np.sqrt(resid @ resid / (len(d) - len(intercepts) - len(POWERTRAINS))))
    out["age_zero_price_jod"] = {m: float(v) for m, v in intercepts.items()}
    return out


# ---------------------------------------------------------------------------------------------- inference
def _cluster_t(X, y, c, cluster, G):
    """Estimate c'beta and its cluster-robust (CR1) standard error."""
    XtXi = np.linalg.pinv(X.T @ X)
    beta = XtXi @ X.T @ y
    e = y - X @ beta
    meat = sum(np.outer(X[cluster == g].T @ e[cluster == g], X[cluster == g].T @ e[cluster == g]) for g in range(G))
    V = XtXi @ meat @ XtXi * (G / (G - 1)) * ((len(y) - 1) / (len(y) - X.shape[1]))
    return float(c @ beta), float(np.sqrt(c @ V @ c))


def _wild_cluster_p(d, a, b, n_boot=3000, seed=1):
    """Wild cluster bootstrap p-value (null imposed, Webb six-point weights, models as clusters) for
    H0: delta_a = delta_b (Cameron et al., 2008; Webb, 2014)."""
    y = d.ln_price.to_numpy()
    Xu, models = _design(d)
    nm = len(models)
    cluster = pd.factorize(d.model)[0]
    G = cluster.max() + 1
    c = np.zeros(Xu.shape[1]); c[nm + POWERTRAINS.index(a)] = -1; c[nm + POWERTRAINS.index(b)] = 1
    est, se = _cluster_t(Xu, y, c, cluster, G)
    t0 = est / se
    keep = [i for i in range(Xu.shape[1]) if i not in (nm + POWERTRAINS.index(a), nm + POWERTRAINS.index(b))]
    Xr = np.column_stack([Xu[:, keep], Xu[:, nm + POWERTRAINS.index(a)] + Xu[:, nm + POWERTRAINS.index(b)]])
    fitted = Xr @ (np.linalg.pinv(Xr.T @ Xr) @ Xr.T @ y)
    resid = y - fitted
    rng = np.random.default_rng(seed)
    webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
    t = np.empty(n_boot)
    for i in range(n_boot):
        e_, s_ = _cluster_t(Xu, fitted + resid * rng.choice(webb, G)[cluster], c, cluster, G)
        t[i] = e_ / s_
    return float(np.mean(np.abs(t) >= abs(t0)))


def inference(age_max=AGE_MAX, n_perm=50000, seed=0):
    """Model-level inference on the differences in depreciation rate between powertrains.

    The 13 car models, not the listings, are the units of observation.  Returns a dict with the mean of the
    model rates per powertrain (t-interval), a permutation test of each pairwise difference (primary test),
    Welch and wild-cluster-bootstrap tests and the listing-level Wald test (for comparison), and robustness
    checks of the pooled rates.
    """
    import statsmodels.formula.api as smf
    from scipy import stats

    d = load(age_max)
    S = model_rates(d)
    # standard error of each model rate (heteroskedasticity-robust), for the forest plot
    S["se"] = [smf.ols("ln_price ~ age_years", d[d.model == m]).fit(cov_type="HC3").bse["age_years"] for m in S.model]
    out = {"n_listings": d.groupby("powertrain").size().to_dict(), "n_listings_total": int(len(d)),
           "n_all_ages": int(len(load(None))), "max_age_all": int(load(None).age_years.max())}

    group = {}
    for k in POWERTRAINS:
        x = S.delta[S.powertrain == k]
        half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        group[k] = dict(models=len(x), mean=x.mean(), lo=x.mean() - half, hi=x.mean() + half, min=x.min(), max=x.max())
    out["group"] = group

    pooled = smf.ols("ln_price ~ C(model) + age_years:C(powertrain) - 1", d).fit(cov_type="HC3")
    out["pooled"] = {k: dict(delta=-pooled.params[f"age_years:C(powertrain)[{k}]"],
                             se=pooled.bse[f"age_years:C(powertrain)[{k}]"]) for k in POWERTRAINS}
    fe_only = smf.ols("ln_price ~ C(model) - 1", d).fit()
    out["within_r2"] = 1 - pooled.ssr / fe_only.ssr
    out["residual_sd"] = float(np.sqrt(pooled.scale))

    rng = np.random.default_rng(seed)
    labels, rates = S.powertrain.to_numpy(), S.delta.to_numpy()
    tests = {}
    for a, b in (("HEV", "ICE"), ("BEV", "ICE"), ("BEV", "HEV")):
        obs = rates[labels == a].mean() - rates[labels == b].mean()
        perm = np.empty(n_perm)
        for i in range(n_perm):
            l = rng.permutation(labels)
            perm[i] = rates[l == a].mean() - rates[l == b].mean()
        wald = pooled.t_test(f"age_years:C(powertrain)[{b}] - age_years:C(powertrain)[{a}] = 0")
        tests[f"{a}-{b}"] = dict(
            diff_model_means=obs,
            p_permutation=float(np.mean(np.abs(perm) >= abs(obs) - 1e-12)),
            p_welch=float(stats.ttest_ind(rates[labels == a], rates[labels == b], equal_var=False).pvalue),
            p_wild_cluster=_wild_cluster_p(d, b, a),
            p_listing_wald=float(np.squeeze(wald.pvalue)))
    out["tests"] = tests

    # robustness of the pooled rates
    full = load(None)
    luxury = ["Mercedes-Benz E200", "Tesla Model S", "Tesla Model X"]
    samples = {"base (age <= 15)": d, "without luxury models": d[~d.model.isin(luxury)],
               "age <= 12": full[full.age_years <= 12], "all ages": full,
               "ages 3-12": d[(d.age_years >= 3) & (d.age_years <= 12)],
               "duplicates removed": d.drop_duplicates(["model", "age_years", "price_jod"])}
    out["robustness"] = {name: dict(n=int(len(s)), **pooled_rates(s)[0]) for name, s in samples.items()}
    out["duplicate_share"] = (d.duplicated(["model", "age_years", "price_jod"], keep=False)
                              .groupby(d.powertrain).mean().to_dict())
    loo = {"HEV-ICE": [], "BEV-ICE": [], "BEV-HEV": []}
    for m in d.model.unique():
        r = pooled_rates(d[d.model != m])[0]
        for key in loo:
            a, b = key.split("-")
            loo[key].append(r[a] - r[b])
    out["leave_one_model_out"] = {key: [min(v), max(v)] for key, v in loo.items()}
    out["age"] = d.groupby("powertrain").age_years.describe()[["min", "50%", "max"]].to_dict("index")
    # piecewise-linear check of the single-rate assumption (knots at 5 and 10 years)
    dd = d.assign(a1=np.minimum(d.age_years, 5), a2=np.clip(d.age_years - 5, 0, 5), a3=np.clip(d.age_years - 10, 0, None))
    out["piecewise_rates"] = {}
    for k in POWERTRAINS:
        m = smf.ols("ln_price ~ C(model) + a1 + a2 + a3", dd[dd.powertrain == k]).fit()
        out["piecewise_rates"][k] = [-m.params[c] for c in ("a1", "a2", "a3")]
    return out, S
