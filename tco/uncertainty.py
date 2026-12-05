"""Uncertainty propagation: Monte Carlo simulation and variance-based (Sobol) sensitivity indices.

Uncertain inputs (role "uncertain" in the register) are sampled independently from triangular distributions
(low, base, high).  The gasoline price follows a geometric Brownian motion that starts at the current price,
with the fitted volatility and an uncertain real drift.  Decision and scenario variables (purchase price,
distance, ownership period, discount rate, current gasoline price) are held at their base values.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .params import REGISTER, POWERTRAINS, base_params, uncertain_params
from .core import tco


def _triangular_ppf(u, low, mode, high):
    c = (mode - low) / (high - low)
    return np.where(u < c, low + np.sqrt(u * (high - low) * (mode - low)),
                    high - np.sqrt((1 - u) * (high - low) * (high - mode)))


def columns(p=None):
    """Names of the uniform columns behind one sample: the uncertain inputs, then one shock per ownership year."""
    T = int((p or base_params())["T"])
    return uncertain_params() + [f"gas_shock_{t}" for t in range(1, T + 1)]


def to_params(U, p=None):
    """Map a matrix of uniform numbers (n x len(columns())) to a parameter dict of arrays."""
    p = dict(p or base_params())
    names = uncertain_params()
    for j, k in enumerate(names):
        r = REGISTER[k]
        p[k] = _triangular_ppf(U[:, j], r.low, min(max(p[k], r.low), r.high), r.high)
    T, vol = int(p["T"]), p["gas_vol"]
    z = norm.ppf(U[:, len(names):len(names) + T])
    p["gas_path"] = np.exp(np.cumsum(vol * z, axis=1) - 0.5 * vol ** 2 * np.arange(1, T + 1))
    return p


def sample(n, seed=42, p=None):
    rng = np.random.default_rng(seed)
    return to_params(rng.random((n, len(columns(p)))), p)


def monte_carlo(n=20000, seed=42, p=None):
    """TCO of each powertrain for n joint draws of the uncertain inputs.  Returns (DataFrame, sampled params)."""
    q = sample(n, seed, p)
    return pd.DataFrame({pt: tco(pt, q) for pt in POWERTRAINS}), q


def summary(res):
    """Mean, standard deviation, percentiles and probability of being the cheapest powertrain."""
    s = res.describe(percentiles=[0.05, 0.5, 0.95]).T[["mean", "std", "5%", "50%", "95%"]]
    s["P(cheapest)"] = res.idxmin(axis=1).value_counts(normalize=True).reindex(POWERTRAINS).fillna(0)
    s["P(< ICE)"] = [(res[pt] < res["ICE"]).mean() if pt != "ICE" else np.nan for pt in POWERTRAINS]
    return s


def sobol(pairs=(("BEV", "HEV"), ("HEV", "ICE"), ("BEV", "ICE")), n=16384, seed=11, n_boot=300, p=None):
    """First-order (Saltelli et al., 2010) and total (Jansen, 1999) Sobol indices of TCO differences.

    The annual shocks of the gasoline price path are treated as one group ("gas_path").  Returns a dict
    {"BEV-HEV": DataFrame, ...} with 95% bootstrap intervals.
    """
    p = dict(p or base_params())
    cols = columns(p)
    groups = [(k, [j]) for j, k in enumerate(uncertain_params())]
    groups.append(("gas_path", [j for j, c in enumerate(cols) if c.startswith("gas_shock_")]))
    rng = np.random.default_rng(seed)
    A, B = rng.random((n, len(cols))), rng.random((n, len(cols)))
    evaluate = lambda U: {pt: np.asarray(tco(pt, to_params(U, p))) for pt in POWERTRAINS}
    fA, fB = evaluate(A), evaluate(B)
    fAB = {}
    for name, idx in groups:
        M = A.copy()
        M[:, idx] = B[:, idx]
        fAB[name] = evaluate(M)
    boot = rng.integers(0, n, size=(n_boot, n))
    out = {}
    for a, b in pairs:
        yA, yB = fA[a] - fA[b], fB[a] - fB[b]

        def indices(sel, yAB):
            V = np.var(np.r_[yA[sel], yB[sel]])
            return np.mean(yB[sel] * (yAB[sel] - yA[sel])) / V, 0.5 * np.mean((yA[sel] - yAB[sel]) ** 2) / V

        rows = []
        for name, _ in groups:
            yAB = fAB[name][a] - fAB[name][b]
            s1, st = indices(slice(None), yAB)
            bs = np.array([indices(i, yAB) for i in boot])
            rows.append(dict(input=name, S1=s1, S1_lo=np.percentile(bs[:, 0], 2.5), S1_hi=np.percentile(bs[:, 0], 97.5),
                             ST=st, ST_lo=np.percentile(bs[:, 1], 2.5), ST_hi=np.percentile(bs[:, 1], 97.5)))
        out[f"{a}-{b}"] = pd.DataFrame(rows).sort_values("ST", ascending=False).reset_index(drop=True)
    return out
