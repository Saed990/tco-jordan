"""Figures of the manuscript and its Supplementary Material (matplotlib).

Colours are colour-blind safe; line styles and direct labels carry the same information in greyscale print.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from .params import POWERTRAINS, LABELS, JOD_TO_USD

COL = {"ICE": "#2a78d6", "HEV": "#eb6834", "BEV": "#1baf7a"}
LS = {"ICE": "-", "HEV": "--", "BEV": "-."}
SHORT = {"ICE": "ICEV", "HEV": "HEV", "BEV": "BEV"}
COMP_COL = {"purchase": "#2a78d6", "charger": "#eb6834", "energy": "#1baf7a",
            "repair_maintenance": "#eda100", "major_events": "#008300", "resale": "#8c8b86"}
COMP_LAB = {"purchase": "Purchase price", "charger": "Home charger", "energy": "Energy",
            "repair_maintenance": "Repair and maintenance", "major_events": "Major repair events",
            "resale": "Resale value (credit)"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LOW, HIGH = "#86b6ef", "#1c5cab"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "lines.linewidth": 2,
})


def _save(fig, path):
    fig.savefig(str(path) + ".png", dpi=300)
    fig.savefig(str(path) + ".pdf")
    plt.close(fig)


def _k(x, pos=None):
    return f"{x / 1000:g}k"


def fig_breakdown(bt, path):
    """Stacked present-value cost components with the resale credit below zero and the net TCO marked."""
    comps = [c for c in ("purchase", "charger", "energy", "repair_maintenance", "major_events")]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(POWERTRAINS))
    bottom = np.zeros(len(x))
    for c in comps:
        v = bt.loc[list(POWERTRAINS), c].to_numpy()
        ax.bar(x, v, 0.55, bottom=bottom, color=COMP_COL[c], edgecolor="white", linewidth=1.2, label=COMP_LAB[c])
        bottom += v
    resale = bt.loc[list(POWERTRAINS), "resale"].to_numpy()
    ax.bar(x, resale, 0.55, color=COMP_COL["resale"], edgecolor="white", linewidth=1.2, label=COMP_LAB["resale"], hatch="///")
    for i, pt in enumerate(POWERTRAINS):
        t = bt.loc[pt, "TCO"]
        ax.plot([i - 0.33, i + 0.33], [t, t], color=INK, lw=2)
        ax.text(i, bottom[i] + 600, f"TCO\n{t:,.0f}", ha="center", va="bottom", color=INK, fontsize=8.5)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [LABELS[p] for p in POWERTRAINS])
    ax.yaxis.set_major_formatter(_k)
    ax.set_ylabel("Present value, USD")
    ax.set_ylim(resale.min() * 1.4, bottom.max() * 1.18)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    _save(fig, path)


def fig_monte_carlo(res, summ, path):
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    bins = np.linspace(res.to_numpy().min(), res.to_numpy().max(), 70)
    for pt in POWERTRAINS:
        ax.hist(res[pt], bins=bins, histtype="step", color=COL[pt], lw=2, ls=LS[pt],
                label=f"{LABELS[pt]}: cheapest in {summ.loc[pt, 'P(cheapest)']:.0%} of draws")
        ax.axvline(res[pt].median(), color=COL[pt], lw=1, ls=":")
    ax.xaxis.set_major_formatter(_k)
    ax.set_xlabel("Ten-year TCO, USD")
    ax.set_ylabel("Number of draws")
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, path)


def fig_premium(gas_usd, premium, band, current, average, path):
    """Break-even purchase-price premium over the ICEV against the gasoline price."""
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for pt in ("HEV", "BEV"):
        ax.plot(gas_usd, premium[pt], color=COL[pt], ls=LS[pt], label=LABELS[pt])
    ax.fill_between(gas_usd, band[0], band[1], color=COL["BEV"], alpha=0.15, lw=0,
                    label="BEV: all charging at home off-peak\nto 50% public charging")
    ax.axhline(0, color=INK2, lw=0.8)
    for x, label in ((current, "Sep 2026"), (average, "2012–2026\naverage")):
        ax.axvline(x, color=INK2, lw=1, ls=":")
        ax.text(x, ax.get_ylim()[0], f" {label}", fontsize=7.5, color=INK2, va="bottom", ha="left")
    ax.set_xlabel("Gasoline price, USD per litre")
    ax.set_ylabel("Break-even price premium over the ICEV, USD")
    ax.yaxis.set_major_formatter(_k)
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, path)


def fig_distance(km, premium, path):
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for pt in ("HEV", "BEV"):
        ax.plot(km, premium[pt], color=COL[pt], ls=LS[pt], label=LABELS[pt])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Annual distance, km")
    ax.set_ylabel("Break-even price premium over the ICEV, USD")
    ax.xaxis.set_major_formatter(_k)
    ax.yaxis.set_major_formatter(_k)
    ax.legend(loc="upper left")
    _save(fig, path)


def fig_tornado(tornados, path, labels, top=10):
    """One-at-a-time sensitivity of TCO differences; `tornados` maps (alt, ref) to analysis.tornado output."""
    fig, axes = plt.subplots(1, len(tornados), figsize=(8.2, 3.9))
    for ax, ((alt, ref), df) in zip(np.atleast_1d(axes), tornados.items()):
        d = df.head(top).iloc[::-1]
        base = df.attrs["base"]
        y = np.arange(len(d))
        ax.barh(y, d.at_low - base, left=base, color=LOW, height=0.6, label="Input at its low value")
        ax.barh(y, d.at_high - base, left=base, color=HIGH, height=0.6, label="Input at its high value")
        ax.axvline(base, color=INK, lw=1)
        ax.axvline(0, color="#e34948", lw=1, ls="--")
        ax.set_yticks(y, [labels.get(i, i) for i in d.input], fontsize=7.5)
        ax.xaxis.set_major_formatter(_k)
        ax.set_xlabel(f"TCO({SHORT[alt]}) − TCO({SHORT[ref]}), USD")
        ax.set_title(f"{SHORT[alt]} against {SHORT[ref]}", loc="left")
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, path)


def fig_gasoline_history(nominal_fils, real_fils, path):
    """Monthly Octane-90 price, nominal and in 2026 prices, in USD per litre."""
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    to_usd = JOD_TO_USD / 1000
    ax.plot(real_fils.index, real_fils * to_usd, color=INK2, lw=1.4, ls="--", drawstyle="steps-post", label="In 2026 prices")
    ax.plot(nominal_fils.index, nominal_fils * to_usd, color=COL["ICE"], lw=1.8, drawstyle="steps-post", label="Nominal")
    ax.axhline(real_fils.mean() * to_usd, color=INK2, lw=0.8, ls=":")
    ax.text(real_fils.index[len(real_fils) // 3], real_fils.mean() * to_usd, f"average in 2026 prices: {real_fils.mean() * to_usd:.2f}",
            fontsize=7.5, color=INK2, va="center", ha="center", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_ylabel("Octane-90 price, USD per litre")
    ax.set_ylim(0.6, 1.6)
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, path)


def fig_depreciation(ads, fit, by_model, group, path):
    """(a) Asking prices relative to each model's fitted age-zero price with the pooled exponential fit;
    (b) depreciation rate of each model (+/- 1.96 SE) and the mean over the models of each powertrain."""
    d = ads.copy()
    d["relative"] = d.price_jod / d.model.map(fit["age_zero_price_jod"])
    fig = plt.figure(figsize=(7.2, 7.0))
    gs = GridSpec(2, 3, height_ratios=[1, 1.45], hspace=0.42, wspace=0.08)
    age = np.linspace(0, 15, 100)
    jitter = np.random.default_rng(0)
    first = None
    for i, pt in enumerate(POWERTRAINS):
        ax = fig.add_subplot(gs[0, i], sharey=first)
        first = first or ax
        s = d[d.powertrain == pt]
        ax.scatter(s.age_years + jitter.uniform(-0.2, 0.2, len(s)), s.relative, s=6, alpha=0.25, color=COL[pt], lw=0)
        ax.plot(age, np.exp(-fit[pt]["delta"] * age), color=INK, lw=2)
        ax.text(0.36, 0.80, f"δ = {100 * fit[pt]['delta']:.1f}% per year\nn = {fit[pt]['n_listings']}",
                transform=ax.transAxes, fontsize=7.5, color=INK)
        ax.set_title(("(a) " if i == 0 else "") + LABELS[pt], loc="left")
        ax.set_xlabel("Age, years")
        ax.set_ylim(0, 1.6)
        ax.set_xlim(0, 15)
        if i == 0:
            ax.set_ylabel("Asking price relative to the\nmodel's fitted age-zero price")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    ax = fig.add_subplot(gs[1, :])
    y, ticks, names = 0.0, [], []
    for pt in POWERTRAINS:
        g = by_model[by_model.powertrain == pt].sort_values("delta")
        gm = group[pt]
        ax.text(0.2, y + 0.15, LABELS[pt], fontsize=9, fontweight="bold", color=INK, va="bottom")
        y -= 0.9
        for r in g.itertuples():
            ax.plot([100 * (r.delta - 1.96 * r.se), 100 * (r.delta + 1.96 * r.se)], [y, y], color=COL[pt], lw=1.4, solid_capstyle="round")
            ax.plot(100 * r.delta, y, "o", color=COL[pt], ms=6, mec="white", mew=1.0)
            ticks.append(y)
            names.append(f"{r.model}  (n = {r.n}; {r.age_min}–{r.age_max} yr)")
            y -= 0.9
        ax.plot([100 * gm["lo"], 100 * gm["hi"]], [y + 0.45, y + 0.45], color=COL[pt], lw=5, alpha=0.35, solid_capstyle="butt")
        ax.plot(100 * gm["mean"], y + 0.45, "D", color=COL[pt], ms=7, mec=INK, mew=0.8)
        ax.annotate(f"mean of {gm['models']} models\n{100 * gm['mean']:.1f}% [{100 * gm['lo']:.1f}, {100 * gm['hi']:.1f}]",
                    xy=(1.015, y + 0.45), xycoords=("axes fraction", "data"), fontsize=7.5, color=INK, va="center",
                    ha="left", annotation_clip=False)
        y -= 1.5
    ax.set_yticks(ticks)
    ax.set_yticklabels(names, fontsize=7.5)
    ax.set_ylim(y + 0.6, 0.9)
    ax.set_xlim(-2, 17)
    ax.set_xlabel("Depreciation rate δ, % of value lost per year of age")
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title("(b) Depreciation rate by model", loc="left")
    _save(fig, path)


def fig_sobol(indices, path, labels, pairs=("BEV-HEV", "HEV-ICE"), top=8):
    """First-order and total Sobol indices of TCO differences (Supplementary Material)."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(8.2, 3.6))
    for ax, key in zip(axes, pairs):
        d = indices[key].head(top).iloc[::-1]
        y = np.arange(len(d))
        ax.barh(y + 0.18, d.S1, 0.34, color=LOW, label="First-order index")
        ax.barh(y - 0.18, d.ST, 0.34, color=HIGH, label="Total index")
        ax.errorbar(d.ST, y - 0.18, xerr=[d.ST - d.ST_lo, d.ST_hi - d.ST], fmt="none", ecolor=INK2, lw=0.8, capsize=2)
        ax.set_yticks(y, [labels.get(i, i) for i in d.input], fontsize=7.5)
        ax.set_xlim(0, max(0.8, float(d.ST_hi.max()) * 1.1))
        a, b = key.split("-")
        ax.set_xlabel(f"Share of the variance of TCO({SHORT[a]}) − TCO({SHORT[b]})")
        ax.set_title(f"{SHORT[a]} against {SHORT[b]}", loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, path)


def fig_keep_replace(flows, keep, r, path):
    """(a) Cumulative present value of keeping a 12-year-old gasoline car or buying a new BEV at two prices;
    (b) age of the gasoline car below which a new car is cheaper, by new-car price."""
    OLD = "#52514e"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.7))
    x = np.arange(len(next(iter(flows.values()))))
    disc = 1 / (1 + r) ** x
    first = next(iter(flows.values()))
    series = [("Keep the gasoline car", first["keep"].to_numpy(), first["keep_sale"].to_numpy(), OLD, "-")]
    for (pj, f), ls in zip(flows.items(), ("-.", ":")):
        series.append((f"New BEV, JOD {pj:,}", f["new_BEV"].to_numpy(), f["new_BEV_sale"].to_numpy(), COL["BEV"], ls))
    ends = []
    for lab, cf, sale, col, ls in series:
        before = np.cumsum((cf + sale) * disc)          # cumulative cost before the final sale
        end = before[-1] - sale[-1] * disc[-1]
        a1.plot(x, before, color=col, ls=ls, lw=2)
        a1.plot([x[-1], x[-1]], [before[-1], end], color=col, ls=ls, lw=1.2)
        a1.plot(x[-1], end, "o", color=col, ms=5)
        ends.append([end, lab, col])
    ends.sort(key=lambda e: e[0]); ys = [e[0] for e in ends]
    for k in range(1, len(ys)):
        ys[k] = max(ys[k], ys[k - 1] + 3800)
    for (end, lab, col), y in zip(ends, ys):
        a1.annotate(f"{lab}:\n{end / 1000:.1f}k", (x[-1], end), xytext=(x[-1] + 0.5, y), textcoords="data", va="center",
                    fontsize=7, color=col, fontweight="bold", arrowprops=dict(arrowstyle="-", color=col, lw=0.6))
    a1.set_xlim(-0.3, x[-1] + 9); a1.set_xticks(range(0, x[-1] + 1, 2)); a1.set_ylim(0, None)
    a1.set_xlabel("Year"); a1.set_ylabel("Cumulative cost, present value (USD)")
    a1.yaxis.set_major_formatter(_k)
    a1.set_title("(a) 12-year-old gasoline car, 15,000 km/yr", loc="left")
    pj = keep.price_jod
    a2.fill_between(pj, keep["age_BEV_sell0.10"], keep["age_BEV_sell0.00"], color=COL["BEV"], alpha=0.15, lw=0,
                    label="New BEV, selling cost 0–10%")
    a2.plot(pj, keep["age_BEV_sell0.05"], color=COL["BEV"], ls=LS["BEV"], label="New BEV, selling cost 5%")
    a2.plot(pj, keep["age_BEV_fc8.5"], color=COL["BEV"], ls=":", lw=1.2, label="New BEV, old car 8.5 L/100 km")
    a2.plot(pj, keep["age_HEV_sell0.05"], color=COL["HEV"], ls=LS["HEV"], label="New HEV, selling cost 5%")
    a2.set_xlabel("Price of the new car, JOD"); a2.set_ylabel("Break-even age of the gasoline car (years)")
    a2.xaxis.set_major_formatter(_k); a2.set_ylim(0, 31)
    a2.set_title("(b) Replace if the gasoline car is younger than:", loc="left", fontsize=9)
    a2.legend(fontsize=7, loc="upper right")
    _save(fig, path)


def fig_price_lifetime(grid, path):
    """TCO difference (BEV - HEV and HEV - ICEV) by equal purchase price and ownership period."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
    Ts = sorted(grid["T"].unique()); Ps = sorted(grid.price.unique())
    for ax, col, title in zip(axes, ("BEV_minus_HEV", "HEV_minus_ICE"), ("(a) BEV minus HEV", "(b) HEV minus ICEV")):
        Z = grid.pivot(index="T", columns="price", values=col).loc[Ts, Ps].to_numpy()
        lim = np.nanmax(np.abs(Z))
        im = ax.pcolormesh(np.array(Ps) / 1000, Ts, Z, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
        cs = ax.contour(np.array(Ps) / 1000, Ts, Z, levels=[0], colors=INK, linewidths=1.2)
        ax.clabel(cs, fmt={0: "equal TCO"}, fontsize=7)
        ax.set_xlabel("Equal purchase price, thousand USD")
        ax.set_title(title + " (USD; blue = first car cheaper)", loc="left", fontsize=8.5)
        cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.ax.yaxis.set_major_formatter(_k); cb.ax.tick_params(labelsize=7)
        ax.grid(False)
    axes[0].set_ylabel("Ownership period, years")
    _save(fig, path)
