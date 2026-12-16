"""Stage 4: regenerate every plot -> plots/*.png.   Run: cd scripts; python make_plots.py
Only reads existing data/outputs (no inference). Colors: EXAONE blue, TiRex orange, Chronos-Bolt aqua, reference grey."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import *  # noqa

PLOTS = ROOT / "plots"
PLOTS.mkdir(exist_ok=True)
RAW = ROOT / "data" / "raw"
C = {"exaone": "#2a78d6", "tirex": "#eb6834", "chronos": "#1baf7a", "ink": "#0b0b0b", "mut": "#8a8985", "act": "#0b0b0b"}
NAMES = {"exaone": "EXAONE Finance", "tirex": "TiRex", "chronos": "Chronos-Bolt-base"}
UNITS = {"broad_etf": "USD/share", "sp500_stocks": "USD/share", "commodity_etf": "USD/share", "sector_etf": "USD/share",
         "crypto": "USDT", "fx": "quote per base", "fred_daily": "% yield", "indices": "index points",
         "commodity_futures": "USD/contract unit"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "font.size": 8,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "axes.edgecolor": "#8a8985"})


def raw_series(ds, s):
    """Raw close as downloaded (unprocessed files)."""
    if ds == "crypto":
        r = pd.read_parquet(RAW / "binance_klines_1d.parquet")
        r = r[r.symbol == s]
        return pd.Series(r.close.astype(float).to_numpy(), index=pd.to_datetime(r.date))
    if ds == "fred_daily":
        r = pd.read_csv(RAW / "fred" / f"{s}.csv")
        return pd.Series(pd.to_numeric(r[s], errors="coerce").to_numpy(), index=pd.to_datetime(r.observation_date))
    r = pd.read_parquet(RAW / f"yf_{ds}.parquet")
    r = r[r.ticker == s]
    return pd.Series(r.close.astype(float).to_numpy(), index=pd.to_datetime(r.date))


def grid(n=len(SHOWCASE)):
    fig, axs = plt.subplots(4, 3, figsize=(14, 12), constrained_layout=True)
    return fig, axs.ravel()


def datefmt(ax, yrs=True):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))


def save(fig, name):
    fig.savefig(PLOTS / name)
    plt.close(fig)
    print("wrote", name)


# ---- 1. raw input ----------------------------------------------------------------------------------------------
def plot_raw():
    fig, axs = grid()
    for ax, (ds, s) in zip(axs, SHOWCASE):
        r = raw_series(ds, s)
        ax.plot(r.index, r.values, color=C["ink"], lw=0.8)
        ax.axvline(TEST_START, color=C["mut"], ls="--", lw=0.8)
        ax.set_title(f"{s}  ({ds})")
        ax.set_ylabel(f"close, {UNITS[ds]}")
        datefmt(ax)
    fig.suptitle("1. Input data as downloaded (raw close; dashed line = first test origin 2020-01-01). Source: DATA_SOURCES.md",
                 fontsize=11)
    save(fig, "01_input_raw.png")


# ---- 2. processed vs raw ---------------------------------------------------------------------------------------
def plot_processed(origin_year=2024):
    fig, axs = grid()
    for ax, (ds, s) in zip(axs, SHOWCASE):
        r = raw_series(ds, s)
        p = load_panel(ds)[s]
        orows = origin_rows(p.index)
        oi = orows[np.searchsorted(p.index[orows], pd.Timestamp(f"{origin_year}-01-01"))]
        ctx = p.iloc[oi - CONTEXT + 1: oi + 1]
        ax.plot(r.index, r.values, color=C["mut"], lw=2.6, label="raw close (downloaded)", alpha=0.7)
        ax.plot(p.index, p.values, color=C["exaone"], lw=0.8, label="processed (panel, NaN kept)")
        ax.axvspan(ctx.index[0], ctx.index[-1], color=C["exaone"], alpha=0.12,
                   label=f"model context: {CONTEXT} rows ending at origin {p.index[oi].date()}")
        ax.axvline(p.index[oi], color=C["ink"], lw=0.9)
        nan = int(ctx.isna().sum())
        ax.set_title(f"{s}  ({ds})  context NaNs: {nan}/{CONTEXT}")
        ax.set_ylabel(f"close, {UNITS[ds]}")
        datefmt(ax)
        if s == SHOWCASE[0][1]:
            ax.legend(loc="upper left", fontsize=6.5, frameon=False)
    fig.suptitle("2. Processed vs raw: values identical (close only, truncated at 2026-11-19, no fill; FRED weekends dropped). "
                 "Shaded = what the model sees at one origin; black line = origin", fontsize=11)
    save(fig, "02_processed_vs_raw.png")


# ---- 3/4. point forecast and quantile bands ----------------------------------------------------------------------
SC = None


def showcase():
    global SC
    if SC is None:
        SC = pd.read_parquet(OUT / "showcase_full.parquet")
    return SC


def traj_panel(ax, ds, s, origin_year, bands):
    sc = showcase()
    d = sc[(sc.dataset == ds) & (sc.series == s)]
    origins = np.sort(d.origin.unique())
    o = origins[np.searchsorted(origins, np.datetime64(f"{origin_year}-01-01"))]
    f = d[d.origin == o].sort_values("step")
    p = load_panel(ds)[s]
    oi = p.index.get_loc(pd.Timestamp(o))
    ctx = p.iloc[max(0, oi - 120): oi + 1]
    ax.plot(ctx.index, ctx.values, color=C["mut"], lw=1.0, label="context (last 120 rows)")
    if bands:
        for k in range(10):
            lo, hi = QLEVELS[k], QLEVELS[-1 - k]
            ax.fill_between(f.date, f[f"q{int(lo*100):02d}"], f[f"q{int(hi*100):02d}"], color=C["exaone"], alpha=0.10, lw=0)
    ax.plot(f.date, f.q50, color=C["exaone"], lw=1.4, label="forecast q50")
    ax.plot(f.date, f.y_true, color=C["act"], lw=1.0, label="realized")
    ax.axvline(pd.Timestamp(o), color=C["ink"], lw=0.7, ls=":")
    ax.set_title(f"{s}  origin {pd.Timestamp(o).date()}")
    ax.set_ylabel(f"close, {UNITS[ds]}")
    datefmt(ax)
    return f


def plot_traj(bands, name, title):
    for yr in (2022, 2024):
        fig, axs = grid()
        for ax, (ds, s) in zip(axs, SHOWCASE):
            traj_panel(ax, ds, s, yr, bands)
        h, l = axs[0].get_legend_handles_labels()
        if bands:
            from matplotlib.patches import Patch
            h.append(Patch(color=C["exaone"], alpha=0.35))
            l.append("nested bands q01-q99, q05-q95, ... q45-q55 (21 quantiles)")
        fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
        fig.suptitle(f"{title} - origin = first trading row of {yr}, 260-step horizon", fontsize=11)
        save(fig, f"{name}_{yr}.png")


# ---- 4b. bands vs baselines (h = 20, all origins, one S&P stock in the baseline subset) ----------------------------
def plot_quant_baselines(series="AAPL", h=20):
    e = pd.read_parquet(OUT / "forecasts_sp500_stocks.parquet")
    e = e[(e.series == series) & (e.h == h)]
    d = e[["series", "origin", "h", "target_date", "y_true"]].copy()
    fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    for ax, m in zip(axs, ["exaone", "tirex", "chronos"]):
        if m == "exaone":
            b = e
        else:
            b = pd.read_parquet(OUT / f"baseline_{m}_sp500_stocks.parquet")
            b = b[(b.series == series) & (b.h == h)].merge(d, on=["series", "origin", "h"])
        b = b.dropna(subset=["y_true"]).sort_values("target_date")
        if m == "exaone":   # same origins as the baselines
            keep = pd.read_parquet(OUT / "baseline_tirex_sp500_stocks.parquet")
            keep = keep[(keep.series == series) & (keep.h == h)].origin
            b = b[b.origin.isin(keep)]
        lv = [0.1, 0.2, 0.3, 0.4]
        for lo in lv:
            ax.fill_between(b.target_date, b[f"q{int(lo*100):02d}"], b[f"q{int((1-lo)*100):02d}"], color=C[m], alpha=0.14, lw=0, step="mid")
        ax.plot(b.target_date, b.q50, color=C[m], lw=1.2, marker="o", ms=3, label="forecast q50")
        ax.plot(b.target_date, b.y_true, color=C["act"], lw=1.0, marker="o", ms=2.5, label="realized")
        cov = ((b.y_true >= b.q10) & (b.y_true <= b.q90)).mean()
        ax.set_title(f"{NAMES[m]}: q10-q90 covers {cov:.0%} of {len(b)} targets (nominal 80%)")
        ax.set_ylabel(f"close, {UNITS['sp500_stocks']}")
        ax.legend(loc="upper left", frameon=False, fontsize=7)
    datefmt(axs[-1])
    axs[-1].set_xlabel("target date")
    fig.suptitle(f"4b. {series}, h=20 trading days: q10-q90 bands (darker = nearer median: q10-90, q20-80, q30-70, q40-60) "
                 "of each model at the same origins", fontsize=11)
    save(fig, "04b_quantile_bands_vs_baselines.png")


# ---- 5. calibration ----------------------------------------------------------------------------------------------
def plot_calibration():
    mc = pd.read_csv(OUT / "metrics_calibration.csv")
    qcols = [c for c in mc.columns if c.startswith("q")]
    nom = np.array([int(c[1:]) / 100 for c in qcols])
    fig, axs = plt.subplots(1, 5, figsize=(17, 4.6), sharey=True, constrained_layout=True)
    for ax, h in zip(axs, HORIZONS):
        g = mc[mc.h == h]
        for _, r in g.iterrows():
            ax.plot(nom, r[qcols].astype(float), color=C["exaone"], alpha=0.18, lw=0.8)
        pooled = (g[qcols].mul(g.n, axis=0)).sum() / g.n.sum()
        ax.plot([0, 1], [0, 1], color=C["mut"], ls="--", lw=1, label="perfect calibration")
        ax.plot(nom, pooled.values, color=C["exaone"], lw=2, marker="o", ms=3, label="EXAONE, pooled (thin = per dataset)")
        ax.set_title(f"h={h} rows (n={int(g.n.sum()):,})")
        ax.set_xlabel("nominal quantile level")
        ax.set_aspect("equal")
    axs[0].set_ylabel("share of realized values <= forecast quantile")
    axs[0].legend(loc="upper left", frameon=False, fontsize=7)
    fig.suptitle("5a. Calibration of all 21 EXAONE quantile heads (full evaluation set; above the diagonal = quantile too low, "
                 "S-shape steeper than diagonal = bands too narrow)", fontsize=10)
    save(fig, "05a_calibration_exaone.png")

    cc = pd.read_csv(OUT / "compare_calibration.csv")
    qc = [c for c in cc.columns if c.startswith("q") and c != "q50x"]
    nom9 = np.array([int(c[1:]) / 100 for c in qc])
    fig, axs = plt.subplots(2, 5, figsize=(17, 7.5), constrained_layout=True,
                            gridspec_kw={"height_ratios": [1, 1]})
    for j, h in enumerate(HORIZONS):
        ax = axs[0, j]
        ax.plot([0, 1], [0, 1], color=C["mut"], ls="--", lw=1)
        cov = {}
        for m in NAMES:
            g = cc[(cc.h == h) & (cc.model == m)]
            pooled = (g[qc].mul(g.n, axis=0)).sum() / g.n.sum()
            ax.plot(nom9, pooled.values, color=C[m], lw=1.8, marker="o", ms=3, label=NAMES[m])
            cov[m] = (g.cov80 * g.n).sum() / g.n.sum()
        ax.set_title(f"h={h} rows (n={int(g[g.model==m].n.sum()):,})")
        ax.set_xlabel("nominal quantile level")
        ax.set_aspect("equal")
        ax = axs[1, j]
        x = np.arange(3)
        ax.bar(x, [cov[m] for m in NAMES], color=[C[m] for m in NAMES], width=0.6)
        ax.axhline(0.8, color=C["ink"], ls="--", lw=1)
        for xi, m in zip(x, NAMES):
            ax.text(xi, cov[m] + 0.015, f"{cov[m]:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x, ["EXAONE", "TiRex", "Chronos"])
        ax.set_ylim(0, 1)
        ax.set_title("q10-q90 interval coverage (nominal 0.80)")
    axs[0, 0].set_ylabel("share of realized <= quantile")
    axs[1, 0].set_ylabel("coverage")
    axs[0, 0].legend(loc="upper left", frameon=False, fontsize=7)
    fig.suptitle("5b. Calibration vs baselines on identical windows (subset: every 2nd monthly origin, 50 S&P stocks + all other datasets; "
                 "levels 0.1-0.9 only)", fontsize=10)
    save(fig, "05b_calibration_vs_baselines.png")

    # central-interval coverage, EXAONE full set, by horizon
    pairs = [(0.25, 0.75), (0.10, 0.90), (0.05, 0.95), (0.01, 0.99)]
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    w = 0.2
    h_first = True
    for i, (lo, hi) in enumerate(pairs):
        vals = []
        for h in HORIZONS:
            g = mc[mc.h == h]
            a = (g[f"q{int(lo*100):02d}"] * g.n).sum() / g.n.sum()
            b = (g[f"q{int(hi*100):02d}"] * g.n).sum() / g.n.sum()
            vals.append(b - a)
        xs = np.arange(5) + (i - 1.5) * w
        ax.bar(xs, vals, width=w * 0.9, color=C["exaone"], alpha=0.35 + 0.2 * i, label=f"{int(round((hi - lo) * 100))}% interval (q{int(lo*100):02d}-q{int(hi*100):02d})" if h_first else None)
        ax.hlines(hi - lo, xs[0] - w / 2, xs[-1] + w / 2, color=C["ink"], ls="--", lw=0.8)
        for x_, v in zip(xs, vals):
            ax.text(x_, v + 0.01, f"{v:.2f}", ha="center", fontsize=6)
    ax.set_xticks(range(5), [f"h={h}" for h in HORIZONS])
    ax.set_ylabel("observed coverage")
    ax.set_title("5c. EXAONE central-interval coverage (pooled over rows); dashed = nominal")
    ax.legend(loc="upper center", frameon=False, fontsize=7, ncol=4)
    ax.set_ylim(0, 1.2)
    save(fig, "05c_interval_coverage_exaone.png")


if __name__ == "__main__":
    plot_raw()
    plot_processed()
    plot_traj(False, "03_point_forecast", "3. Point forecast (q50) vs realized")
    plot_traj(True, "04_quantile_bands", "4. All quantile heads as bands around the forecast, realized overlaid")
    plot_quant_baselines()
    plot_calibration()
