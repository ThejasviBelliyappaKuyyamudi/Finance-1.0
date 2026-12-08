"""Merged synthetic equity generator: one simulation carrying five mechanisms.

Each panel holds 50 assets in 5 groups, simulated on an intraday grid of 78
five-minute steps per business day and sampled at the daily close.

1. Rough volatility (rough Bergomi): log-variance is driven by a Riemann-Liouville
   fractional Brownian motion with Hurst H ~ 0.1, built by FFT convolution of the
   kernel sqrt(2H) * tau^(H - 1/2), truncated at one year so variance stays
   stationary. Each asset mixes a market and an own rough driver.
2. Leverage: the asset's price shock is correlated (rho < 0) with its own
   volatility driver, as in rough Bergomi.
3. Markov regimes (calm / normal / stress), market-wide and daily, set the
   forward variance level and the drift.
4. Jumps: market jumps from a daily Hawkes process (self-exciting, negative mean)
   plus idiosyncratic compound-Poisson jumps.
5. Student-t innovations and a market + group + idiosyncratic factor structure
   for the price shocks.

Outputs ``data/merged/merged_pNN__Business-daily/<asset>.csv`` (date,value) and
the daily realized variance of each asset in ``data/merged_rv/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TOP5 = Path(__file__).resolve().parents[1]
OUT = TOP5 / "data" / "merged"
RV_OUT = TOP5 / "data" / "merged_rv"

N_PANELS, N_ASSETS, N_GROUPS, DAYS, INTRADAY = 30, 50, 5, 2000, 78
DT = 1.0 / (252 * INTRADAY)
REGIMES = {  # annualised forward variance, annual drift
    "calm": (0.12 ** 2, 0.12),
    "normal": (0.20 ** 2, 0.06),
    "stress": (0.45 ** 2, -0.25),
}
TRANSITION = np.array([  # daily
    [0.990, 0.009, 0.001],
    [0.006, 0.988, 0.006],
    [0.002, 0.028, 0.970],
])


def panel_params(rng: np.random.Generator) -> dict:
    return {
        "H": float(rng.uniform(0.06, 0.18)),
        "eta": float(rng.uniform(1.0, 2.2)),
        "rho": float(rng.uniform(-0.8, -0.4)),
        "market_vol_share": float(rng.uniform(0.4, 0.8)),
        "beta_market": float(rng.uniform(0.3, 0.6)),
        "beta_group": float(rng.uniform(0.15, 0.4)),
        "nu": float(rng.uniform(3.0, 8.0)),
        "hawkes_base": float(rng.uniform(0.005, 0.02)),
        "hawkes_branching": float(rng.uniform(0.3, 0.7)),  # expected children per jump, < 1 for stationarity
        "hawkes_decay": float(rng.uniform(0.1, 0.3)),
        "market_jump": (float(rng.uniform(-0.04, -0.01)), float(rng.uniform(0.01, 0.03))),
        "idio_jump_rate": float(rng.uniform(1.0, 4.0)),
        "idio_jump_sd": float(rng.uniform(0.03, 0.08)),
    }


def rough_drivers(rng, n_paths: int, n_steps: int, H: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Brownian increments dW and the RL-fBm W^H they drive; returns var of W^H."""
    dW = rng.standard_normal((n_paths, n_steps)) * np.sqrt(DT)
    lags = np.arange(1, min(n_steps, 252 * INTRADAY) + 1) * DT
    kernel = np.sqrt(2 * H) * (lags - 0.5 * DT) ** (H - 0.5)
    size = 1 << int(np.ceil(np.log2(n_steps + len(kernel))))
    wh = np.fft.irfft(np.fft.rfft(dW, size) * np.fft.rfft(kernel, size), size)[:, :n_steps]
    var = float(np.sum(kernel ** 2) * DT)
    return dW, wh, var


def student_t(rng, nu: float, shape) -> np.ndarray:
    return rng.standard_t(nu, shape) / np.sqrt(nu / (nu - 2))


def regimes(rng) -> np.ndarray:
    state, out = 1, np.empty(DAYS, dtype=int)
    for d in range(DAYS):
        out[d] = state
        state = rng.choice(3, p=TRANSITION[state])
    return out


def hawkes_counts(rng, p: dict) -> np.ndarray:
    counts, excite = np.zeros(DAYS, dtype=int), 0.0
    keep = np.exp(-p["hawkes_decay"])
    alpha = p["hawkes_branching"] * (1 - keep) / keep
    for d in range(DAYS):
        counts[d] = rng.poisson(p["hawkes_base"] + excite)
        excite = excite * keep + alpha * keep * counts[d]
    return counts


def simulate_panel(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    p = panel_params(rng)
    n = DAYS * INTRADAY
    state = regimes(rng)
    xi = np.repeat([list(REGIMES.values())[s][0] for s in state], INTRADAY)
    mu = np.repeat([list(REGIMES.values())[s][1] for s in state], INTRADAY)

    _, wh_market, var = rough_drivers(rng, 1, n, p["H"])
    dW_own, wh_own, _ = rough_drivers(rng, N_ASSETS, n, p["H"])
    a = np.sqrt(p["market_vol_share"])
    wh = a * wh_market + np.sqrt(1 - a * a) * wh_own
    wh = np.concatenate([np.zeros((N_ASSETS, 1)), wh[:, :-1]], axis=1)  # variance known before the step's shock
    v = xi * np.exp(p["eta"] * wh - 0.5 * p["eta"] ** 2 * var)

    group = np.arange(N_ASSETS) % N_GROUPS
    shock_m = student_t(rng, p["nu"], (1, n))
    shock_g = student_t(rng, p["nu"], (N_GROUPS, n))[group]
    shock_i = student_t(rng, p["nu"], (N_ASSETS, n))
    bm, bg = p["beta_market"], p["beta_group"]
    common = np.sqrt(bm) * shock_m + np.sqrt(bg) * shock_g
    idio_w = np.sqrt(1 - bm - bg)
    lev = p["rho"] * dW_own / np.sqrt(DT) + np.sqrt(1 - p["rho"] ** 2) * shock_i
    z = common + idio_w * lev
    r = (mu - 0.5 * v) * DT + np.sqrt(v * DT) * z

    loadings = rng.uniform(0.6, 1.4, N_ASSETS)
    jm_mean, jm_sd = p["market_jump"]
    jumps_per_day = p["hawkes_base"] / (1 - p["hawkes_branching"])
    r -= (loadings * jumps_per_day * jm_mean / INTRADAY)[:, None]  # jump risk premium keeps the regime drift
    for d in np.nonzero(counts := hawkes_counts(rng, p))[0]:
        size = rng.normal(jm_mean, jm_sd, counts[d]).sum()
        r[:, d * INTRADAY + rng.integers(INTRADAY)] += loadings * size
    n_idio = rng.poisson(p["idio_jump_rate"] * DAYS / 252, N_ASSETS)
    for i in range(N_ASSETS):
        at = rng.integers(0, n, n_idio[i])
        r[i, at] += rng.normal(0.0, p["idio_jump_sd"], n_idio[i])

    log_close = np.log(100.0) + np.cumsum(r, axis=1)[:, INTRADAY - 1::INTRADAY]
    rv = (r ** 2).reshape(N_ASSETS, DAYS, INTRADAY).sum(axis=2)
    p.update(seed=seed, hawkes_jump_days=int((counts > 0).sum()),
             regime_share={k: float(np.mean(state == s)) for s, k in enumerate(REGIMES)})
    return np.exp(log_close), rv, group, p


def main() -> None:
    dates = pd.bdate_range("2000-01-03", periods=DAYS).strftime("%Y-%m-%d")
    params = {}
    for k in range(1, N_PANELS + 1):
        prices, rv, group, p = simulate_panel(seed=20260 + k)
        name = f"merged_p{k:02d}__Business-daily"
        for out, data in ((OUT / name, prices), (RV_OUT / name, rv)):
            out.mkdir(parents=True, exist_ok=True)
            for i in range(N_ASSETS):
                pd.DataFrame({"date": dates, "value": data[i]}).to_csv(out / f"g{group[i]}_a{i:02d}.csv", index=False)
        params[name] = p
        daily = np.diff(np.log(prices), axis=1)
        print(f"{name}: daily sd {daily.std():.4f}, price range {prices.min():.3g}..{prices.max():.3g}, "
              f"jump days {p['hawkes_jump_days']}, regimes {p['regime_share']}", flush=True)
    (OUT.parent / "merged_params.json").write_text(json.dumps(params, indent=1))


if __name__ == "__main__":
    main()
