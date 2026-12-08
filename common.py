"""Shared protocol for the top-5 zero-shot comparison.

Every arm is a folder of panels, ``<panel>__Business-daily/<series>.csv`` with
``date,value`` rows, the layout of ``exaone-finverse-like/data_v2``. Window and
horizon follow the FinVerse cell of each frequency (business-daily: 260 steps
of history, 260 ahead), one forecast origin per observation inside the
evaluation span.

The span is shorter than FinVerse's because TiRex runs at about 20 windows/s
on the 8 GB laptop GPU: real business-daily and daily series use origins whose
next date falls in 2024H1 (all 260/365-step actuals exist, data ends 2026-11);
lower frequencies keep every origin from 2020; synthetic series use 21
consecutive origins (one business month) after 1,000 steps of burn-in.
Origins stay consecutive so the Tier-3 rebalancing loop sees a signal on
every rebalance date.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
FINVERSE = PROJECT / "exaone-finverse-like"
PUBLISHED = FINVERSE / "published" / "exaone-forecast.json"

WINDOW = {"Business-daily": 260, "Daily": 365, "Weekly": 52, "Monthly": 12, "Quarterly": 4, "Annual": 4}
HORIZON = {**WINDOW, "Annual": 1}

ARMS = {
    "finstress": {"root": HERE / "data" / "finstress", "eval_start": None},
    "merged": {"root": HERE / "data" / "merged", "eval_start": None},
    "real": {"root": FINVERSE / "data_v2", "eval_start": "2020-01-01"},
    # Period check: the real equity panel in the 2022 bear market (origins whose next date is in 2022).
    "real2022": {"root": FINVERSE / "data_v2", "eval_start": "2022-01-01", "span": ("2022-01-01", "2023-01-01"),
                 "only": ["Equity OHLCV Close__Business-daily"]},
    # FinVerse-style origins over one full year: every business-daily and daily origin with next date in 2023.
    "real2023": {"root": FINVERSE / "data_v2", "eval_start": "2020-01-01",
                 "spans": {"Business-daily": ("2023-01-01", "2024-01-01"), "Daily": ("2023-01-01", "2024-01-01")}},
    # LG's released FinVerse test set (60,232 series), every observed origin from 2020 as in FinVerse.
    # Origins (next date) restricted to four quarters of distinct market conditions, measured in quarter_regimes.py:
    # Q1 2020 crash, Q1 2021 speculative boom, Q2 2022 bear market with rate hikes, Q4 2023 calm rally.
    "finverse": {"root": HERE / "data" / "finverse", "eval_start": "2020-01-01", "observed_origins": True,
                 "quarters": [("2020-01-01", "2020-04-01"), ("2021-01-01", "2021-04-01"),
                              ("2022-04-01", "2022-07-01"), ("2023-10-01", "2024-01-01")],
                 "models": ["exaone", "chronos2", "ttm_r3", "superlinear", "toto2_4m"]},
}
# LG's full span from 2020 on a common date grid: one business-daily origin every 21 business days and one
# daily origin every 30 days, the same dates for every series; lower frequencies keep every origin. IC and the
# pointwise metrics are means over origins, so the sampled grid estimates the full-span values.
ARMS["finverse_monthly"] = {"root": HERE / "data" / "finverse", "eval_start": "2020-01-01", "observed_origins": True,
                            "spans": {}, "stride": {"Business-daily": 21, "Daily": 30},
                            "models": ["exaone", "chronos2", "ttm_r3", "superlinear", "toto2_4m"]}
# Every observed origin from 2020, the windows behind LG's published leaderboard cells.
ARMS["finverse_full"] = {"root": HERE / "data" / "finverse", "eval_start": "2020-01-01", "observed_origins": True,
                         "spans": {}, "models": ["superlinear", "exaone"]}
# LG's origin rule (finverse.check.expected_origins): every grid date from 2020, including origins whose last
# context value is missing, on six small business-daily panels.
ARMS["finverse_lgo"] = {"root": HERE / "data" / "finverse", "eval_start": "2020-01-01", "spans": {},
                        "only": ["Country Index__Business-daily", "FX Pair__Business-daily",
                                 "Treasury Yield__Business-daily", "US Equity Index__Business-daily",
                                 "Bond Total Return Index__Business-daily", "Commodity Spot Bdaily__Business-daily"],
                        "models": ["superlinear", "chronos2", "exaone", "toto2_4m", "ttm_r3", "ttm_r3_plain",
                                   "ttm_r3_nomask_zero", "ttm_r3_nomask_ffill"]}
# LG's origin rule on every evaluated panel; series already forecast in finverse_full are reused from there.
ARMS["finverse_lgfull"] = {"root": HERE / "data" / "finverse", "eval_start": "2020-01-01", "spans": {},
                           "reuse": "finverse_full", "models": ["superlinear", "exaone"]}
# The same run split between the laptop and the TU Ilmenau server (lgfull_split.json): the server takes every panel
# but Equity Close plus a slice of the equity series. All parts write to finverse_lgfull. The equity panel is
# scored whole on the laptop (IC is cross-sectional), the server's panels on the server.
if (HERE / "lgfull_split.json").exists():
    _split = json.loads((HERE / "lgfull_split.json").read_text())
    _eq, _eq_server = _split["equity_panel"], set(_split["server_equity_series"])
    _lgfull = {**ARMS["finverse_lgfull"], "results_from": "finverse_lgfull"}
    ARMS["finverse_lgfull_laptop"] = {**_lgfull, "only": [_eq], "exclude_series": {_eq: _eq_server}}
    ARMS["finverse_lgfull_server"] = {**_lgfull, "only": _split["server_panels"] + [_eq],
                                      "include_series": {_eq: _eq_server}}
    ARMS["finverse_lgfull_server_eval"] = {**_lgfull, "only": _split["server_panels"]}
    ARMS["finverse_lgfull_equity"] = {**_lgfull, "only": [_eq]}
# Same origins with the longest context the released EXAONE reads (512); missing history is left as NaN.
ARMS["finverse_lgo512"] = {**ARMS["finverse_lgo"], "context": {"Business-daily": 512}, "models": ["exaone"]}
ARMS["finverse_eq_monthly"] = {**ARMS["finverse_monthly"], "only": ["Equity OHLCV Close__Business-daily"],
                               "models": ["exaone", "chronos2"], "results_from": "finverse_monthly"}
# Each finverse quarter scored on its own, from the finverse forecasts.
for _lo, _hi in ARMS["finverse"]["quarters"]:
    ARMS[f"finverse_{_lo[:4]}q{int(_lo[5:7]) // 3 + 1}"] = {
        **ARMS["finverse"], "quarters": [(_lo, _hi)], "results_from": "finverse"}
# Every origin whose next date falls in calendar 2021. Stored apart from the quarter run.
ARMS["finverse_2021"] = {"root": HERE / "data" / "finverse", "eval_start": "2020-01-01", "observed_origins": True,
                         "span": ("2021-01-01", "2022-01-01"),
                         "models": ["exaone", "chronos2", "toto2_4m", "superlinear", "ttm_r3"]}
REAL_SPAN = {"Business-daily": ("2024-01-01", "2024-07-01"), "Daily": ("2024-01-01", "2024-07-01")}
SYNTHETIC_CELL = ("Equity OHLCV Close", "Business-daily")
SYNTHETIC_EVAL_STEP = 1000
SYNTHETIC_ORIGINS = 21
MODELS = ["exaone", "chronos2_synth", "reverso_small", "tirex11", "chronos2"]
LABELS = {
    "exaone": "EXAONE Finance",
    "chronos2_synth": "Chronos-2 (Synthetic)",
    "reverso_small": "Reverso (Small)",
    "tirex11": "TiRex-1.1",
    "chronos2": "Chronos-2",
    "ttm_r3": "TTM-R3",
    "superlinear": "Super-Linear",
    "toto2_4m": "Toto-2.0-4M",
}


def arm_models(arm: str) -> list[str]:
    return ARMS[arm].get("models", MODELS)


def load_series(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text().splitlines()[1:]
    dates = [line.split(",")[0] for line in lines]
    values = np.asarray([float(line.split(",")[1]) for line in lines])
    return dates, values


def published_cells(detail: str, frequency: str) -> dict[str, float]:
    data = json.loads(PUBLISHED.read_text())
    cols = data["rank_record_columns"]
    out, unit_level = {}, {}
    for record in data["records"]:
        row = dict(zip(cols, record))
        if row["detail_category"] != detail or row["frequency"] != frequency:
            continue
        (out if row["series_id"] == "*" else unit_level)[row["metric"]] = row["value"]
    return {**unit_level, **out}


def cell_metrics(arm: str, detail: str, frequency: str) -> dict[str, float]:
    if ARMS[arm]["eval_start"] is not None:
        return published_cells(detail, frequency)
    return published_cells(*SYNTHETIC_CELL)


def panels(arm: str) -> list[tuple[str, str, Path]]:
    """(detail, frequency, folder) of every panel in an arm that has scored cells."""
    root = ARMS[arm]["root"]
    out = []
    for path in sorted(root.iterdir()):
        if "__" not in path.name or not path.is_dir():
            continue
        if "only" in ARMS[arm] and path.name not in ARMS[arm]["only"]:
            continue
        detail, frequency = path.name.split("__")
        if cell_metrics(arm, detail, frequency):
            out.append((detail, frequency, path))
    return out


def series_files(arm: str, folder: Path) -> list[Path]:
    """The panel's series CSVs, minus any series this arm leaves to another machine."""
    include = ARMS[arm].get("include_series", {}).get(folder.name)
    exclude = ARMS[arm].get("exclude_series", {}).get(folder.name, set())
    return [f for f in sorted(folder.glob("*.csv"))
            if f.stem not in exclude and (include is None or f.stem in include)]


def origins_for(arm: str, frequency: str, dates: list[str], n: int, window: int, values=None) -> list[int]:
    if ARMS[arm]["eval_start"] is None:
        lo = max(SYNTHETIC_EVAL_STEP, window)
        return [o for o in range(lo - 1, min(lo - 1 + SYNTHETIC_ORIGINS, n - 1))]
    if "quarters" in ARMS[arm]:
        ranges = ARMS[arm]["quarters"]
    else:
        spans = ARMS[arm].get("spans", REAL_SPAN)
        ranges = [ARMS[arm].get("span") or spans.get(frequency, (ARMS[arm]["eval_start"], "9999"))]
    out = [o for o in range(window - 1, n - 1) if any(lo <= dates[o + 1] < hi for lo, hi in ranges)]
    if frequency in ARMS[arm].get("stride", {}):
        grid = date_grid(frequency, ARMS[arm]["stride"][frequency])
        out = [o for o in out if dates[o] in grid]
    if ARMS[arm].get("observed_origins"):
        out = [o for o in out if np.isfinite(values[o])]
    return out


_GRIDS: dict = {}


def date_grid(frequency: str, step: int) -> set[str]:
    """Every ``step``-th weekday (business-daily) or calendar day (daily) from 2019-01-01."""
    if (frequency, step) not in _GRIDS:
        days = np.arange(np.datetime64("2019-01-01"), np.datetime64("2027-01-01"))
        if frequency == "Business-daily":
            days = days[np.is_busday(days)]
        _GRIDS[(frequency, step)] = {str(d) for d in days[::step]}
    return _GRIDS[(frequency, step)]


def result_path(arm: str, model: str, panel: str, stem: str) -> Path:
    return HERE / "results" / ARMS[arm].get("results_from", arm) / model / panel / f"{stem}.npz"


def coverage(values: np.ndarray, origins: list[int], lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-horizon count of actuals inside [lo, hi] and of actuals available."""
    horizon = lo.shape[1]
    hits = np.zeros(horizon)
    count = np.zeros(horizon)
    n = len(values)
    for i, o in enumerate(origins):
        hmax = min(horizon, n - 1 - o)
        if hmax < 1:
            continue
        future = values[o + 1:o + 1 + hmax]
        hits[:hmax] += (future >= lo[i, :hmax]) & (future <= hi[i, :hmax])
        count[:hmax] += np.isfinite(future)
    return hits, count


def save_forecast(path: Path, origins, median, values, quantiles=None, levels=None) -> None:
    """Median path plus band-coverage counts; full quantile paths are too large to keep."""
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if quantiles is not None:
        levels = [round(float(q), 4) for q in levels]
        for name, (a, b) in {"90": (0.05, 0.95), "80": (0.1, 0.9)}.items():
            if a in levels and b in levels:
                hits, count = coverage(values, origins, quantiles[:, levels.index(a)], quantiles[:, levels.index(b)])
                extra[f"hits{name}"], extra[f"count{name}"] = hits, count
    np.savez_compressed(path, origins=np.asarray(origins), median=median.astype(np.float32), **extra)


def done(path: Path, origins) -> bool:
    if not path.exists():
        return False
    try:
        return np.array_equal(np.load(path)["origins"], np.asarray(origins))
    except Exception:
        return False
