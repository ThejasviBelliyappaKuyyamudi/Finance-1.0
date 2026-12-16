"""Stage 2a: download raw DAILY data from public sources into data/raw/ (untouched).

Run:  python scripts/fetch_data.py
Writes data/raw/* and data/raw/manifest.json, then regenerates DATA_SOURCES.md.
Nothing is simulated: every value comes from the listed API/URL. Failures are
recorded in the manifest, never silently replaced.
"""
import datetime as dt
import io
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
START = "2015-01-01"
UA = {"User-Agent": "research-script/0.1"}
MANIFEST = json.load(open(RAW / "manifest.json")) if (RAW / "manifest.json").exists() else []


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def add(dataset, source, call, ts, file, n, first, last, failed, note=""):
    MANIFEST.append(dict(dataset=dataset, source=source, call=call, downloaded_utc=ts, file=str(file),
                         n_series=n, first_date=str(first), last_date=str(last), failed=failed, note=note))
    json.dump(MANIFEST, open(RAW / "manifest.json", "w"), indent=1)
    print(f"[{dataset}] series={n} {first}..{last} failed={len(failed)}", flush=True)


# ---------------------------------------------------------------- yfinance
def yf_group(name, tickers, note=""):
    import yfinance as yf
    ts = now()
    frames, failed = [], []
    tickers = list(dict.fromkeys(tickers))
    for i in range(0, len(tickers), 50):
        batch = tickers[i:i + 50]
        df = yf.download(batch, start=START, interval="1d", auto_adjust=False, actions=False,
                         group_by="ticker", progress=False, threads=True)
        for t in batch:
            try:
                d = df[t].dropna(how="all")
            except KeyError:
                d = pd.DataFrame()
            if d.empty:
                failed.append(t)
                continue
            d = d.rename(columns=str.lower).rename(columns={"adj close": "adj_close"})
            d.index.name = "date"
            d["ticker"] = t
            frames.append(d.reset_index())
        time.sleep(1)
    out = pd.concat(frames, ignore_index=True)
    f = RAW / f"yf_{name}.parquet"
    out.to_parquet(f)
    add(name, "Yahoo Finance via yfinance " + __import__("yfinance").__version__,
        f"yfinance.download(tickers, start={START}, interval='1d', auto_adjust=False) in batches of 50",
        ts, f, out.ticker.nunique(), out.date.min().date(), out.date.max().date(), failed, note)


def sp500_tickers():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    ts = now()
    html = requests.get(url, headers=UA, timeout=30).text
    (RAW / "sp500_wikipedia.html").write_text(html)
    tab = pd.read_html(io.StringIO(html))[0]
    tab.to_csv(RAW / "sp500_constituents.csv", index=False)
    add("sp500_constituents_list", "Wikipedia", url, ts, RAW / "sp500_constituents.csv", len(tab), "-", "-", [],
        "CURRENT membership: survivorship bias (stocks removed from the index before today are absent)")
    return [s.replace(".", "-") for s in tab["Symbol"]]


SECTOR_ETF = "XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY".split()
COUNTRY_ETF = ("EWJ EWG EWU EWZ EWY EWT EWA EWC EWH EWS EWW EWI EWP EWQ EWL EWD EWN EWM EWK EIDO INDA FXI "
               "MCHI EZA TUR THD EPOL EWO EIRL ECH ARGT").split()
COMMODITY_ETF = "GLD SLV USO UNG DBC DBA CPER PPLT PALL WEAT CORN SOYB UGA DBB DBE".split()
BOND_ETF = "TLT IEF SHY LQD HYG AGG TIP MUB EMB BND IEI TLH VCIT VCSH BIL".split()
BROAD_ETF = "SPY QQQ IWM DIA VTI VEA VWO MDY IJR EFA EEM".split()
INDICES = ("^GSPC ^DJI ^IXIC ^RUT ^FTSE ^GDAXI ^FCHI ^N225 ^HSI ^STOXX50E ^BVSP ^KS11 ^AXJO ^GSPTSE "
           "^NSEI ^VIX ^MXX ^TWII ^STI ^IBEX ^AEX ^SSMI").split()
FX = ("EURUSD=X JPY=X GBPUSD=X AUDUSD=X NZDUSD=X EURJPY=X GBPJPY=X CHF=X CAD=X CNY=X INR=X MXN=X KRW=X "
      "BRL=X ZAR=X TRY=X SEK=X NOK=X SGD=X HKD=X EURGBP=X EURCHF=X AUDJPY=X").split()
FUTURES = ("GC=F SI=F CL=F NG=F HG=F ZC=F ZW=F ZS=F KC=F CC=F SB=F CT=F PL=F PA=F BZ=F HO=F RB=F LE=F "
           "HE=F OJ=F ZL=F ZM=F ZO=F ZR=F").split()

# ---------------------------------------------------------------- Binance
CRYPTO = ("BTC ETH BNB XRP ADA DOGE SOL TRX LTC LINK DOT AVAX ATOM ETC XLM BCH UNI NEAR ALGO FIL VET ICP AAVE "
          "EOS XMR XTZ THETA SAND MANA AXS GRT FTM EGLD HBAR APE CHZ ENJ BAT ZEC DASH NEO IOTA ZIL ONT KAVA "
          "COMP SNX YFI CRV").split()
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "n_trades",
         "taker_base", "taker_quote", "ignore"]


def binance():
    ts, base, failed, frames = now(), "https://api.binance.com/api/v3/klines", [], []
    start_ms = int(pd.Timestamp(START, tz="UTC").timestamp() * 1000)
    for c in CRYPTO:
        sym, cur, rows = f"{c}USDT", start_ms, []
        try:
            while True:
                r = requests.get(base, params=dict(symbol=sym, interval="1d", startTime=cur, limit=1000),
                                 headers=UA, timeout=30)
                r.raise_for_status()
                k = r.json()
                if not k:
                    break
                rows += k
                cur = k[-1][0] + 1
                if len(k) < 1000:
                    break
                time.sleep(0.2)
        except Exception as e:
            failed.append(f"{sym}: {e}")
            continue
        if not rows:
            failed.append(f"{sym}: empty")
            continue
        d = pd.DataFrame(rows, columns=KCOLS)
        d["symbol"] = sym
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["open_time"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    f = RAW / "binance_klines_1d.parquet"
    out.to_parquet(f)
    add("crypto", "Binance spot REST API", f"GET {base}?symbol=<SYM>USDT&interval=1d&startTime={START} (paginated, limit=1000)",
        ts, f, out.symbol.nunique(), out.date.min().date(), out.date.max().date(), failed,
        "Pair list is a fixed list chosen by me (well-known large coins), not a point-in-time top-N")
    # last candle may be an incomplete day: noted for processing


# ---------------------------------------------------------------- FRED
FRED = ("DGS1MO DGS3MO DGS6MO DGS1 DGS2 DGS3 DGS5 DGS7 DGS10 DGS20 DGS30 T10Y2Y T10Y3M T10YIE T5YIE T5YIFR "
        "DFII10 BAMLC0A0CM BAMLH0A0HYM2 BAMLC0A4CBBB BAMLEMCBPIOAS DAAA DBAA DFF SOFR DEXUSEU DEXJPUS DEXUSUK "
        "DEXCHUS DEXCAUS DEXSZUS DEXINUS DEXMXUS DEXKOUS DEXBZUS DEXSFUS DEXTHUS DEXTAUS DTWEXBGS "
        "DCOILWTICO DCOILBRENTEU DHHNGSP DGASNYH DJFUELUSGULF VIXCLS OVXCLS GVZCLS RVXCLS "
        "NASDAQCOM WILL5000PR DEXDNUS DEXHKUS DEXMAUS DEXNOUS DEXSDUS DEXSIUS DEXUSAL DEXUSNZ").split()


def fred():
    ts, d = now(), RAW / "fred"
    d.mkdir(exist_ok=True)
    failed, firsts, lasts, n = [], [], [], 0
    for s in FRED:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd={START}"
        try:
            r = requests.get(url, timeout=30)  # default UA: FRED throttles custom ones
            r.raise_for_status()
            if not r.text.startswith(("DATE", "observation_date")):
                raise ValueError("unexpected body")
            (d / f"{s}.csv").write_text(r.text)
            df = pd.read_csv(io.StringIO(r.text))
            firsts.append(df.iloc[0, 0])
            lasts.append(df.iloc[-1, 0])
            n += 1
        except Exception as e:
            failed.append(f"{s}: {e}")
        time.sleep(0.3)
    add("fred_daily", "FRED (St. Louis Fed), public fredgraph CSV endpoint (no API key)",
        f"GET https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>&cosd={START}", ts, d, n,
        min(firsts), max(lasts), failed,
        "Raw CSVs kept verbatim; '.' means no observation. Some FRED series are subject to revisions/licensing.")


def write_sources():
    L = ["# DATA_SOURCES", "", "All data below was downloaded by `scripts/fetch_data.py` (daily frequency only). "
         "Raw files are in `data/raw/` and never edited. No simulated or made-up data.", "",
         "| dataset | source | call | downloaded | file | series | first | last | failed |", "|---|---|---|---|---|---|---|---|---|"]
    for m in MANIFEST:
        L.append(f"| {m['dataset']} | {m['source']} | `{m['call']}` | {m['downloaded_utc']} | `{Path(m['file']).relative_to(ROOT)}` "
                 f"| {m['n_series']} | {m['first_date']} | {m['last_date']} | {len(m['failed'])} |")
    L += ["", "## Notes"] + [f"- **{m['dataset']}**: {m['note']}" for m in MANIFEST if m["note"]]
    L += ["", "## Failed downloads (not substituted)"]
    for m in MANIFEST:
        if m["failed"]:
            L.append(f"- {m['dataset']}: " + ", ".join(m["failed"]))
    (ROOT / "DATA_SOURCES.md").write_text("\n".join(L) + "\n")


def done(name):
    return any(m["dataset"] == name for m in MANIFEST)


if __name__ == "__main__":
    if not done("sp500_stocks"):
        yf_group("sp500_stocks", sp500_tickers(), "Close = unadjusted for dividends (split-adjusted by Yahoo); adj_close also saved")
    for name, lst, note in [("sector_etf", SECTOR_ETF, ""), ("country_etf", COUNTRY_ETF, ""), ("commodity_etf", COMMODITY_ETF, ""),
                            ("bond_etf", BOND_ETF, ""), ("broad_etf", BROAD_ETF, ""), ("indices", INDICES, ""), ("fx", FX, ""),
                            ("commodity_futures", FUTURES, "Yahoo continuous front-month futures; roll gaps are not adjusted")]:
        if not done(name):
            yf_group(name, lst, note)
    if not done("crypto"):
        binance()
    if not done("fred_daily"):
        fred()
    write_sources()
    print("done")
