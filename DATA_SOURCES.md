# DATA_SOURCES

All data below was downloaded by `scripts/fetch_data.py` (daily frequency only). Raw files are in `data/raw/` and never edited. No simulated or made-up data.

| dataset | source | call | downloaded | file | series | first | last | failed |
|---|---|---|---|---|---|---|---|---|
| sp500_constituents_list | Wikipedia | `https://en.wikipedia.org/wiki/List_of_S%26P_500_companies` | 2026-11-20 19:58:38 UTC | `data/raw/sp500_constituents.csv` | 503 | - | - | 0 |
| sp500_stocks | Yahoo Finance via yfinance 1.8.0 | `yfinance.download(tickers, start=2015-01-01, interval='1d', auto_adjust=False) in batches of 50` | 2026-11-20 19:59:13 UTC | `data/raw/yf_sp500_stocks.parquet` | 503 | 2015-01-02 | 2026-11-20 | 0 |
| sector_etf | Yahoo Finance via yfinance 1.8.0 | `yfinance.download(tickers, start=2015-01-01, interval='1d', auto_adjust=False) in batches of 50` | 2026-11-20 19:59:15 UTC | `data/raw/yf_sector_etf.parquet` | 11 | 2015-01-02 | 2026-11-20 | 0 |
| country_etf | Yahoo Finance via yfinance 1.8.0 | `yfinance.download(tickers, start=2015-01-01, interval='1d', auto_adjust=False) in batches of 50` | 2026-11-20 19:59:17 UTC | `data/raw/yf_country_etf.parquet` | 31 | 2015-01-02 | 2026-11-20 | 0 |
| commodity_etf | Yahoo Finance via yfinance 1.8.0 | `yfinance.download(tickers, start=2015-01-01, interval='1d', auto_adjust=False) in batches of 50` | 2026-11-20 19:59:19 UTC | `data/raw/yf_commodity_etf.parquet` | 15 | 2015-01-02 | 2026-11-20 | 0 |
| bond_etf | Yahoo Finance via yfinance 1.8.0 | `yfinance.download(tickers, start=2015-01-01, interval='1d', auto_adjust=False) in batches of 50` | 2026-11-20 19:59:21 UTC | `data/raw/yf_bond_etf.parquet` | 15 | 2015-01-02 | 2026-11-20 | 0 |
| broad_etf | Yahoo Finance via yfinance 1.8.0 | `yfinance.download(tickers, start=2015-01-01, interval='1d', auto_adjust=False) in batches of 50` | 2026-11-20 19:59:23 UTC | `data/raw/yf_broad_etf.parquet` | 11 | 2015-01-02 | 2026-11-20 | 0 |
| indices | Yahoo Finance via yfinance 1.8.0 | `yfinance.download(tickers, start=2015-01-01, interval='1d', auto_adjust=False) in batches of 50` | 2026-11-20 19:59:25 UTC | `data/raw/yf_indices.parquet` | 22 | 2015-01-02 | 2026-11-20 | 0 |
| fx | Yahoo Finance via yfinance 1.8.0 | `yfinance.download(tickers, start=2015-01-01, interval='1d', auto_adjust=False) in batches of 50` | 2026-11-20 19:59:27 UTC | `data/raw/yf_fx.parquet` | 23 | 2015-01-01 | 2026-11-20 | 0 |
| commodity_futures | Yahoo Finance via yfinance 1.8.0 | `yfinance.download(tickers, start=2015-01-01, interval='1d', auto_adjust=False) in batches of 50` | 2026-11-20 19:59:29 UTC | `data/raw/yf_commodity_futures.parquet` | 24 | 2015-01-02 | 2026-11-20 | 0 |
| crypto | Binance spot REST API | `GET https://api.binance.com/api/v3/klines?symbol=<SYM>USDT&interval=1d&startTime=2015-01-01 (paginated, limit=1000)` | 2026-11-20 20:01:07 UTC | `data/raw/binance_klines_1d.parquet` | 49 | 2017-08-17 | 2026-11-20 | 0 |
| fred_daily | FRED (St. Louis Fed), public fredgraph CSV endpoint (no API key) | `GET https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>&cosd=2015-01-01` | 2026-11-20 20:16:26 UTC | `data/raw/fred` | 57 | 2015-01-01 | 2026-11-19 | 1 |

## Notes
- **sp500_constituents_list**: CURRENT membership: survivorship bias (stocks removed from the index before today are absent)
- **sp500_stocks**: Close = unadjusted for dividends (split-adjusted by Yahoo); adj_close also saved [manifest rebuilt after an interrupted run; time = file mtime]
- **sector_etf**:  [manifest rebuilt after an interrupted run; time = file mtime]
- **country_etf**:  [manifest rebuilt after an interrupted run; time = file mtime]
- **commodity_etf**:  [manifest rebuilt after an interrupted run; time = file mtime]
- **bond_etf**:  [manifest rebuilt after an interrupted run; time = file mtime]
- **broad_etf**:  [manifest rebuilt after an interrupted run; time = file mtime]
- **indices**:  [manifest rebuilt after an interrupted run; time = file mtime]
- **fx**:  [manifest rebuilt after an interrupted run; time = file mtime]
- **commodity_futures**: Yahoo continuous front-month futures; roll gaps are not adjusted [manifest rebuilt after an interrupted run; time = file mtime]
- **crypto**: Pair list is a fixed list chosen by me (well-known large coins), not a point-in-time top-N [manifest rebuilt after an interrupted run; time = file mtime]
- **fred_daily**: Raw CSVs kept verbatim; '.' means no observation. Some FRED series are subject to revisions/licensing.

## Failed downloads (not substituted)
- fred_daily: WILL5000PR: 404 Client Error: Not Found for url: https://fred.stlouisfed.org/graph/fredgraph.csv?id=WILL5000PR&cosd=2015-01-01
