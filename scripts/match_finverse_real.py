"""Match anonymized Finverse test series to real prices in data/processed/ by value fingerprint,
then measure how far the Finverse values deviate from the real ones on the overlapping dates.

Read-only. Output: outputs/finverse_vs_real_matches.csv, outputs/finverse_vs_real_summary.csv
"""
import glob, os
import numpy as np, pandas as pd
import pyarrow.ipc as ipc

FV = "data/finverse/test_data/arrow"
ANCHORS = pd.to_datetime(["2025-03-03", "2025-06-02", "2025-09-01", "2025-12-01",
                          "2026-01-05", "2026-02-02", "2026-03-02", "2026-04-01"])

# finverse cell  -> list of data/processed datasets to try
PAIRS = {
    "indiv/equity/equity_ohlcv_close-business_daily": ["sp500_stocks"],
    "indiv/etf/etf_ohlcv_close-business_daily": ["sector_etf", "country_etf", "bond_etf", "broad_etf", "commodity_etf"],
    "inter_country/commodity/future_front-business_daily": ["commodity_futures"],
    "inter_country/commodity/commodity_etf_single-business_daily": ["commodity_etf"],
    "inter_country/commodity/commodity_etf_broad-business_daily": ["commodity_etf"],
    "inter_country/commodity/commodity_etf_thematic-business_daily": ["commodity_etf"],
    "inter_country/foreign_exchange/fx_pair-business_daily": ["fx"],
    "inter_country/market_index/country_index-business_daily": ["indices"],
    "inter_country/market_index/regional_index-business_daily": ["indices"],
    "inter_country/crypto/crypto_pair_close_top_100-daily": ["crypto"],
    "inter_country/crypto/crypto_pair_close_other-daily": ["crypto"],
}


def load(path):
    try:
        return ipc.open_file(path).read_all()
    except Exception:
        return ipc.open_stream(path).read_all()


def to_frame(cell):
    t = load(f"{FV}/{cell}.arrow").to_pandas()
    freq = "B" if "business_daily" in cell else "D"
    out = {}
    for r in t.itertuples():
        idx = pd.date_range(r.start_time, r.end_time, freq=freq)
        v = np.asarray(r.target, dtype=float)
        if len(idx) != len(v):
            continue
        out[r.series_id] = pd.Series(v, index=idx)
    return pd.DataFrame(out)


def main():
    matches, summ = [], []
    real_cache = {}
    for cell, dsets in PAIRS.items():
        fv = to_frame(cell)
        anc = [a for a in ANCHORS if a in fv.index]
        M = fv.loc[anc].to_numpy().T  # (series, anchors)
        found = {}
        for ds in dsets:
            real = real_cache.setdefault(ds, pd.read_parquet(f"data/processed/{ds}.parquet"))
            for tk in real.columns:
                rv = real[tk].reindex(anc).to_numpy()
                if np.isnan(rv).sum() > 2:
                    continue
                with np.errstate(all="ignore"):
                    rel = np.abs(M - rv) / np.abs(rv)
                hit = (rel < 2e-3).sum(1)
                valid = (~np.isnan(rel)).sum(1)
                ok = np.where((hit >= 0.75 * len(anc)) & (valid >= 0.75 * len(anc)))[0]
                for j in ok:
                    sid = fv.columns[j]
                    prev = found.get(sid)
                    if prev is None or hit[j] > prev[2]:
                        found[sid] = (ds, tk, hit[j])
        n_match = 0
        for sid, (ds, tk, _) in found.items():
            a = fv[sid].dropna()
            b = real_cache[ds][tk].reindex(a.index)
            both = pd.concat([a, b], axis=1, keys=["fv", "real"]).dropna()
            if len(both) < 20:
                continue
            rel = (both.fv - both.real).abs() / both.real.abs()
            n_match += 1
            matches.append(dict(cell=cell, series_id=sid, dataset=ds, ticker=tk, n_overlap=len(both),
                                exact_share=float((rel < 1e-6).mean()),
                                within_0p2pct=float((rel < 2e-3).mean()),
                                within_5pct=float((rel < 0.05).mean()),
                                median_rel_err=float(rel.median()), max_rel_err=float(rel.max()),
                                fv_nan_share=float(fv[sid].isna().mean())))
        summ.append(dict(cell=cell, fv_series=fv.shape[1], real_candidates=sum(real_cache[d].shape[1] for d in dsets),
                         matched=n_match))
        print(cell, fv.shape[1], "matched", n_match, flush=True)
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(matches).to_csv("outputs/finverse_vs_real_matches.csv", index=False)
    pd.DataFrame(summ).to_csv("outputs/finverse_vs_real_summary.csv", index=False)
    print(pd.DataFrame(summ).to_string())


if __name__ == "__main__":
    main()
