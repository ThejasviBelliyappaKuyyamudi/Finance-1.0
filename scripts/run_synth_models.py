"""Run models on the synthetic scenarios from synth_sample.py and score vs. the clean truth.
Run from anywhere:  python scripts/run_synth_models.py exaone|chronos|tirex|chronos2|ttm|toto|superlinear [sample_dir]
Reads  <dir>/<scenario>/input_<adapter>.npz + truth.npz. Each model reads its own adapter file (INPUT below);
chronos (Bolt) and tirex have no adapter in synth_sample.py, so they use the NaN-preserving exaone input.
Models: EXAONE-Finance, Chronos-Bolt-base, TiRex, Chronos-2, Granite TTM-r3 (revision 512-336-dec-512-r3),
Toto-2.0-313m (the 1B/2.5B do not fit 4 GB), SuperLinear (point forecast only: q10/q90 are NaN).
Writes <dir>/<scenario>/forecast_<model>.npz (q10, q50, q90 over the 260-day horizon) and <dir>/metrics_<model>.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
HZ = [5, 20, 65, 130, 260]
INPUT = dict(exaone="exaone", chronos="exaone", tirex="exaone", chronos2="chronos2", ttm="ttm_r3", toto="toto",
             superlinear="superlinear")


def make_forecaster(name):
    """Return f(d) -> (n, 3, 260) holding q10, q50, q90, where d is the loaded input_<adapter>.npz (context[, mask])."""
    if name == "exaone":
        from exaone_forecast.finance import from_pretrained
        fc = from_pretrained(device="cuda:0")
        qi = [int(np.argmin([abs(q - v) for q in fc.quantiles])) for v in (0.1, 0.5, 0.9)]
        return lambda d: fc.predict(d["context"], horizon=260, batch_size=64)[:, qi, :]
    if name == "tirex":
        from tirex import load_model
        m = load_model("NX-AI/TiRex", device="cuda", backend="torch")
        def f(d):
            c = d["context"]
            q = m.forecast(c, prediction_length=260, batch_size=64)[0].float().cpu().numpy()   # (n, 260, 9)
            return q[:, :, [0, 4, 8]].transpose(0, 2, 1)
        return f
    if name == "chronos":
        from chronos import BaseChronosPipeline
        m = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cuda", dtype=torch.float32)
        def f(d):
            c = d["context"]
            out = []
            for i in range(0, len(c), 32):                      # small chunks: OOM at large sizes on 4 GB
                q = m.predict_quantiles(torch.tensor(c[i:i + 32]), prediction_length=260,
                                        quantile_levels=[0.1, 0.5, 0.9])[0].float().cpu().numpy()  # (n, 260, 3)
                out.append(q.transpose(0, 2, 1))
            return np.concatenate(out)
        return f
    if name == "chronos2":
        from chronos import Chronos2Pipeline
        m = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
        def f(d):
            q = m.predict_quantiles([torch.tensor(r)[None, :] for r in d["context"]], prediction_length=260,
                                    quantile_levels=[0.1, 0.5, 0.9], batch_size=64)[0]     # list of (1, 260, 3)
            return np.stack([x[0].float().cpu().numpy().T for x in q])
        return f
    if name == "ttm":
        from tsfm_public.models.tinytimemixer import TinyTimeMixerForDecomposedPrediction   # r3 checkpoints are decomposed
        m = TinyTimeMixerForDecomposedPrediction.from_pretrained("ibm-granite/granite-timeseries-ttm-r3",
                                                                 revision="512-336-dec-512-r3").cuda().eval()
        def f(d):
            c, mk = d["context"], d["mask"]
            T = m.config.context_length; pad = T - c.shape[1]                  # 512 - 260: pad left with first value
            # Pad is left UNMASKED (mask 1): masking it (the benchmark adapter's rule) made TTM-r3 degenerate here (NaN point
            # output on some series, 20d error 2x the others on clean data). Real missing days keep mask 0.
            x = np.concatenate([np.repeat(c[:, :1], pad, 1), c], 1); mm = np.concatenate([np.ones((len(c), pad), np.float32), mk], 1)
            out = []
            for i in range(0, len(x), 64):
                with torch.no_grad():
                    o = m(past_values=torch.tensor(x[i:i + 64])[:, :, None].cuda(),
                          past_observed_mask=torch.tensor(mm[i:i + 64])[:, :, None].cuda())
                out.append(o["quantile_outputs"][:, [0, 4, 8], :260, 0].float().cpu().numpy())   # levels .1 .5 .9 of 9
            return np.concatenate(out)
        return f
    if name == "toto":
        from toto2 import Toto2Model
        m = Toto2Model.from_pretrained("Datadog/Toto-2.0-313m").cuda().eval()
        def f(d):
            out = []
            for i in range(0, len(d["context"]), 32):
                t = torch.tensor(d["context"][i:i + 32])[:, None, :].cuda()
                mk = torch.tensor(d["mask"][i:i + 32] > 0)[:, None, :].cuda()
                with torch.no_grad():
                    q = m.forecast({"target": t, "target_mask": mk, "series_ids": torch.zeros(len(t), 1, dtype=torch.long).cuda()},
                                   horizon=260, decode_block_size=768, has_missing_values=True)   # (9, n, 1, 260)
                out.append(q[[0, 4, 8], :, 0, :].permute(1, 0, 2).float().cpu().numpy())
            return np.concatenate(out)
        return f
    if name == "superlinear":
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained("SequentialLearning/SuperLinear", trust_remote_code=True).eval()
        def f(d):
            with torch.no_grad():
                p = m(inputs_embeds=torch.tensor(d["context"])[:, None, :], pred_len=260).logits[:, 0, :].numpy()   # (n, 260)
            return np.stack([np.full_like(p, np.nan), p, np.full_like(p, np.nan)], 1)       # point model: no interval
        return f
    raise ValueError(name)


def score(P, ctx, truth):
    """P (n,3,260). Errors are relative: |log(q50/truth)|; coverage = share of truth inside [q10,q90]."""
    rows = {}
    for h in HZ:
        t, q10, q50, q90 = truth[:, h - 1], P[:, 0, h - 1], P[:, 1, h - 1], P[:, 2, h - 1]
        ok = np.isfinite(q50) & (q50 > 0) & (t > 0)
        no_interval = np.isnan(q10).all()
        rows[f"abs_log_err_h{h}"] = float(np.mean(np.abs(np.log(q50[ok] / t[ok])))) if ok.any() else np.nan
        rows[f"cover80_h{h}"] = np.nan if no_interval else float(np.mean((t >= q10) & (t <= q90)))
    return rows


def main(name, base):
    base = Path(base)
    f = make_forecaster(name)
    res = []
    for sc in sorted(p for p in base.iterdir() if p.is_dir()):
        t0 = time.time()
        d = dict(np.load(sc / f"input_{INPUT[name]}.npz"))
        ctx = d["context"].astype(np.float32); d["context"] = ctx
        truth = np.load(sc / "truth.npz")["truth"]
        P = f(d)
        np.savez_compressed(sc / f"forecast_{name}.npz", q10=P[:, 0], q50=P[:, 1], q90=P[:, 2])
        res.append(dict(model=name, scenario=sc.name, n=len(ctx), **score(P, ctx, truth)))
        print(f"{name} {sc.name}: n={len(ctx)} {time.time() - t0:.0f}s", flush=True)
        torch.cuda.empty_cache()
    pd.DataFrame(res).to_csv(base / f"metrics_{name}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ROOT / "outputs" / "synth" / "sample")
