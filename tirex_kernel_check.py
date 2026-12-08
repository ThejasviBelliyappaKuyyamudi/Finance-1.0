"""Compare TiRex's CUDA (xLSTM kernel) backend with its torch backend: same forecasts, speed."""

import time

import numpy as np
import torch
from tirex import load_model

from common import FINVERSE, load_series

_, y = load_series(FINVERSE / "data_v2" / "Equity OHLCV Close__Business-daily" / "AAPL.csv")
origins = np.arange(len(y) - 1300, len(y) - 276)
x = torch.as_tensor(np.stack([y[o - 259:o + 1] for o in origins]), dtype=torch.float32)

out = {}
for backend in ("torch", "cuda"):
    m = load_model("NX-AI/TiRex-1.1-gifteval", device="cuda", backend=backend)
    m.forecast(x[:8], prediction_length=260, batch_size=8, output_type="numpy")
    torch.cuda.synchronize()
    t = time.time()
    q, _ = m.forecast(x, prediction_length=260, batch_size=512, output_type="numpy")
    torch.cuda.synchronize()
    out[backend] = np.asarray(q)
    print(f"{backend}: {len(x) / (time.time() - t):.0f} windows/s", flush=True)
    del m
    torch.cuda.empty_cache()

rel = np.abs(out["cuda"] - out["torch"]) / np.abs(out["torch"])
print(f"relative difference: median {np.median(rel):.2e}, 99th pct {np.quantile(rel, 0.99):.2e}, max {rel.max():.2e}")
