"""EXAONE forecasts per second on this GPU, through the released package's own predict().

Business-daily cells (260-step context, 260 ahead) are 92% of the 12.9M forecasts; quarterly (4 ahead) most of
the rest. EXAONE pads every context to 512 internally, so the values do not change the speed.
"""
import time

import numpy as np
import torch
from exaone_forecast.finance import from_pretrained

fc = from_pretrained(device="cuda:0")
rng = np.random.default_rng(0)
print(torch.cuda.get_device_name(0))
for context, horizon in ((260, 260), (4, 4)):
    ctx = np.cumsum(rng.standard_normal((4096, context)), 1).astype(np.float32) + 100
    for batch in (256, 512, 1024, 2048):
        try:
            fc.predict(list(ctx[:batch]), horizon, batch_size=batch)
            torch.cuda.synchronize()
            t = time.time()
            fc.predict(list(ctx), horizon, batch_size=batch)
            torch.cuda.synchronize()
            rate = len(ctx) / (time.time() - t)
            print(f"context {context:3d} horizon {horizon:3d} batch {batch:4d}: {rate:6.0f}/s  "
                  f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        except torch.OutOfMemoryError:
            print(f"context {context} batch {batch}: out of memory", flush=True)
            torch.cuda.empty_cache()
