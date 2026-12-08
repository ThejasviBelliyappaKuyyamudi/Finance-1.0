"""Zero-shot adapters around each model's own released inference API.

Each adapter maps a batch of contexts ``(B, L)`` to a median path ``(B, H)``
and, where the model has them, quantile paths ``(B, Q, H)`` with their levels.
No model code or weights are changed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

REVERSO = Path(__file__).resolve().parent / "ext" / "reverso"


class Chronos2:
    def __init__(self, repo: str):
        from chronos import Chronos2Pipeline

        self.pipe = Chronos2Pipeline.from_pretrained(repo, device_map="cuda")
        self.levels = [float(q) for q in self.pipe.quantiles]
        self.batch = 256

    def predict(self, contexts: np.ndarray, horizon: int):
        preds = self.pipe.predict(
            [torch.as_tensor(c, dtype=torch.float32) for c in contexts],
            prediction_length=horizon,
            batch_size=self.batch,
        )
        q = torch.stack([p[0] for p in preds]).float().cpu().numpy()  # (B, Q, H)
        return q[:, self.levels.index(0.5)], q, self.levels


class TiRex:
    def __init__(self, repo: str = "NX-AI/TiRex-1.1-gifteval"):
        from tirex import load_model

        # TiRex's default CUDA backend; its xLSTM kernels need the CUDA 13.2 toolchain from env.sh.
        self.model = load_model(repo, device="cuda", backend="cuda")
        self.levels = [round(0.1 * k, 1) for k in range(1, 10)]
        self.batch = 512

    def predict(self, contexts: np.ndarray, horizon: int):
        quantiles, _ = self.model.forecast(
            context=torch.as_tensor(contexts, dtype=torch.float32),
            prediction_length=horizon,
            batch_size=self.batch,
            output_type="numpy",
        )
        q = np.transpose(np.asarray(quantiles), (0, 2, 1))  # (B, Q, H)
        return q[:, self.levels.index(0.5)], q, self.levels


class Reverso:
    """Mirrors the context preparation of the authors' example/eval_gift.py."""

    def __init__(self, size: str = "reverso_small"):
        from reverso_torch import forecast, load_model

        ckpt = REVERSO / "checkpoints" / size
        self.model, self.cfg = load_model(str(ckpt / "checkpoint.pth"), str(ckpt / "args.json"), device="cuda")
        self._forecast = forecast
        self.batch = 512

    def _prepare(self, contexts: np.ndarray) -> torch.Tensor:
        L = self.cfg.seq_len
        out = []
        for c in contexts:
            c = np.asarray(c, dtype=np.float32)
            if np.isnan(c).any():
                ok = ~np.isnan(c)
                c = np.interp(np.arange(len(c)), np.where(ok)[0], c[ok]) if ok.sum() >= 2 else np.nan_to_num(c)
            if len(c) < L:
                c = np.concatenate([np.full(L - len(c), c[0], dtype=np.float32), c])
            out.append(c[-L:])
        return torch.tensor(np.stack(out), device="cuda", dtype=torch.float32).unsqueeze(-1)

    def predict(self, contexts: np.ndarray, horizon: int):
        meds = []
        for s in range(0, len(contexts), self.batch):
            x = self._prepare(contexts[s:s + self.batch])
            y = self._forecast(self.model, x, horizon, self.cfg.seq_len, self.cfg.output_token_len, use_amp=True)
            meds.append(y.squeeze(-1).float().cpu().numpy())
        return np.concatenate(meds), None, None


def _interpolate(c: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(c)
    if ok.all():
        return c
    return np.interp(np.arange(len(c)), np.where(ok)[0], c[ok]) if ok.sum() >= 2 else np.nan_to_num(c)


class Toto2:
    """Mirrors the authors' GluonTS wrapper (``Toto2GluonTSModelConfig`` defaults): NaNs forward-filled and
    masked, the context left-padded to a whole number of patches and masked."""

    def __init__(self, repo: str = "Datadog/Toto-2.0-4m"):
        from toto2 import Toto2Model
        from toto2.configuration import Toto2GluonTSModelConfig
        from toto2.model import ffill_imputation

        self.model = Toto2Model.from_pretrained(repo).to("cuda").eval()
        self.cfg = Toto2GluonTSModelConfig
        self._ffill = ffill_imputation
        self.patch = self.model.config.patch_size
        self.levels = [round(0.1 * k, 1) for k in range(1, 10)]
        self.batch = 1024

    @torch.no_grad()
    def predict(self, contexts: np.ndarray, horizon: int):
        out = []
        for s in range(0, len(contexts), self.batch):
            c = np.asarray(contexts[s:s + self.batch], dtype=np.float32)
            observed = ~np.isnan(c)
            c = self._ffill(c).astype(np.float32)
            pad = -c.shape[1] % self.patch
            c = np.pad(c, ((0, 0), (pad, 0)))
            observed = np.pad(observed, ((0, 0), (pad, 0)))
            x = torch.as_tensor(c, device="cuda").unsqueeze(1)
            mask = torch.as_tensor(observed, device="cuda").unsqueeze(1)
            q = self.model.forecast(
                {"target": x, "target_mask": mask,
                 "series_ids": torch.zeros(x.shape[:2], dtype=torch.long, device="cuda")},
                horizon,
                decode_block_size=self.cfg.decode_block_size,
                has_missing_values=self.cfg.has_missing_values,
                scaler_fallback_min_obs=self.cfg.scaler_fallback_min_obs,
                quantile_real_cap_k=self.cfg.quantile_real_cap_k,
            )
            out.append(q[:, :, 0].permute(1, 0, 2).float().cpu().numpy())  # (B, Q, H)
        q = np.concatenate(out)
        return q[:, self.levels.index(0.5)], q, self.levels


class TTM:
    """IBM's ``get_model`` picks the TTM-R3 revision for each (context, horizon). No R3 revision has a
    context <= 260 with a horizon >= 260, so ``force_return="zeropad"`` returns a longer-context model.
    Literal zeros shift its forecasts even when masked (1-month median/last 1.20 vs 1.01 with a real
    512-day context), so the pad repeats the first value instead, and padding and NaNs are masked out.

    The other modes hand the context over at its own length and let the model left-pad it with zeros:
    "plain" zeroes NaNs and passes the observed mask; "nomask_zero" and "nomask_ffill" pass no mask, so the
    model counts its zero pad as data, with NaNs zeroed or forward-filled."""

    def __init__(self, repo: str = "ibm-granite/granite-timeseries-ttm-r3", mode: str = "edge"):
        self.repo = repo
        self.mode = mode
        self.cache = {}
        self.batch = 1024

    def _model(self, context: int, horizon: int):
        if (context, horizon) not in self.cache:
            from tsfm_public.toolkit.get_model import get_model

            model = get_model(self.repo, context_length=context, prediction_length=horizon, force_return="zeropad")
            self.cache[(context, horizon)] = model.to("cuda").eval()
        return self.cache[(context, horizon)]

    @torch.no_grad()
    def predict(self, contexts: np.ndarray, horizon: int):
        # The quantile head instance-normalises over the horizon, which fails for a 1-step (Annual) horizon.
        model = self._model(contexts.shape[1], max(horizon, 2))
        length = model.config.context_length
        levels = [round(float(q), 4) for q in model.config.quantile_levels]
        meds, qs = [], []
        for s in range(0, len(contexts), self.batch):
            c = np.asarray(contexts[s:s + self.batch], dtype=np.float32)[:, -length:]
            observed = ~np.isnan(c)
            if self.mode == "edge":
                pad = length - c.shape[1]
                c = np.stack([_interpolate(row) for row in c]).astype(np.float32)
                c = np.pad(c, ((0, 0), (pad, 0)), mode="edge")
                observed = np.pad(observed, ((0, 0), (pad, 0)))
            elif self.mode == "nomask_ffill":
                c = pd.DataFrame(c.T).ffill().to_numpy().T
            c = np.nan_to_num(c, nan=0.0).astype(np.float32)
            mask = None if self.mode.startswith("nomask") else torch.as_tensor(observed, device="cuda").unsqueeze(-1)
            out = model(past_values=torch.as_tensor(c, device="cuda").unsqueeze(-1), past_observed_mask=mask)
            q = out.quantile_outputs[..., :horizon, 0].float().cpu().numpy()  # (B, Q, H)
            qs.append(q)
        q = np.concatenate(qs)
        return q[:, levels.index(0.5)], q, levels


class SuperLinear:
    """The model card's call; it takes no missing values, so gaps are linearly interpolated as for Reverso."""

    def __init__(self, repo: str = "SequentialLearning/SuperLinear"):
        from transformers import AutoModelForCausalLM

        self.model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True).to("cuda").eval()
        self.batch = 1024

    @torch.no_grad()
    def predict(self, contexts: np.ndarray, horizon: int):
        out = []
        for s in range(0, len(contexts), self.batch):
            x = np.stack([_interpolate(np.asarray(c, dtype=np.float64)) for c in contexts[s:s + self.batch]])
            x = torch.as_tensor(x, dtype=torch.float32, device="cuda").unsqueeze(1)
            y = self.model(inputs_embeds=x, pred_len=horizon).logits
            out.append(y.reshape(len(x), -1)[:, :horizon].float().cpu().numpy())
        return np.concatenate(out), None, None


def load(name: str):
    if name == "chronos2":
        return Chronos2("amazon/chronos-2")
    if name == "chronos2_synth":
        return Chronos2("autogluon/chronos-2-synth")
    if name == "tirex11":
        return TiRex()
    if name == "reverso_small":
        return Reverso()
    if name == "toto2_4m":
        return Toto2()
    if name == "superlinear":
        return SuperLinear()
    if name == "ttm_r3":
        return TTM()
    if name.startswith("ttm_r3_"):
        return TTM(mode=name.removeprefix("ttm_r3_"))
    raise ValueError(name)
