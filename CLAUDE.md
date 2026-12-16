# Local setup notes
- Use the project venv: `source .venv/bin/activate` (Python 3.12, torch + `exaone_forecast[finance]` installed editable).
- Weights are cached in `~/.cache/huggingface` (Finance + Demand).
- GPU is a GTX 1650 (4 GB); `from_pretrained()` works on `cuda:0`, fall back to `device="cpu"` on OOM.
- Both models installed (`[all]`) and weights cached (~2.1 GB total); pandas + matplotlib also installed. Examples: `domains/finance/quickstart.py`, `domains/demand/quickstart.py`.
- Weights are non-commercial use only.
