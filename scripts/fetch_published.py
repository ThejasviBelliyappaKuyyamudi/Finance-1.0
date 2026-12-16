"""Stage 6: download LG's public FinVerse leaderboard results (all models) -> data/published/models/<model>/{result,config}.json
Source: https://huggingface.co/spaces/LG-AI-Research/FinVerse (results/index.json lists the models). Resumable. Run: python fetch_published.py"""
import json
import requests
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "published" / "models"
BASE = "https://huggingface.co/spaces/LG-AI-Research/FinVerse/resolve/main/"
ix = json.load(open(ROOT / "data" / "published" / "index.json"))["models"]
for m in ix:
    d = OUT / m["model"]
    d.mkdir(parents=True, exist_ok=True)
    for key, name in [("path", "result.json"), ("config_path", "config.json")]:
        f = d / name
        if f.exists() and f.stat().st_size > 0:
            continue
        r = requests.get(BASE + m[key], timeout=120)
        r.raise_for_status()
        f.write_bytes(r.content)
    print(m["model"], (d / "result.json").stat().st_size, flush=True)
