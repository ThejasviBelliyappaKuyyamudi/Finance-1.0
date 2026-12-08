"""Fingerprint of data/finverse: series count and one SHA-256 over every CSV's path and bytes.

Usage: python check_data.py [expected_sha256]   (exit 1 on mismatch)
"""
import hashlib
import sys
from pathlib import Path

root = Path(__file__).resolve().parent / "data" / "finverse"
h = hashlib.sha256()
files = sorted(root.glob("*/*.csv"))
for f in files:
    h.update(str(f.relative_to(root)).encode())
    h.update(f.read_bytes())
digest = h.hexdigest()
print(f"{len(files)} series, sha256 {digest}")
if len(sys.argv) > 1 and sys.argv[1] != digest:
    print("MISMATCH: data/finverse differs from the laptop's copy")
    sys.exit(1)
