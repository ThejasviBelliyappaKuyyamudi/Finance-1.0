#!/usr/bin/env bash
# One GPU job at a time, fast models first. Cached series are skipped.
cd "$(dirname "$0")"
./run_all.sh finstress chronos2 chronos2_synth exaone reverso_small
./run_all.sh merged chronos2 chronos2_synth exaone reverso_small
./run_all.sh real tirex11
./run_all.sh finstress tirex11
./run_all.sh merged tirex11
