#!/usr/bin/env bash
# Usage: thermal_guard_restart.sh <unit> <command>...
# Stop the run unit when the CPU package or GPU gets hot and start it again once cooled.
# A SIGSTOPped run keeps its CUDA context and holds the GPU at ~21 W (P3), so the laptop barely
# cools; stopping frees the GPU (P8, ~7 W). Cached series are skipped on restart.
# Turbo holds the CPU at its own 100 C limit. That is the chip throttling itself.
# Stop only when the GPU stays hot, which is what forced the earlier shutdown.
CPU_HOT=100; CPU_OK=70; GPU_HOT=83; GPU_OK=60
unit=$1; shift
cd "$(dirname "$0")"
zone=$(grep -l x86_pkg_temp /sys/class/thermal/thermal_zone*/type | head -1 | xargs dirname)
stopped=0
hot_for=0
while true; do
  cpu=$(( $(cat "$zone/temp") / 1000 ))
  gpu=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
  gpu=${gpu:-0}
  if [ $stopped = 0 ] && ! systemctl --user is-active -q "$unit"; then
    echo "$(date +%T) $unit finished"; exit 0
  fi
  if [ "$gpu" -ge $GPU_HOT ]; then
    hot_for=$((hot_for + 1))
  else
    hot_for=0
  fi
  # A single sample spikes while the model loads. Stop only after 15 seconds of heat.
  if [ $stopped = 0 ] && [ "$hot_for" -ge 3 ]; then
    systemctl --user stop "$unit"; stopped=1
    echo "$(date +%T) stop cpu=$cpu gpu=$gpu"
  elif [ $stopped = 1 ] && [ "$cpu" -le $CPU_OK ] && [ "$gpu" -le $GPU_OK ]; then
    systemctl --user reset-failed "$unit" 2>/dev/null
    systemd-run --user --unit="$unit" --working-directory="$PWD" "$@"; stopped=0
    echo "$(date +%T) restart cpu=$cpu gpu=$gpu"
  fi
  echo "$(date +%T) cpu=$cpu gpu=$gpu stopped=$stopped" > logs/thermal_now.txt
  sleep 5
done
