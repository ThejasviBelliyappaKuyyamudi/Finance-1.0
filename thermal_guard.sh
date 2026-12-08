#!/usr/bin/env bash
# Pause run.py (SIGSTOP) when the CPU package or GPU gets hot, resume (SIGCONT) once cooled.
CPU_HOT=90; CPU_OK=80; GPU_HOT=85; GPU_OK=78
zone=$(grep -l x86_pkg_temp /sys/class/thermal/thermal_zone*/type | head -1 | xargs dirname)
paused=0
while true; do
  cpu=$(( $(cat "$zone/temp") / 1000 ))
  gpu=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
  gpu=${gpu:-0}
  pids=$(pgrep -f "run.py --model")
  if [ $paused = 0 ] && { [ "$cpu" -ge $CPU_HOT ] || [ "$gpu" -ge $GPU_HOT ]; }; then
    [ -n "$pids" ] && kill -STOP $pids; paused=1
    echo "$(date +%T) pause cpu=$cpu gpu=$gpu"
  elif [ $paused = 1 ] && [ "$cpu" -le $CPU_OK ] && [ "$gpu" -le $GPU_OK ]; then
    [ -n "$pids" ] && kill -CONT $pids; paused=0
    echo "$(date +%T) resume cpu=$cpu gpu=$gpu"
  fi
  echo "$(date +%T) cpu=$cpu gpu=$gpu paused=$paused" > logs/thermal_now.txt
  sleep 5
done
