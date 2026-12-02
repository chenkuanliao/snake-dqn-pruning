#!/usr/bin/env bash
# Poll a launched phase and exit with a reason as soon as something needs attention.
# Usage: scripts/watch_phase.sh <unit> <log file> [service memory alert GB] [min free GB]
unit=$1; log=$2; mem_alert=${3:-12}; free_min=${4:-4}
while true; do
  state=$(systemctl --user show -p ActiveState --value "$unit")
  mem=$(systemctl --user show -p MemoryCurrent --value "$unit")
  avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if grep -q "FAILED" "$log"; then echo "ALERT failed job: $(grep FAILED "$log" | tail -3)"; exit 1; fi
  if [ "$state" != "active" ]; then echo "STOPPED state=$state; last: $(tail -2 "$log")"; exit 0; fi
  case "$mem" in ''|*[!0-9]*) mem=0 ;; esac  # "[not set]" while starting or stopping
  mem_gb=$(( mem / 1073741824 ))
  if [ "$mem_gb" -ge "$mem_alert" ]; then echo "ALERT service memory ${mem_gb}GB"; exit 2; fi
  if [ "$avail" -lt "$free_min" ]; then echo "ALERT machine free memory ${avail}GB"; exit 3; fi
  sleep 60
done
