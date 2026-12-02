#!/usr/bin/env bash
# Copy runner logs into followup/run_logs/ with machine-specific paths removed.
mkdir -p followup/run_logs
for f in followup/logs/*.log; do
  sed -E 's#/[^ :]*/lib/python3\.[0-9]+/#<python>/lib/#g; s#/[^ :]*/site-packages/#<site-packages>/#g' "$f" \
    > "followup/run_logs/$(basename "$f")"
done
