#!/usr/bin/env bash
# Run a follow-up phase as a user service, isolated from the launching session.
#   - MemoryMax (MEMORY_MAX, default 14G) and no swap: running short of memory
#     kills a training worker, never the desktop or the session.
#   - OOMPolicy=continue: one killed worker does not stop the others. The runner
#     logs that job as FAILED, and relaunching redoes only unfinished jobs.
# Usage: PYTHON=<python interpreter> scripts/launch_detached.sh <phase> <log name> [runner args...]
set -e
phase=$1; log=$2; shift 2
mkdir -p followup/logs
unit="followup-${log//_/-}"
systemd-run --user --unit="$unit" --collect \
  -p MemoryMax="${MEMORY_MAX:-14G}" -p MemorySwapMax=0 -p OOMPolicy=continue \
  -p WorkingDirectory="$PWD" -E PYTHONPATH=src \
  -p StandardOutput="append:$PWD/followup/logs/$log.log" -p StandardError="append:$PWD/followup/logs/$log.log" \
  "${PYTHON:-python3}" -m followup.runner "$phase" "$@"
echo "launched $phase as $unit (log followup/logs/$log.log)"
