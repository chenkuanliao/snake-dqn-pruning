#!/usr/bin/env bash
# Start a follow-up phase in its own session so it outlives the launching shell.
# Usage: PYTHON="<python command>" scripts/launch_detached.sh <phase> <log name> [runner args...]
phase=$1; log=$2; shift 2
mkdir -p followup/logs
PYTHONPATH=src setsid nohup ${PYTHON:-python} -m followup.runner "$phase" "$@" \
  >> "followup/logs/$log.log" 2>&1 < /dev/null &
echo "launched $phase (log followup/logs/$log.log)"
